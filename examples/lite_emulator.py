"""Demo 2: emulate ssp370 on the 12 x 18 grid without its daily fields, then score it against the truth.

Training data: historical, ssp126, ssp585. The chain gets ssp370 only through its forcings: its warming level G comes from a
regression refitted without ssp370. The truth is the official (xclim) indices of the ssp370 daily fields.

Usage: python examples/lite_emulator.py ROOT [chain options, e.g. --members 8]
"""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from climx_emulator import official
from climx_emulator.indices import INDEX_ORDER
from climx_emulator.lite import PREFIX

HERE = Path(__file__).resolve().parent
SCENARIOS = ["historical_1850_1931", "historical_1932_2014", "ssp126", "ssp370", "ssp585"]


def run(root: Path, *command: str) -> None:
    subprocess.run([sys.executable, "-u", "-m", *command], check=True, env=os.environ | {"CLIMX_ROOT": str(root)})


DAY_COUNTS = [INDEX_ORDER.index(k) for k in ("FD", "SU", "ID", "TR", "GSL", "WSDI", "CSDI", "CDD", "CWD", "R10mm")]
YEAR_LENGTH = np.array([365.0] * 85 + [364.0])  # the SSP series stop one day early, on 30 December 2100


def regression_in_g(g_train: np.ndarray, y_train: np.ndarray, g: np.ndarray, degree: int) -> np.ndarray:
    """Per cell and index, least-squares polynomial in G; day counts are fitted as fractions of the year.

    Without that, a cell that is always at 365 days would be scored on the missing day of 2100 only, and any method that
    knows the calendar would look good against the regression.
    """
    y = y_train.copy()
    y[:, DAY_COUNTS] /= np.tile(YEAR_LENGTH, len(y) // 86)[:, None, None]
    centre = g_train.mean()
    coef = np.linalg.lstsq(np.vander(g_train - centre, degree + 1), y.reshape(len(y), -1), rcond=None)[0]
    out = (np.vander(g - centre, degree + 1) @ coef).reshape(len(g), *y.shape[1:])
    out[:, DAY_COUNTS] = np.clip(out[:, DAY_COUNTS], 0, 1) * YEAR_LENGTH[:, None, None]
    return out


def main(root: Path, options: list[str]) -> None:
    root = root.resolve()
    lite = root / "data/lite"
    (root / "data/derived").mkdir(parents=True, exist_ok=True)
    for s in SCENARIOS:
        run(root, "climx_emulator.convert", s, "4")
    g_file = root / "data/derived/G_forced.csv"
    run(root, "climx_emulator.inputs.forced_warming", str(g_file), "ssp370")

    block = root / "results/full_gpu/lite_ssp370/blk_00.npz"
    block.unlink(missing_ok=True)
    t0 = time.time()
    recipe = str(HERE.parent / "recipes/lite_holdout.toml")
    run(
        root,
        "climx_emulator.run_recipe",
        recipe,
        "emulate",
        "--device",
        "cpu",
        *(["--", *options] if options else []),
    )
    seconds = time.time() - t0
    memory = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    pred = np.load(block)["pred_holdout"].astype(np.float64)

    print("computing the official indices of the training scenarios and of the truth", flush=True)
    hist = xr.concat([official.open_daily(lite / f"{PREFIX}{n}.nc") for n in official.HISTORICAL], dim="time")
    fields = {
        "historical": hist,
        **{s: official.open_daily(lite / f"{PREFIX}train_{s}.nc") for s in SCENARIOS[2:]},
    }
    y = {s: official.indices(ds, hist) for s, ds in fields.items()}
    truth = y["ssp370"]
    table = pd.read_csv(g_file)
    g = {s: table[table.scenario == s].G.to_numpy() for s in y}
    ssp = ["ssp126", "ssp585"]
    g_ssp, y_ssp = np.concatenate([g[s] for s in ssp]), np.concatenate([y[s] for s in ssp])

    candidates = {
        "emulator": pred,
        "quadratic in G": regression_in_g(g_ssp, y_ssp, g["ssp370"], 2),
        "linear in G": regression_in_g(g_ssp, y_ssp, g["ssp370"], 1),
        "training mean": np.broadcast_to(y_ssp.mean(0), truth.shape),
    }
    lat, lon = hist.lat.values, hist.lon.values
    full = {k: official.to_full_grid(v, lat, lon) for k, v in candidates.items()}
    calendar = (truth[:-1].std(0) == 0) & (truth.std(0) > 1e-3)  # cells that vary only through the length of 2100
    strict_truth = np.where(calendar, 0.0, truth)  # a constant truth is ignored by the official score
    scores = {k: official.score(official.to_full_grid(truth, lat, lon), v) for k, v in full.items()}
    strict = {k: official.score(official.to_full_grid(strict_truth, lat, lon), v) for k, v in full.items()}

    print(f"\nssp370 held out, 2015-2100, 216 cells. Chain: {seconds:.0f} s, {memory:.1f} GB")
    print("Official score (rnNSE, land regions) after nearest-neighbour upsampling to 192 x 288:")
    print("1 = perfect, 0 = as good as the true mean of each cell over 2015-2100.")
    print("The regressions predict the indices directly, with the same G; they give no daily fields.\n")
    print(f"{'':10}" + "".join(f"{k:>16}" for k in candidates))
    for i in [*INDEX_ORDER, "all"]:
        print(f"{i:10}" + "".join(f"{scores[k][i]:16.3f}" for k in candidates))
    print(f"{'all *':10}" + "".join(f"{strict[k]['all']:16.3f}" for k in candidates))
    most = max(int(c.sum()) for c in calendar)
    print(f"* without the cells (up to {most} for one index) that vary only because the 2100 series is one day short")
    report = {
        "seconds": seconds,
        "memory_GB": memory,
        "options": options,
        "official_score": scores,
        "without_calendar_cells": strict,
    }
    np.savez(root / "results/lite_ssp370.npz", years=np.arange(2015, 2101), lat=lat, lon=lon, truth=truth, **candidates)
    (root / "results/lite_ssp370.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
