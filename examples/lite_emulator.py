"""Demo 2: emulate ssp370 on the 12 x 18 grid without its daily fields, then score it against the truth.

Training data: historical, ssp126, ssp585. The chain gets ssp370 only through its forcings: its warming level G comes from a
regression refitted without ssp370. The truth is the official (xclim) indices of the ssp370 daily fields.

Usage: python examples/lite_emulator.py ROOT [chain options, e.g. --dither 8]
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
from climx_emulator.gpu_idx import INDEX_ORDER
from climx_emulator.lite import PREFIX

HERE = Path(__file__).resolve().parent
SCENARIOS = ["historical_1850_1931", "historical_1932_2014", "ssp126", "ssp370", "ssp585"]


def run(root: Path, *command: str) -> None:
    subprocess.run([sys.executable, "-u", "-m", *command], check=True, env=os.environ | {"CLIMX_ROOT": str(root)})


def linear_in_g(g_train: np.ndarray, y_train: np.ndarray, g: np.ndarray, degree: int = 1) -> np.ndarray:
    """Per cell and index, least-squares polynomial in G."""
    centre = g_train.mean()
    coef = np.linalg.lstsq(np.vander(g_train - centre, degree + 1), y_train.reshape(len(y_train), -1), rcond=None)[0]
    return (np.vander(g - centre, degree + 1) @ coef).reshape(len(g), *y_train.shape[1:])


def main(root: Path, options: list[str]) -> None:
    root = root.resolve()
    lite = root / "data/lite"
    (root / "data/derived").mkdir(parents=True, exist_ok=True)
    for s in SCENARIOS:
        run(root, "climx_emulator.etl_full", s, "4")
    g_file = root / "data/derived/G_forced.csv"
    run(root, "climx_emulator.make_G_forced", str(g_file), "ssp370")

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
        "linear in G": linear_in_g(g_ssp, y_ssp, g["ssp370"]),
        "mean of ssp126 and ssp585, per year": (y["ssp126"] + y["ssp585"]) / 2,
        "training climatology": np.broadcast_to(y_ssp.mean(0), truth.shape),
    }
    lat, lon = hist.lat.values, hist.lon.values
    truth_full = official.to_full_grid(truth, lat, lon)
    scores = {k: official.score(truth_full, official.to_full_grid(v, lat, lon)) for k, v in candidates.items()}
    cells = {k: float(np.mean(np.nanmean(official.cell_nnse(truth, v), 1))) for k, v in candidates.items()}

    print(f"\nssp370 held out, 2015-2100, 216 cells. Chain: {seconds:.0f} s, {memory:.1f} GB, {os.cpu_count()} CPUs")
    print("official score (rnNSE, land regions) after nearest-neighbour upsampling to 192 x 288;")
    print("1 = perfect, 0 = as good as the true mean of each cell over 2015-2100\n")
    names = list(candidates)
    print(f"{'':10}" + "".join(f"{k[:21]:>23}" for k in names))
    for i in [*INDEX_ORDER, "all"]:
        print(f"{i:10}" + "".join(f"{scores[k][i]:23.3f}" for k in names))
    print(f"{'216 cells':10}" + "".join(f"{cells[k]:23.3f}" for k in names) + "   (plain mean, sea included)")
    report = {
        "seconds": seconds,
        "memory_GB": memory,
        "options": options,
        "official_score": scores,
        "mean_cell_nnse": cells,
    }
    (root / "results/lite_ssp370.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
