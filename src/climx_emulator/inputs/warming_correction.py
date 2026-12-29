"""Correction of the warming level of ssp245: the same kind of regression, started later than 1850.

Each training scenario is held out in turn and predicted from the historical years since `start` and the two others. The
start with the smallest error on the held-out scenarios is kept, and the difference between its G for ssp245 and
G_forced.csv is written. Writes results/G_corr_dep<start>_final.csv."""

import numpy as np
import pandas as pd

from climx_emulator.config import ROOT
from climx_emulator.inputs.forcings import PROJECTIONS, forcings, global_temperature

STARTS = (1850, 1945, 1955, 1965, 1975, 1985, 1995, 2005)
SMOOTHING = 10.0  # years


def smoother(n: int = 86) -> np.ndarray:
    """Matrix of a local linear smoothing over time, Gaussian kernel."""
    t = np.arange(n, dtype=float)
    out = np.zeros((n, n))
    for i in range(n):
        k = np.exp(-0.5 * ((t - i) / SMOOTHING) ** 2)
        x = np.stack([np.ones(n), t - i], 1)
        out[i] = np.linalg.solve(x.T @ (k[:, None] * x), x.T * k)[0]
    return out


def main() -> None:
    raw = {s: forcings(s)[1] for s in ["historical", *PROJECTIONS, "ssp245"]}
    log_co2 = {s: np.log(f["CO2_LBC"]) for s, f in raw.items()}
    sulphur = {s: f["SO2"] + f["SO4_PR"] for s, f in raw.items()}
    carbon = {s: f["BC_AX"] + f["BC_N"] + f["OM_NI"] for s, f in raw.items()}
    scale = {"sulphur": sulphur["historical"].max(), "carbon": carbon["historical"].max()}
    design = {s: np.c_[log_co2[s], sulphur[s] / scale["sulphur"], carbon[s] / scale["carbon"]] for s in raw}
    temperature = {s: global_temperature(s)[1] for s in ["historical", *PROJECTIONS]}

    def predicted(training: list[str], start: int, scenario: str) -> np.ndarray:
        first = start - 1850
        x = np.vstack([design["historical"][first:]] + [design[s] for s in training])
        y = np.concatenate([temperature["historical"][first:]] + [temperature[s] for s in training])
        coef = np.linalg.lstsq(np.c_[np.ones(len(x)), x], y, rcond=None)[0]
        return np.c_[np.ones(86), design[scenario]] @ coef

    smooth = smoother()
    errors = {}
    print("start | error (K) on ssp126 ssp370 ssp585 | mean")
    for start in STARTS:
        gaps = [smooth @ temperature[s] - predicted([x for x in PROJECTIONS if x != s], start, s) for s in PROJECTIONS]
        rms = [np.sqrt((g**2).mean()) for g in gaps]
        errors[start] = np.mean(rms)
        print(f"{start} | " + " ".join(f"{r:.3f}" for r in rms) + f" | {errors[start]:.4f}")
    best = min(errors, key=errors.get)

    table = pd.read_csv(ROOT / "data/derived/G_forced.csv")
    years = np.arange(2015, 2101)
    usual = table[table.scenario == "ssp245"].set_index("year")["G"].reindex(years).values
    change = predicted(PROJECTIONS, best, "ssp245") - usual
    out = ROOT / f"results/G_corr_dep{best}_final.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"year": years, "dG": change}).to_csv(out, index=False)
    print(f"start {best}: {out}, mean change {change.mean():+.4f} K")


if __name__ == "__main__":
    main()
