"""Figure of the emulation demo: truth, emulator and quadratic regression on the held-out scenario, for the 15 indices.

Usage: python examples/plot_lite_emulator.py ROOT OUT.png        (after `make demo-emulator`)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from climx_emulator.gpu_idx import INDEX_ORDER

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = {"emulator": "#257de0", "quadratic in G": "#f47230"}
UNITS = dict.fromkeys(INDEX_ORDER, "days") | {"TXx": "K", "TNn": "K", "Rx5day": "mm", "R95p": "mm", "SDII": "mm/day"}


def main(root: Path, out: Path) -> None:
    data = np.load(root / "results/lite_ssp370.npz")
    scores = json.loads((root / "results/lite_ssp370.json").read_text())["official_score"]
    weights = np.repeat(np.cos(np.deg2rad(data["lat"])), len(data["lon"]))
    years = data["years"]

    def mean(name: str) -> np.ndarray:
        return np.average(data[name], axis=2, weights=weights)  # (years, 15)

    plt.rcParams |= {"font.size": 9, "text.color": INK, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"}
    plt.rcParams |= {"xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED}
    fig, axes = plt.subplots(3, 5, figsize=(13, 7.6), sharex=True)
    for i, (name, ax) in enumerate(zip(INDEX_ORDER, axes.flat, strict=True)):
        ax.plot(years, mean("truth")[:, i], color="#9c9c9c", lw=1.2, label="truth (one climate simulation)")
        for (series, colour), width in zip(SERIES.items(), (3.2, 1.6), strict=True):
            ax.plot(years, mean(series)[:, i], color=colour, lw=width, solid_capstyle="round", label=series)
        ax.set_title(f"{name} ({UNITS[name]})", loc="left", fontsize=10, fontweight="bold", pad=18)
        pair = "  |  ".join(f"{scores[s][name]:.3f}" for s in SERIES)
        ax.text(0, 1.03, f"score {pair}", transform=ax.transAxes, color=MUTED, fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([2020, 2060, 2100])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.008, 0.945), ncols=3, frameon=False)
    fig.suptitle(
        "SSP3-7.0 predicted without its daily fields, 12 x 18 grid", x=0.012, ha="left", fontsize=13, fontweight="bold"
    )
    overall = " | ".join(f"{scores[s]['all']:.3f}" for s in SERIES)
    note = (
        "Area-weighted mean of the 216 cells. Under each title: official score, emulator | quadratic regression "
        f"(all indices: {overall}; 1 = perfect, 0 = true mean of each cell)."
    )
    fig.text(0.012, 0.012, note, color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
