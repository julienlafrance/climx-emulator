"""Indices of all training years on the full grid, written by `python -m climx_emulator.chain --indices_only`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from climx_emulator.config import ROOT
from climx_emulator.official import region_mask

N_CELLS = 192 * 288


@dataclass
class IndexCache:
    indices: np.ndarray  # (years, 15, cells) float32: training scenarios, then the held-out one
    warming: np.ndarray  # G of each year
    year: np.ndarray
    scenario: np.ndarray

    def projections(self) -> IndexCache:
        keep = self.scenario != "historical"
        return IndexCache(self.indices[keep], self.warming[keep], self.year[keep], self.scenario[keep])


def load(held: str, with_heldout: bool) -> IndexCache:
    """Cache made with --holdout HELD; the years of HELD are added at the end if asked."""
    files = sorted((ROOT / f"results/full_gpu/cv_{held}_idx").glob("blk_[0-9][0-9].npz"))
    if not files:
        raise FileNotFoundError(f"no index cache for {held}: run the steps training_indices of the recipe")
    first = np.load(files[0])
    parts = [(first["train_G"], first["train_year"], first["train_scn"])]
    if with_heldout:
        parts.append((first["holdout_G"], first["holdout_years"], np.array([held] * len(first["holdout_G"]))))
    warming, year, scenario = (np.concatenate(x) for x in zip(*parts, strict=True))
    n_train = len(first["train_G"])
    indices = np.zeros((len(warming), 15, N_CELLS), np.float32)
    for path in files:
        with np.load(path) as block:
            cells = slice(block["rows"][0] * 288, block["rows"][1] * 288)
            indices[:n_train, :, cells] = block["train_idx"]
            if with_heldout:
                indices[n_train:, :, cells] = block["gt_holdout"]
    return IndexCache(indices, warming.astype(np.float64), year, scenario)


def land() -> np.ndarray:
    """Cells that count in the score."""
    return np.where(region_mask()[0] >= 0)[0]


def predicted_path(shift: float, correction: str) -> np.ndarray:
    """Warming level of ssp245 in 2015-2100, moved by a constant and by a CSV (year, dG)."""
    years = range(2015, 2101)
    table = pd.read_csv(ROOT / "data/derived/G_forced.csv")
    usual = table[table.scenario == "ssp245"].set_index("year")["G"].reindex(years).values
    return usual + shift + pd.read_csv(ROOT / correction).set_index("year")["dG"].reindex(years).values


def local_linear(g: np.ndarray, query: np.ndarray, bandwidth: float) -> np.ndarray:
    """Weights (queries, years) of a local linear regression on G with a Gaussian kernel."""
    distance = g[None, :] - query[:, None]
    w = np.exp(-0.5 * (distance / bandwidth) ** 2)
    s0, s1, s2 = w.sum(1, keepdims=True), (w * distance).sum(1, keepdims=True), (w * distance**2).sum(1, keepdims=True)
    return w * (s2 - distance * s1) / np.maximum(s0 * s2 - s1**2, 1e-12)
