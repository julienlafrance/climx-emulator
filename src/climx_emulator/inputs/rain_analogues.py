"""Rain targets borrowed from distant cells that respond alike to warming.

Each cell is described by the forced response of its 15 indices, standardised, on a grid of G. Its 50 closest cells at
more than 2000 km give the mean standardised rain response, put back at the mean and spread of the cell. The chain mixes
it with the quadratic target of the cell itself. Usage: python -m climx_emulator.inputs.rain_analogues OUT.npz SHIFT
CORRECTION.csv"""

import sys

import numpy as np

from climx_emulator.config import ROOT
from climx_emulator.indices import PR_ORDER, PR_ROWS
from climx_emulator.inputs import cache
from climx_emulator.official import region_mask

NEIGHBOURS, LEAST_DISTANCE, EARTH_RADIUS = 50, 2000.0, 6371.0  # km


def powers(g: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(g), g, g**2], 1)


def distance(lat: np.ndarray, lon: np.ndarray, rows: slice) -> np.ndarray:
    """Great-circle distance in km between some cells and all of them; angles in radians."""
    a, b = lat[rows][:, None], lat[None]
    h = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin((lon[None] - lon[rows][:, None]) / 2) ** 2
    return EARTH_RADIUS * 2 * np.arcsin(np.sqrt(h))


def main(out: str, shift: float, correction: str) -> None:
    data = cache.load("ssp370", with_heldout=True)
    land = cache.land()
    n_land, n_years = len(land), len(data.warming)
    path = cache.predicted_path(shift, correction)
    values = data.indices[:, :, land].astype(np.float64)
    coef = np.linalg.lstsq(powers(data.warming), values.reshape(n_years, -1), rcond=None)[0]
    mean, spread = values.mean(0), values.std(0)
    scale = np.maximum(spread, 1e-9)

    def response(g: np.ndarray) -> np.ndarray:
        z = ((powers(g) @ coef).reshape(len(g), 15, n_land) - mean[None]) / scale[None]
        z[:, spread < 1e-9] = 0.0
        return z

    quadratic = (powers(path) @ coef).reshape(len(path), 15, n_land)
    features = response(np.linspace(data.warming.min(), data.warming.max(), 20)).reshape(300, n_land).T
    features = features - features.mean(0)
    features = features / np.maximum(features.std(0), 1e-9)

    lat, lon = np.deg2rad(region_mask()[1])[land], np.deg2rad(np.tile(np.arange(288) * 1.25, 192))[land]
    neighbours = np.zeros((n_land, NEIGHBOURS), np.int64)
    square = (features**2).sum(1)
    for i in range(0, n_land, 1024):
        rows = slice(i, min(n_land, i + 1024))
        gap = square[rows, None] + square[None] - 2 * features[rows] @ features.T
        gap[distance(lat, lon, rows) < LEAST_DISTANCE] = np.inf
        neighbours[rows] = np.argpartition(gap, NEIGHBOURS, axis=1)[:, :NEIGHBOURS]

    rain_response = response(path)[:, PR_ROWS]
    borrowed = np.zeros((len(path), 6, n_land))
    for i in range(0, n_land, 2048):
        rows = slice(i, min(n_land, i + 2048))
        borrowed[:, :, rows] = rain_response[:, :, neighbours[rows]].mean(-1)
    target = mean[PR_ROWS][None] + scale[PR_ROWS][None] * borrowed

    def on_grid(x: np.ndarray) -> np.ndarray:
        full = np.full((len(path), 6, cache.N_CELLS), np.nan, np.float32)
        full[:, :, land] = x
        return full

    own = quadratic[:, PR_ROWS]
    np.savez(ROOT / out, P0=on_grid(own), ZANA=on_grid(target), Gpath=path, nb=neighbours, pr_order=np.array(PR_ORDER))
    print(f"{out}: mean change " + ", ".join(f"{n} {np.abs(target - own)[:, j].mean():.3f}" for j, n in enumerate(PR_ORDER)))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3])
