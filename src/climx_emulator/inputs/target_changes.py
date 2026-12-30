"""Changes added to the targets of ssp245, three steps that each read the result of the previous one.

window    rain: 3/4 of the gap between regressions on G with bandwidths of 1 K and 0.65 K, from 2035 on
pooling   rain: half of the effect of shrinking the response of each cell towards its region (empirical Bayes)
memory    2015: a quarter of what the training scenarios have in common that year beyond the forced response

Usage: python -m climx_emulator.inputs.target_changes STEP SHIFT CORRECTION.csv
"""

import sys

import numpy as np

from climx_emulator.config import ROOT
from climx_emulator.indices import INDEX_ORDER, PR_ORDER, PR_ROWS, T_ORDER, T_ROWS
from climx_emulator.inputs import cache
from climx_emulator.official import region_mask

FILES = {"window": "v218_delta_final", "pooling": "v243_delta_final", "memory": "v245_delta_final"}
REMEMBERED = ("WSDI", "CSDI", "CWD", "R95p", "SDII", "R10mm")


def read(step: str) -> np.ndarray:
    with np.load(ROOT / f"results/{FILES[step]}.npz") as f:
        return f["D"].astype(np.float32)


def window(path: np.ndarray) -> dict[str, np.ndarray]:
    data = cache.load("ssp370", with_heldout=True).projections()
    land = cache.land()
    gap = cache.local_linear(data.warming, path, 1.0) - cache.local_linear(data.warming, path, 0.65)
    change = 0.75 * np.einsum("tn,nkc->tkc", gap, data.indices[:, :, land].astype(np.float64))
    change[np.arange(2015, 2101) < 2035] = 0.0
    rain, temperature = np.zeros((86, 6, cache.N_CELLS), np.float32), np.zeros((86, 8, cache.N_CELLS), np.float32)
    rain[:, :, land], temperature[:, :, land] = change[:, PR_ROWS], change[:, T_ROWS]
    return {"D": rain, "DT": temperature}  # the next step only reads D


def pooling(path: np.ndarray) -> dict[str, np.ndarray]:
    """Relative slope and curvature of each index in G, shrunk towards their mean over the region."""
    data = cache.load("ssp370", with_heldout=True)
    land = cache.land()
    region = region_mask()[0][land]
    n = len(data.warming)
    centre = data.warming.mean()
    g = data.warming - centre
    line = np.polyfit(g, g**2, 1)  # curvature made orthogonal to the slope

    def basis(g: np.ndarray) -> np.ndarray:
        return np.stack([g, g**2 - np.polyval(line, g)], 1)

    x = np.column_stack([np.ones(n), basis(g)])
    inverse = np.linalg.inv(x.T @ x)
    sampling = inverse[1:, 1:]
    change = read("window").copy()
    values = data.indices[:, PR_ROWS][:, :, land].astype(np.float64)
    for j in range(len(PR_ORDER)):
        coef = inverse @ x.T @ values[:, j]
        variance = ((values[:, j] - x @ coef) ** 2).sum(0) / (n - 3)
        level = coef[0]
        usable = (level > np.quantile(level, 0.02)) & (variance > 0)
        level_or_one = np.where(usable, level, 1.0)
        own, noise = coef[1:] / level_or_one, variance / level_or_one**2
        shrunk = own.copy()
        for r in np.unique(region):
            cells = (region == r) & usable
            if cells.sum() < 8:
                continue
            t = own[:, cells]
            low, high = np.quantile(t, [0.02, 0.98], axis=1)
            clipped = np.clip(t, low[:, None], high[:, None])
            mean = clipped.mean(1)
            values_, vectors = np.linalg.eigh(np.cov(clipped) - noise[cells].mean() * sampling)
            between = (vectors * np.maximum(values_, 0)) @ vectors.T
            total = between[None] + noise[cells][:, None, None] * sampling[None]
            weight = np.einsum("ab,nbc->nac", between, np.linalg.inv(total))
            shrunk[:, cells] = mean[:, None] + np.einsum("nab,bn->an", weight, t - mean[:, None])
        moved = 0.5 * (basis(path - centre) @ ((shrunk - own) * np.where(usable, level, 0.0)))
        change[:, j][:, land] += moved.astype(np.float32)
    return {"D": change}


def memory(path: np.ndarray) -> dict[str, np.ndarray]:
    data = cache.load("ssp370", with_heldout=True).projections()
    land = cache.land()
    values = data.indices[:, :, land].astype(np.float64)
    first = np.where(data.year == 2015)[0]
    expected = np.einsum("tn,nkc->tkc", cache.local_linear(data.warming, data.warming[first], 0.65), values)
    common = (values[first] - expected).mean(0)
    rain, temperature = read("pooling").copy(), np.zeros((86, 8, cache.N_CELLS), np.float32)
    for name in REMEMBERED:
        part = (0.25 * common[INDEX_ORDER.index(name)]).astype(np.float32)
        if name in PR_ORDER:
            rain[0, PR_ORDER.index(name)][land] += part
        else:
            temperature[0, T_ORDER.index(name)][land] = part
    return {"D": rain, "DT": temperature}


def main(step: str, shift: float, correction: str) -> None:
    arrays = {"window": window, "pooling": pooling, "memory": memory}[step](cache.predicted_path(shift, correction))
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError(f"{step}: a change is not finite")
    np.savez(ROOT / f"results/{FILES[step]}.npz", **arrays, holdout="final")
    print(
        f"{FILES[step]}: mean change "
        + ", ".join(f"{n} {np.abs(arrays['D'][:, j]).mean():.3g}" for j, n in enumerate(PR_ORDER))
    )


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3])
