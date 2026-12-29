"""Compare the torch implementation of the 15 indices (indices.py) with the organisers' xclim code.

Two values agree when they differ by at most TOLERANCE, relative to max(1, |official value|). TOLERANCE is the
rounding bound of a sum of 365 float32 terms (365 x 2^-24): the torch code works in float32, xclim partly in float64,
and no index accumulates more terms than that.

One kind of larger gap is expected: a day that sits exactly on a threshold. The official percentile thresholds are
float64 and ours are the same numbers rounded to float32, so such a day can be counted on one side only; for GSL the
official test is `>= 5 degC` and ours is `> 5 degC`. A larger gap is therefore accepted only in a (year, cell) that
contains such a day, and only if these cases stay below MAX_TIE_SHARE of the values of an index. Anything else is a
failure.
"""

from __future__ import annotations

import numpy as np
import torch
import xarray as xr

from climx_emulator import indices as I

TOLERANCE = 365 * 2.0**-24
MAX_TIE_SHARE = 1e-3


def tensors(ds: xr.Dataset) -> dict[str, torch.Tensor]:
    """Daily fields as (days, cells) float32, with calendar year and 0-based day of year."""
    out = {}
    for v in I.VARIABLES:
        x = ds[v].transpose("time", "lat", "lon").values.astype(np.float32)
        out[v] = torch.from_numpy(x.reshape(len(x), -1).copy())
    out["year"] = torch.from_numpy(ds.time.dt.year.values.astype(np.int64))
    out["doy"] = torch.from_numpy(ds.time.dt.dayofyear.values.astype(np.int64) - 1)
    return out


def thresholds(hist: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """1961-1990 percentiles per calendar day: tasmax 90, tasmin 10 (K), precipitation 95 (mm/day)."""
    base = (hist["year"] >= 1961) & (hist["year"] <= 1990)
    doy = hist["doy"][base]
    return {
        "tx90": I.percentile_doy(hist["tasmax"][base], doy, 90.0).float(),
        "tn10": I.percentile_doy(hist["tasmin"][base], doy, 10.0).float(),
        "pr95": (I.percentile_doy(hist["pr"][base], doy, 95.0) * I.MM_DAY).float(),
    }


def torch_indices(x: dict[str, torch.Tensor], thr: dict[str, torch.Tensor]) -> np.ndarray:
    fields = [x[v] for v in I.VARIABLES]
    return I.compute_indices(*fields, x["year"], x["doy"], thr["tx90"], thr["tn10"], thr["pr95"]).numpy()


def tie_years(x: dict[str, torch.Tensor], thr: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """(years, cells) True where at least one day is exactly on the float32 threshold of the index."""
    doy, rain = x["doy"], x["pr"] * I.MM_DAY
    day = {
        "WSDI": x["tasmax"] == thr["tx90"][doy],
        "CSDI": x["tasmin"] == thr["tn10"][doy],
        "R95p": (rain == thr["pr95"][doy]) & (rain > 0),
        "GSL": x["tas"] == torch.tensor(278.15, dtype=torch.float32),
    }
    years = torch.unique(x["year"])
    return {k: torch.stack([m[x["year"] == y].any(0) for y in years]).numpy() for k, m in day.items()}


def compare(ours: np.ndarray, official: np.ndarray, ties: dict[str, np.ndarray]) -> tuple[list[dict], bool]:
    """One row per index, and whether the comparison passes."""
    rows, passed = [], ours.shape == official.shape
    for k, name in enumerate(I.INDEX_ORDER):
        a, r = ours[:, k].astype(np.float64), official[:, k]
        gap = np.abs(a - r) / np.maximum(np.abs(r), 1.0)
        large = ~(gap <= TOLERANCE)  # written this way so that a NaN on either side counts as a gap
        tie = large & ties.get(name, np.zeros_like(large)) & np.isfinite(gap)
        ok = not (large & ~tie).any() and tie.mean() <= MAX_TIE_SHARE
        passed &= ok
        rows.append(
            {
                "index": name,
                "values": gap.size,
                "varying cells": int((r.std(0) > 1e-3).sum()),
                "max gap": float(np.max(np.abs(a - r))),
                "ties": int(tie.sum()),
                "unexplained": int((large & ~tie).sum()),
                "ok": ok,
            }
        )
    return rows, passed
