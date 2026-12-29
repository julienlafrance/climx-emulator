"""Bridge to the organisers' code (MIT, https://github.com/IPL-UV/ClimX): official indices and official score.

That repository is not a Python package, so it is cloned at a fixed commit (`make official`) and imported from there.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from climx_emulator.config import ROOT
from climx_emulator.indices import INDEX_ORDER

VARS = ["tas", "tasmax", "tasmin", "pr"]
HISTORICAL = ["hist_train_1850_1931", "hist_train_1932_2014"]


def add_to_path() -> None:
    folder = Path(os.environ.get("CLIMX_OFFICIAL", ROOT / "ClimX")).resolve()
    if not (folder / "rnNSE.py").exists():
        raise SystemExit(f"organisers' code not found in {folder}: run `make official` or set CLIMX_OFFICIAL")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def open_daily(path: Path) -> xr.Dataset:
    ds = xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    return ds.squeeze("forcing_scenario", drop=True)[VARS].load()


def indices(ds: xr.Dataset, historical: xr.Dataset) -> np.ndarray:
    """Official annual indices of daily fields, thresholds from 1961-1990 of `historical` -> (years, 15, cells) float64."""
    add_to_path()
    from src.indices_xclim import SELECTED_INDICES
    from src.utils.indices_utils import format_indices

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {k: f(ds, historical_data_path=historical) for k, f in SELECTED_INDICES.items()}
        out = format_indices(out, "", "", save_indices=False)  # their annual maximum / minimum of monthly TXx, Rx5day, TNn
    per_index = [out[k].transpose("time", "lat", "lon").values for k in INDEX_ORDER]
    return np.stack([x.reshape(len(x), -1).astype(np.float64) for x in per_index], 1)


def cell_nnse(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """nNSE per (index, cell) with the formula and validity rule of the official score; NaN where the truth is constant."""
    var, mse = truth.var(0), ((truth - pred) ** 2).mean(0)
    ok = var > 1e-6
    r2 = np.where(ok, 1 - mse / np.where(ok, var, 1), np.nan)
    return r2 / (2 - r2)


def to_full_grid(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> xr.Dataset:
    """(years, 15, cells) on the lite grid -> 192 x 288, nearest neighbour, as in the organisers' notebook for `lite`."""
    add_to_path()
    from src.utils.original_data_values import LAT, LON

    x = field.reshape(len(field), 15, len(lat), len(lon))
    coords = {"time": np.arange(len(field)), "lat": lat, "lon": lon}
    ds = xr.Dataset({k: (("time", "lat", "lon"), x[:, i]) for i, k in enumerate(INDEX_ORDER)}, coords=coords)
    return ds.interp(
        lat=np.asarray(LAT, float),
        lon=np.asarray(LON, float),
        method="nearest",
        kwargs={"fill_value": "extrapolate"},
    )


def score(truth: xr.Dataset, pred: xr.Dataset) -> dict[str, float]:
    """Official rnNSE.score of each index and of the 15 together ("all"), on 192 x 288 fields."""
    add_to_path()
    import rnNSE

    if truth.sizes["lat"] * truth.sizes["lon"] != rnNSE._NLAT * rnNSE._NLON:  # rnNSE would silently change formula
        raise ValueError("the official score needs 192 x 288 fields")
    t = pd.DataFrame({k: truth[k].values.reshape(-1) for k in INDEX_ORDER})
    p = pd.DataFrame({k: pred[k].values.reshape(-1) for k in INDEX_ORDER})
    out = {k: rnNSE.score(t[[k]], p[[k]], "row_id") for k in INDEX_ORDER}
    return out | {"all": rnNSE.score(t, p, "row_id")}


def region_mask() -> tuple[np.ndarray, np.ndarray]:
    """Region of each cell of the 192 x 288 grid (-1 over sea), flat, and the latitude of each cell."""
    add_to_path()
    import rnNSE

    mask, lat = rnNSE._decode_mask()
    return mask.reshape(-1), np.repeat(lat, mask.shape[1])
