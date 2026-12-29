"""Annual forcings and global mean temperature of each scenario, from the raw files of the 12 x 18 grid."""

from __future__ import annotations

import numpy as np
import xarray as xr

from climx_emulator.config import ROOT
from climx_emulator.lite import PREFIX

PROJECTIONS = ["ssp126", "ssp370", "ssp585"]
GASES = ["CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AEROSOLS = ["SO2", "BC_AX", "BC_N", "SO4_PR", "OM_NI"]


def open_lite(name: str) -> xr.Dataset:
    path = ROOT / "data/lite" / f"{PREFIX}{name}.nc"
    ds = xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    return ds.isel(forcing_scenario=0) if ds.sizes.get("forcing_scenario") == 1 else ds


def _annual(values: np.ndarray, year: np.ndarray, years: np.ndarray) -> np.ndarray:
    return np.array([values[year == y].mean() for y in years])


def forcings(scenario: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Years, and one value per year of each forcing (aerosols: global mean)."""
    if scenario == "historical":
        ds = open_lite("hist_train_1932_2014")  # each historical file holds the forcings of 1850-2014
    else:
        ds = open_lite("forcings_all").sel(forcing_scenario=scenario)
    years = np.array([t.year for t in ds.time_year.values])
    month_year = np.array([t.year for t in ds.time_month.values])
    out = {g: ds[g].values.astype(float) for g in GASES}
    for a in AEROSOLS:
        out[a] = _annual(ds[a].weighted(np.cos(np.deg2rad(ds.lat))).mean(("lat", "lon")).values, month_year, years)
    return years, out


def global_temperature(scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """Years and annual global mean of tas, in K."""
    names = ["hist_train_1850_1931", "hist_train_1932_2014"] if scenario == "historical" else [f"train_{scenario}"]
    years, values = [], []
    for name in names:
        ds = open_lite(name)
        daily = ds.tas.weighted(np.cos(np.deg2rad(ds.lat))).mean(("lat", "lon")).values
        year = np.array([t.year for t in ds.time.values])
        years.append(np.unique(year))
        values.append(_annual(daily, year, years[-1]))
    return np.concatenate(years), np.concatenate(values)
