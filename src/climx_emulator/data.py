"""Daily fields and calendars of one block of latitude rows, and the files written for each block."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import torch

from climx_emulator.config import ROOT, raw_file
from climx_emulator.indices import VARIABLES

ARRAYS = ROOT / "data/full_np"
HISTORICAL_PARTS = ["historical_1850_1931", "historical_1932_2014"]


@dataclass
class Period:
    """Calendar of a scenario (365-day years) with its forced warming level G, one value per year."""

    year: torch.Tensor  # calendar year of each day
    year_index: torch.Tensor  # position of that year in `years`
    month: torch.Tensor  # 0 to 11
    doy: torch.Tensor  # 0 to 364
    years: np.ndarray
    warming: torch.Tensor


@dataclass
class Scenario(Period):
    fields: dict[str, torch.Tensor]  # variable -> (days, cells)


def scenario_parts(name: str) -> list[str]:
    parts = HISTORICAL_PARTS if name == "historical" else [name]
    parts = [p for p in parts if (ARRAYS / p / "DONE").exists()]
    if not parts:
        raise FileNotFoundError(f"no converted data for {name} in {ARRAYS}: run climx_emulator.convert first")
    return parts


def time_axis(name: str) -> dict[str, np.ndarray]:
    files = [np.load(ARRAYS / p / "time.npz") for p in scenario_parts(name)]
    return {k: np.concatenate([f[k] for f in files]) for k in ("year", "month", "doy")}


def grid_shape() -> tuple[int, int]:
    with np.load(ARRAYS / scenario_parts("ssp126")[0] / "time.npz") as f:
        return len(f["lat"]), len(f["lon"])


def read_rows(name: str, var: str, rows: slice) -> np.ndarray:
    """(days, cells) of some latitude rows. The files are memory-mapped: only these rows are read."""
    parts = [np.array(np.load(ARRAYS / p / f"{var}.npy", mmap_mode="r")[:, rows, :]) for p in scenario_parts(name)]
    x = np.concatenate(parts, 0) if len(parts) > 1 else parts[0]
    return x.reshape(len(x), -1)


def warming_levels(correction: str = "") -> dict[str, pd.Series]:
    """G per year of each scenario. `correction`: CSV (year, dG) added to the years that will be predicted."""
    table = pd.read_csv(ROOT / "data/derived/G_forced.csv")
    levels = {s: t.set_index("year")["G"] for s, t in table.groupby("scenario")}
    if correction:
        levels["correction"] = pd.read_csv(ROOT / correction).set_index("year")["dG"]
    return levels


def make_period(
    axis: dict[str, np.ndarray], levels: dict[str, pd.Series], name: str, corrected: bool, device: torch.device
) -> Period:
    years = np.unique(axis["year"])

    def on_device(x: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(x, device=device, dtype=dtype)

    warming = on_device(levels[name].reindex(years).to_numpy(copy=True), torch.float32)
    if corrected and "correction" in levels:
        warming = warming + on_device(levels["correction"].reindex(years).fillna(0.0).to_numpy(copy=True), torch.float32)
    index = on_device(np.searchsorted(years, axis["year"]))
    return Period(on_device(axis["year"]), index, on_device(axis["month"]), on_device(axis["doy"]), years, warming)


def read_scenario(name: str, rows: slice, levels: dict[str, pd.Series], corrected: bool, device: torch.device) -> Scenario:
    period = make_period(time_axis(name), levels, name, corrected, device)
    return Scenario(**vars(period), fields={v: torch.as_tensor(read_rows(name, v, rows), device=device) for v in VARIABLES})


def ssp245_period(levels: dict[str, pd.Series], device: torch.device) -> Period:
    """The scenario to predict: only its forcings exist, so its calendar comes from the forcing file."""
    with netCDF4.Dataset(raw_file("test_forcings_ssp245")) as nc:
        time = nc.variables["time"]
        dates = netCDF4.num2date(time[:], time.units, getattr(time, "calendar", "noleap"))
    axis = {
        "year": np.array([d.year for d in dates]),
        "month": np.array([d.month for d in dates]) - 1,
        "doy": np.array([d.dayofyr for d in dates]) - 1,
    }
    return make_period(axis, levels, "ssp245", True, device)


def save_npz(path: Path, **arrays: np.ndarray) -> None:
    """Write to a temporary name first: an interrupted run never leaves a truncated block behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as fh:  # an open file, because np.savez would append .npz to the temporary name
        np.savez(fh, **arrays)
    temporary.rename(path)
