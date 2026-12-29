"""Convert the raw NetCDF files to memory-mapped float32 arrays, so that a block of rows can be read alone.

NetCDF chunks hold whole days: the file is read once, in time order, by several processes.
Usage: python -m climx_emulator.convert SCENARIO [PROCESSES]        writes data/full_np/SCENARIO/
"""

import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

from climx_emulator.config import ROOT, raw_file
from climx_emulator.indices import VARIABLES

FILES = {
    "historical_1850_1931": "hist_train_1850_1931",
    "historical_1932_2014": "hist_train_1932_2014",
    "ssp126": "train_ssp126",
    "ssp370": "train_ssp370",
    "ssp585": "train_ssp585",
}
DAYS_PER_TASK = 365


def copy_days(task: tuple[str, int, int]) -> None:
    scenario, first, stop = task
    with netCDF4.Dataset(raw_file(FILES[scenario])) as nc:
        for v in VARIABLES:
            array = np.load(ROOT / "data/full_np" / scenario / f"{v}.npy", mmap_mode="r+")
            array[first:stop] = nc.variables[v][0, first:stop].astype(np.float32)
            array.flush()


def main(scenario: str, processes: int = 12) -> None:
    out = ROOT / "data/full_np" / scenario
    if (out / "DONE").exists():
        print(f"{scenario}: already converted")
        return
    out.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(raw_file(FILES[scenario])) as nc:
        shape = tuple(len(nc.dimensions[d]) for d in ("time", "lat", "lon"))
        time = nc.variables["time"]
        dates = netCDF4.num2date(time[:], time.units, getattr(time, "calendar", "noleap"))
        axes = {k: nc.variables[k][:].astype(np.float64) for k in ("lat", "lon")}
    year, month, day = (np.array([getattr(d, k) for d in dates], int) for k in ("year", "month", "day"))
    doy = np.array([d.dayofyr for d in dates], int)
    np.savez(out / "time.npz", year=year, month=month - 1, doy=doy - 1, day=day, **axes)
    for v in VARIABLES:
        np.lib.format.open_memmap(out / f"{v}.npy", mode="w+", dtype=np.float32, shape=shape)
    tasks = [(scenario, first, min(first + DAYS_PER_TASK, shape[0])) for first in range(0, shape[0], DAYS_PER_TASK)]
    with Pool(processes) as pool:
        pool.map(copy_days, tasks)
    for v in VARIABLES:
        if np.isnan(np.load(out / f"{v}.npy", mmap_mode="r")[::997]).any():
            raise SystemExit(f"{scenario}: missing values in {v}")
    (out / "DONE").write_text("ok\n")
    print(f"{scenario}: {year[0]}-{year[-1]}, {shape[0]} days converted")


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:3]))
