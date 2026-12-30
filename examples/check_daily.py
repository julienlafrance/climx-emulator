"""Check the emulated daily fields: the official indices computed on them must be the ones the chain reports.

Also prints how often the repairs broke the order tasmin <= tas <= tasmax.

Usage: python examples/check_daily.py ROOT MEMBERS      after an emulation run with --save_daily (tag lite_ssp370)
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

from climx_emulator import official
from climx_emulator.check_indices import TOLERANCE
from climx_emulator.indices import INDEX_ORDER
from climx_emulator.lite import PREFIX

UNITS = {"tas": "K", "tasmax": "K", "tasmin": "K", "pr": "kg m-2 s-1"}


def main(root: Path, members: int) -> int:
    lite = root / "data/lite"
    hist = xr.concat([official.open_daily(lite / f"{PREFIX}{n}.nc") for n in official.HISTORICAL], dim="time")
    calendar = official.open_daily(lite / f"{PREFIX}train_ssp370.nc")  # its calendar and grid; its values are replaced
    total = 0
    outside, inverted, worst = 0.0, 0.0, 0.0
    for m in range(members):
        with np.load(root / f"results/daily/lite_ssp370/blk_00_m{m:02d}.npz") as f:
            fields = {v: calendar[v].copy(data=f[v].reshape(calendar[v].shape)) for v in UNITS}
        t, x, n = (fields[v].values for v in ("tas", "tasmax", "tasmin"))
        outside += ((t < n) | (t > x)).mean() / members
        inverted += (n > x).mean() / members
        worst = max(worst, (n - x).max(), (t - x).max(), (n - t).max())
        for v, unit in UNITS.items():
            fields[v].attrs["units"] = unit
        total = total + official.indices(xr.Dataset(fields), hist)
    with np.load(root / "results/full_gpu/lite_ssp370/blk_00.npz") as f:
        reported = f["pred_holdout"].astype(np.float64)
    expected = total / members
    gap = np.abs(reported - expected)
    different = gap / np.maximum(np.abs(expected), 1) > TOLERANCE
    print(f"official indices of {members} members, mean compared with the prediction: {gap.size} values")
    for k, name in enumerate(INDEX_ORDER):
        print(f"{name:8} different {int(different[:, k].sum()):5d}   largest gap {gap[:, k].max():.2e}")
    print(f"tas outside [tasmin, tasmax]: {outside:.2%} of the daily values; tasmin above tasmax: {inverted:.2%}")
    print(f"largest inversion: {worst:.1f} K")
    return int(different.any())


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), int(sys.argv[2])))
