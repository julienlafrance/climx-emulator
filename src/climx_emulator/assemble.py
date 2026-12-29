"""Put the 48 blocks of a run together and write the submission file with the organisers' writer.

Usage: python -m climx_emulator.assemble TAG        writes submissions/TAG/{submission.parquet, indices_full.nc, summary.txt}
"""

import sys

import numpy as np
import xarray as xr

from climx_emulator.config import ROOT
from climx_emulator.indices import INDEX_ORDER
from climx_emulator.official import add_to_path


def main(tag: str) -> None:
    add_to_path()
    from src.utils import kaggle_submission
    from src.utils.original_data_values import LAT, LON

    fields = np.full((86, 15, 192, 288), np.nan, np.float32)
    files = sorted((ROOT / "results/full_gpu" / tag).glob("blk_[0-9][0-9].npz"))
    for path in files:
        with np.load(path) as block:
            first, stop = block["rows"]
            fields[:, :, first:stop] = block["pred"].reshape(86, 15, stop - first, 288)
    if not np.isfinite(fields).all():
        rows = np.unique(np.argwhere(~np.isfinite(fields))[:, 2])
        raise SystemExit(f"{tag}: latitude rows missing or not finite: {rows.tolist()}")

    time = np.array([np.datetime64(f"{y}-01-01", "ns") for y in range(2015, 2101)])
    coords = {"time": time, "lat": np.asarray(LAT), "lon": np.asarray(LON)}
    ds = xr.Dataset({n: (("time", "lat", "lon"), fields[:, k]) for k, n in enumerate(INDEX_ORDER)}, coords=coords)
    out = ROOT / "submissions" / tag
    out.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out / "indices_full.nc")
    path = kaggle_submission.write_kaggle_submission_parquet(ds, out / "submission.parquet")
    lines = [f"{tag}: {len(files)} blocks, {path.stat().st_size / 1e6:.1f} MB"]
    lines += [
        f"{n:7} min {x.min():9.3f}  mean {x.mean():9.3f}  max {x.max():9.3f}"
        for n, x in zip(INDEX_ORDER, fields.swapaxes(0, 1), strict=True)
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
