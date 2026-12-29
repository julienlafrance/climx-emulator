"""Assemble les blocs results/full_gpu/<tag>/blk_XX.npz → carte (86, 15, 192, 288) → parquet Kaggle (writer officiel).
Usage : assemble_full.py TAG [décimales] (sans décimales : comportement inchangé, float32)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(os.environ.get("CLIMX_ROOT", ".")).resolve()
sys.path.insert(0, str(ROOT / "ClimX")); sys.path.insert(0, str(ROOT / "ClimX/src/utils")); sys.path.insert(0, str(ROOT / "scripts"))
from src.utils import kaggle_submission as ks  # noqa: E402
from original_data_values import LAT, LON  # noqa: E402
import gpu_idx as GI  # noqa: E402


def main() -> None:
    tag = sys.argv[1]
    src = ROOT / "results/full_gpu" / tag
    files = sorted(src.glob("blk_[0-9][0-9].npz"))  # strict : exclut tout temporaire
    full = np.full((86, 15, 192, 288), np.nan, np.float32)
    for f in files:
        z = np.load(f); a, b = z["rows"]
        full[:, :, a:b, :] = z["pred"].reshape(86, 15, b - a, 288)
    missing = np.isnan(full[0, 0]).any(1).nonzero()[0]
    assert len(missing) == 0, f"lignes de latitude manquantes : {missing}"
    assert np.isfinite(full).all()
    if len(sys.argv) > 2:  # arrondi optionnel en float64 (ex. 3 : parquet plus compact pour une table à valeurs continues)
        full = np.round(full.astype(np.float64), int(sys.argv[2]))
    time = np.array([np.datetime64(f"{y}-01-01", "ns") for y in range(2015, 2101)])
    ds = xr.Dataset({n: xr.DataArray(full[:, k], dims=("time", "lat", "lon")) for k, n in enumerate(GI.INDEX_ORDER)},
                    coords={"time": time, "lat": np.asarray(LAT), "lon": np.asarray(LON)})
    out = ROOT / "submissions" / tag
    out.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out / "indices_full.nc")
    path = ks.write_kaggle_submission_parquet(ds, out / "submission.parquet")
    df = pd.read_parquet(path)
    assert len(df) == 4_755_456 and list(df.columns) == ["row_id", *ks.CLIMX_INDEX_COLUMNS]
    lines = [f"{tag}: {len(files)} blocs, {path} ({path.stat().st_size/1e6:.1f} Mo)"]
    for k, n in enumerate(GI.INDEX_ORDER):
        x = full[:, k]; sat = ((x[:-1] == 365).all(0)).sum()
        lines.append(f"  {n:7s} min {x.min():9.3f} moy {x.mean():9.3f} max {x.max():9.3f} | cellules 365 sauf 2100 : {sat}")
    (out / "resume.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
