"""ETL pleine résolution : NetCDF (chunks journaliers zlib) → memmaps float32 (T, 192, 288) par scénario et variable,
en UNE passe séquentielle en temps, parallélisée par tranches temporelles (chaque chunk NetCDF n'est décodé qu'une fois).

Sortie : data/full_np/<scn>/{tas,tasmax,tasmin,pr}.npy + time.npz (year, month, doy, day) + DONE
Usage : etl_full.py <scn> [n_workers]      scn ∈ historical_1850_1931, historical_1932_2014, ssp126, ssp370, ssp585
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path(os.environ.get("CLIMX_ROOT", ".")).resolve()
FILES = {
    "historical_1850_1931": "NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1850_1931.nc",
    "historical_1932_2014": "NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1932_2014.nc",
    "ssp126": "NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc",
    "ssp370": "NorESM2-MM_r1i1p1f1_with_forcing_train_ssp370.nc",
    "ssp585": "NorESM2-MM_r1i1p1f1_with_forcing_train_ssp585.nc",
}
VARS = ["tas", "tasmax", "tasmin", "pr"]
CHUNK = 365  # jours par tâche


def worker(args):
    scn, t0, t1 = args
    src = ROOT / "data/full" / FILES[scn]
    out = ROOT / "data/full_np" / scn
    nc = netCDF4.Dataset(src, "r")
    for v in VARS:
        mm = np.load(out / f"{v}.npy", mmap_mode="r+")
        mm[t0:t1] = nc.variables[v][0, t0:t1, :, :].astype(np.float32)
        mm.flush(); del mm
    nc.close()
    return t0, t1


def main() -> None:
    scn = sys.argv[1]
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    src = ROOT / "data/full" / FILES[scn]
    out = ROOT / "data/full_np" / scn
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"{scn}: déjà fait"); return
    nc = netCDF4.Dataset(src, "r")
    T, nlat, nlon = len(nc.dimensions["time"]), len(nc.dimensions["lat"]), len(nc.dimensions["lon"])
    # axe temps (noleap) : décodage via netCDF4.num2date
    tv = nc.variables["time"]
    dates = netCDF4.num2date(tv[:], tv.units, getattr(tv, "calendar", "noleap"))
    year = np.array([d.year for d in dates], int); month = np.array([d.month for d in dates], int)
    day = np.array([d.day for d in dates], int)
    doy = np.array([d.timetuple().tm_yday if hasattr(d, "timetuple") else d.dayofyr for d in dates], int)
    np.savez(out / "time.npz", year=year, month=month - 1, doy=doy - 1, day=day,
             lat=nc.variables["lat"][:].astype(np.float64), lon=nc.variables["lon"][:].astype(np.float64))
    nc.close()
    for v in VARS:
        np.lib.format.open_memmap(out / f"{v}.npy", mode="w+", dtype=np.float32, shape=(T, nlat, nlon))
    tasks = [(scn, t0, min(t0 + CHUNK, T)) for t0 in range(0, T, CHUNK)]
    print(f"{scn}: T={T} ({year[0]}–{year[-1]}), {len(tasks)} tranches, {n_workers} workers", flush=True)
    with Pool(n_workers) as pool:
        for i, (t0, t1) in enumerate(pool.imap_unordered(worker, tasks)):
            if i % 10 == 0:
                print(f"  {i+1}/{len(tasks)} tranches", flush=True)
    # contrôle : pas de NaN, plages plausibles
    for v in VARS:
        mm = np.load(out / f"{v}.npy", mmap_mode="r")
        s = mm[::997]  # échantillon
        print(f"  {v}: min {float(s.min()):.4g} max {float(s.max()):.4g} nan {int(np.isnan(s).sum())}", flush=True)
    (out / "DONE").write_text("ok\n")
    print(f"{scn}: terminé", flush=True)


if __name__ == "__main__":
    main()
