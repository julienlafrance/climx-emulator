"""Construit G_forced.csv : G = régression instantanée de la GMST annuelle (moyenne cos-lat de tas, jeu lite 12 × 18) sur les
forçages annuels (log CO₂, CH₄, N₂O, CFC11eq + CF2CL2, SO2 + SO4_PR, BC_AX + BC_N + OM_NI ; aérosols = moyenne cos-lat
puis annuelle), design de v2_plafond.py, ajustée en poolant historical 1850-2014 + ssp126/370/585 puis évaluée sur les
5 scénarios (ssp245 : forçages seuls). Reproduit data/derived/G_forced.csv à 3e-8 K près (sommation dans un autre ordre).
Usage : make_G_forced.py OUT.csv [EXCLUDED_SCENARIO ...] : an excluded scenario does not enter the regression."""

import os, sys, warnings, numpy as np, polars as pl, xarray as xr

warnings.filterwarnings("ignore")
from climx_emulator.config import ROOT

ROOT = str(ROOT)
D = f"{ROOT}/data/lite/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
GHG = ["CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AER = ["SO2", "BC_AX", "BC_N", "SO4_PR", "OM_NI"]


def op(n):
    ds = xr.open_dataset(D + n + ".nc", decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    return ds.isel(forcing_scenario=0) if "forcing_scenario" in ds.dims and ds.sizes["forcing_scenario"] == 1 else ds


def forc(ds):
    yrs = np.array([t.year for t in ds.time_year.values])
    out = {g: ds[g].values.astype(float) for g in GHG}
    w = np.cos(np.deg2rad(ds.lat))
    my = np.array([t.year for t in ds.time_month.values])
    for a in AER:
        gm = ds[a].weighted(w).mean(("lat", "lon")).values
        out[a] = np.array([gm[my == y].mean() for y in yrs])
    return yrs, out


def gmst(names):
    yy, gg = [], []
    for n in names:
        ds = op(n)
        w = np.cos(np.deg2rad(ds.lat))
        g = ds.tas.weighted(w).mean(("lat", "lon")).values
        y = np.array([t.year for t in ds.time.values])
        u = np.unique(y)
        yy.append(u)
        gg.append(np.array([g[y == k].mean() for k in u]))
    return np.concatenate(yy), np.concatenate(gg)


def design(f):
    return np.column_stack(
        [
            np.ones(len(f["CO2_LBC"])),
            np.log(f["CO2_LBC"]),
            f["CH4_LBC"],
            f["N2O_LBC"],
            f["CFC11eq_LBC"] + f["CF2CL2_LBC"],
            f["SO2"] + f["SO4_PR"],
            f["BC_AX"] + f["BC_N"] + f["OM_NI"],
        ]
    )


EXCLUDED = sys.argv[2:]
F = {
    "historical": forc(op("hist_train_1932_2014"))
}  # les forçages historiques complets (1850-2014) sont dans chaque fichier hist
fa = op("forcings_all")
for s in ("ssp126", "ssp245", "ssp370", "ssp585"):
    F[s] = forc(fa.sel(forcing_scenario=s))
T = {
    "historical": gmst(["hist_train_1850_1931", "hist_train_1932_2014"]),
    **{s: gmst([f"train_{s}"]) for s in ("ssp126", "ssp370", "ssp585")},
}
A, y = [], []
for s, (ty, tg) in T.items():
    if s in EXCLUDED:
        continue  # held-out scenario: forcings only, like ssp245
    yrs, f = F[s]
    assert (yrs == ty).all(), s
    A.append(design(f))
    y.append(tg)
A, y = np.vstack(A), np.concatenate(y)
beta, *_ = np.linalg.lstsq(A, y, rcond=None)
print(f"{len(y)} années d'entraînement, R² {1 - np.var(y - A @ beta) / np.var(y):.4f}")
out = pl.concat(
    [
        pl.DataFrame({"scenario": s, "year": F[s][0], "G": design(F[s][1]) @ beta})
        for s in ("historical", "ssp126", "ssp370", "ssp245", "ssp585")
    ]
)
out.write_csv(sys.argv[1])
if os.path.exists(f"{ROOT}/data/derived/G_forced.csv") and not EXCLUDED:
    ref = pl.read_csv(f"{ROOT}/data/derived/G_forced.csv")
    d = out.join(ref, on=["scenario", "year"], suffix="_ref").with_columns((pl.col("G") - pl.col("G_ref")).abs().alias("d"))
    print(f"écart à data/derived/G_forced.csv : {d.height}/{ref.height} lignes appariées, max |ΔG| {d['d'].max():.1e} K")
