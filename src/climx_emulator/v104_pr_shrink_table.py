"""v104 — table de rétrécissement des cibles PLUIE pour la finale (v102b, « ana λ ») : indices des 423 années d'entraînement (hist + 3 SSP)
pris dans cv_ssp370_idx (train_idx 337 + gt_holdout ssp370 86), quadratique en G par case (cible pluie de la recette), 50 analogues
lointains (≥ 2000 km) par forme de réponse standardisée (15 indices, grille de 20 G), réponse analogue moyenne sur le chemin G de la finale
(G245 + G_shift + G_corr). Écrit results/pr_shrink_<tag>.npz : P0 (86, 6, 55296) quad, ZANA (86, 6, 55296) = μ + σ·z̄ (NaN océan), meta.
gpu_full mélange (1−λ)·quad + λ·ZANA via --pr_shrink FICHIER --pr_shrink_lam λ. Usage : v104_pr_shrink_table.py <tag> [G_shift] [G_corr.csv]"""

import glob, os, sys, time, numpy as np, polars as pl
from climx_emulator.config import ROOT

ROOT = str(ROOT)
sys.path.insert(0, f"{ROOT}/ClimX")
import rnNSE
from climx_emulator import gpu_idx as GI

tag = sys.argv[1]
GSHIFT = float(sys.argv[2]) if len(sys.argv) > 2 else -0.0573
GCORR = sys.argv[3] if len(sys.argv) > 3 else f"{ROOT}/results/G_corr_o6c12.csv"
t0 = time.time()
IDX = list(GI.INDEX_ORDER)
DMIN = 2000.0
K = 50
mask, lats = rnNSE._decode_mask()
maskf = mask.reshape(-1)
land = np.where(maskf >= 0)[0]
Cl = len(land)
NC = 192 * 288
lat_c = np.repeat(lats, 288)[land]
lon_c = np.tile(np.arange(288) * 1.25, 192)[land]
files = sorted(glob.glob(f"{ROOT}/results/full_gpu/cv_ssp370_idx/blk_[0-9][0-9].npz"))
z0 = np.load(files[0])
n_tr = len(z0["train_scn"])
T = len(z0["holdout_G"])
n = n_tr + T
Y = np.zeros((n, 15, NC), np.float32)
for f in files:
    z = np.load(f)
    r0, r1 = z["rows"]
    cols = slice(r0 * 288, r1 * 288)
    Y[:n_tr, :, cols] = z["train_idx"].reshape(n_tr, 15, -1)
    Y[n_tr:, :, cols] = z["gt_holdout"].reshape(T, 15, -1)
scn = np.concatenate([z0["train_scn"], np.array(["ssp370"] * T)])
yr = np.concatenate([z0["train_year"], z0["holdout_years"]])
G = np.concatenate([z0["train_G"], z0["holdout_G"]]).astype(np.float64)
# contrôle : 423 années = années d'entraînement de la finale, G identiques à G_forced.csv
gf = pl.read_csv(f"{ROOT}/data/derived/G_forced.csv")
gmap = {(s, int(y)): g for s, y, g in zip(gf["scenario"], gf["year"], gf["G"])}
assert n == 423 and sorted(set(scn)) == ["historical", "ssp126", "ssp370", "ssp585"], (n, set(scn))
dG = np.array([G[i] - gmap[(scn[i], int(yr[i]))] for i in range(n)])
print(f"423 années ; écart max |G − G_forced.csv| = {np.abs(dG).max():.2e} K", flush=True)
assert n == 423
# chemin G de la finale
g245 = gf.filter(pl.col("scenario") == "ssp245").sort("year")
years = g245["year"].to_numpy()
G245 = g245["G"].to_numpy().astype(np.float64)
assert years[0] == 2015 and years[-1] == 2100 and len(years) == 86
gc = pl.read_csv(GCORR)
cmap = dict(zip(gc["year"], gc["dG"]))
Gpath = G245 + GSHIFT + np.array([cmap[int(y)] for y in years])
print(
    f"chemin G : G_shift {GSHIFT:+.4f}, G_corr moyenne {np.mean([cmap[int(y)] for y in years]):+.4f} K, max |.| {np.abs([cmap[int(y)] for y in years]).max():.3f} K",
    flush=True,
)
Yl = Y[:, :, land].astype(np.float64)
X = np.stack([np.ones_like(G), G, G**2], 1)
coef = np.linalg.lstsq(X, Yl.reshape(n, -1), rcond=None)[0]  # (3, 15*Cl)
Xp = np.stack([np.ones_like(Gpath), Gpath, Gpath**2], 1)
P0 = (Xp @ coef).reshape(T, 15, Cl)
mu, sd = Yl.mean(0), Yl.std(0)
sdf = np.maximum(sd, 1e-9)
Z = (P0 - mu[None]) / sdf[None]
Z[:, sd < 1e-9] = 0.0
gg = np.linspace(G.min(), G.max(), 20)
Xg = np.stack([np.ones_like(gg), gg, gg**2], 1)
Zg = ((Xg @ coef).reshape(20, 15, Cl) - mu[None]) / sdf[None]
Zg[:, sd < 1e-9] = 0.0
F = Zg.reshape(300, Cl).T
F = F - F.mean(0)
F = F / np.maximum(F.std(0), 1e-9)


def geo_far(i0, i1):
    la1, lo1 = np.deg2rad(lat_c[i0:i1])[:, None], np.deg2rad(lon_c[i0:i1])[:, None]
    la2, lo2 = np.deg2rad(lat_c)[None], np.deg2rad(lon_c)[None]
    return (
        6371.0 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
        >= DMIN
    )


nb = np.zeros((Cl, K), np.int64)
sq = (F**2).sum(1)
for i0 in range(0, Cl, 1024):
    i1 = min(Cl, i0 + 1024)
    d2 = sq[i0:i1, None] + sq[None] - 2 * F[i0:i1] @ F.T
    d2[~geo_far(i0, i1)] = np.inf
    nb[i0:i1] = np.argpartition(d2, K, axis=1)[:, :K]
kP = [IDX.index(x) for x in ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")]
Zana = np.zeros((T, 6, Cl))
for i0 in range(0, Cl, 2048):
    i1 = min(Cl, i0 + 2048)
    Zana[:, :, i0:i1] = Z[:, kP][:, :, nb[i0:i1]].mean(-1)
ZANA = mu[kP][None] + sdf[kP][None] * Zana  # cible analogue (86, 6, Cl)
P0f = np.full((T, 6, NC), np.nan, np.float32)
ZAf = np.full((T, 6, NC), np.nan, np.float32)
P0f[:, :, land] = P0[:, kP]
ZAf[:, :, land] = ZANA
out = f"{ROOT}/results/pr_shrink_{tag}.npz"
np.savez(
    out,
    P0=P0f,
    ZANA=ZAf,
    years=years,
    Gpath=Gpath,
    land=land,
    nb=nb,
    K=K,
    DMIN=DMIN,
    G_shift=GSHIFT,
    G_corr=GCORR,
    kP=np.array(kP),
    pr_order=np.array(["Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]),
)
d = ZANA - P0[:, kP]
print(
    f"écrit {out} ; |ZANA − quad| moyen par indice : "
    + " ".join(f"{IDX[k]}:{np.abs(d[:, j]).mean():.3f}" for j, k in enumerate(kP))
    + f" ; distance géo médiane du 1er analogue {np.median(6371 * 2 * np.arcsin(np.sqrt(np.sin((np.deg2rad(lat_c[nb[:, 0]]) - np.deg2rad(lat_c)) / 2) ** 2 + np.cos(np.deg2rad(lat_c)) * np.cos(np.deg2rad(lat_c[nb[:, 0]])) * np.sin((np.deg2rad(lon_c[nb[:, 0]]) - np.deg2rad(lon_c)) / 2) ** 2))):.0f} km ; {time.time() - t0:.0f}s"
)
