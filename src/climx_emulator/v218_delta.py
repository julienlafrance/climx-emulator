"""v218 (18/11) — écarts de cibles « fenêtre plus large après 2035 » pour la chaîne (--tgt_delta_file, clés D pluie et DT température) :
pour chaque indice T (T_ORDER, GSL exclu par construction) et pluie (PR_ORDER), 0,75·(LL h 1,0 − LL h 0,65) des années SSP d'entraînement au
G cible, années ≥ 2035 seulement (0 avant), 0 hors terre. Validation : G du tenu ; final : G ssp245 + G_shift + G_corr, 3 SSP.
Réglages fixés au test de passage v217. Usage : v218_delta.py <tenu|final>"""

import glob, os, sys, numpy as np, pandas as pd
from climx_emulator import cvfold_common as cf, gpu_opt_c2 as GO
from climx_emulator.config import ROOT

ROOT = str(ROOT)
IO = cf.IDX
N = 192 * 288
held = sys.argv[1]
F_, H0, H1, Y0 = 0.75, 0.65, 1.0, 2035


def llm(Gf, Gq, h):
    dG = Gf[None, :] - Gq[:, None]
    w = np.exp(-0.5 * (dG / h) ** 2)
    S0, S1, S2 = w.sum(1, keepdims=True), (w * dG).sum(1, keepdims=True), (w * dG**2).sum(1, keepdims=True)
    return w * (S2 - dG * S1) / np.maximum(S0 * S2 - S1**2, 1e-12)


import rnNSE

m_, _ = rnNSE._decode_mask()
land = np.where(m_.reshape(-1) >= 0)[0]
src = "ssp370" if held == "final" else held
files = sorted(glob.glob(f"{ROOT}/results/full_gpu/cv_{src}_idx/blk_[0-9][0-9].npz"))
z0 = np.load(files[0])
if held == "final":  # 3 SSP : années d'entraînement de cv_ssp370_idx (126, 585) + vérité tenue 370
    ssp = z0["train_scn"] != "historical"
    Y = np.zeros((int(ssp.sum()) + 86, 15, N), np.float32)
    for f in files:
        z = np.load(f)
        r0, r1 = z["rows"]
        Y[: int(ssp.sum()), :, r0 * 288 : r1 * 288] = z["train_idx"][ssp].reshape(int(ssp.sum()), 15, -1)
        Y[int(ssp.sum()) :, :, r0 * 288 : r1 * 288] = z["gt_holdout"]
    Gf = np.concatenate([z0["train_G"][ssp], z0["holdout_G"]]).astype(np.float64)
    G = pd.read_csv(f"{ROOT}/data/derived/G_forced.csv")
    g = G[G.scenario == "ssp245"].set_index("year")["G"].reindex(range(2015, 2101)).values - 0.0573
    gc = pd.read_csv(f"{ROOT}/results/G_corr_o6c12.csv").set_index("year")["dG"].reindex(range(2015, 2101)).fillna(0.0).values
    Gq = g + gc
    yrs = np.arange(2015, 2101)
else:
    ssp = z0["train_scn"] != "historical"
    Y = np.zeros((int(ssp.sum()), 15, N), np.float32)
    for f in files:
        z = np.load(f)
        r0, r1 = z["rows"]
        Y[:, :, r0 * 288 : r1 * 288] = z["train_idx"][ssp].reshape(int(ssp.sum()), 15, -1)
    Gf = z0["train_G"][ssp].astype(np.float64)
    Gq = z0["holdout_G"].astype(np.float64)
    yrs = z0["holdout_years"]
Yl = Y[:, :, land].astype(np.float64)
Dl = F_ * np.einsum("tn,nkc->tkc", llm(Gf, Gq, H1) - llm(Gf, Gq, H0), Yl)
Dl[yrs < Y0] = 0.0
DT = np.zeros((86, 8, N), np.float32)
DP = np.zeros((86, 6, N), np.float32)
for j, n in enumerate(GO.T_ORDER):
    DT[:, j][:, land] = Dl[:, IO.index(n)]
for j, n in enumerate(GO.PR_ORDER):
    DP[:, j][:, land] = Dl[:, IO.index(n)]
np.savez(f"{ROOT}/results/v218_delta_{held}.npz", D=DP, DT=DT, holdout=held)
print(
    f"{held} : {len(Gf)} années d'entraînement, G cible {Gq.min():.2f}-{Gq.max():.2f} ; |DT| moyen (≥ {Y0}) "
    + " ".join(f"{n} {np.abs(DT[yrs >= Y0][:, j][:, land]).mean():.3g}" for j, n in enumerate(GO.T_ORDER))
    + " ; |D| "
    + " ".join(f"{n} {np.abs(DP[yrs >= Y0][:, j][:, land]).mean():.3g}" for j, n in enumerate(GO.PR_ORDER))
)
