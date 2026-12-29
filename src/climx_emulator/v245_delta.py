"""v245 (27/11) — écart de cibles « mémoire de l'état initial étendue » pour la chaîne (--tgt_delta_file, clés D pluie et DT température) : année 2015
seule, + 0,25 × résidu commun r̄ (moyenne sur les SSP d'entraînement du résidu in-sample indice − LL h 0,65 en 2015) pour WSDI (0,5 → 0,75), CSDI (0 → 0,25),
CWD, R95p, SDII, R10mm (0 → 0,25) ; réglage fixé par le test de passage v244 (+1,07/+1,61/+2,0e-4). Ajouté à l'écart pluie existant (validation :
v242_delta_<tenu> ; final : v243_delta_final). Final : 3 SSP (années de cv_ssp370_idx + vérité ssp370). Usage : v245_delta.py <tenu|final>"""

import glob, os, sys, numpy as np
from climx_emulator import cvfold_common as cf, gpu_opt_c2 as GO
import rnNSE
from climx_emulator.config import ROOT

ROOT = str(ROOT)
IO = cf.IDX
N = 192 * 288
held = sys.argv[1]
W = 0.25
SEL = ("WSDI", "CSDI", "CWD", "R95p", "SDII", "R10mm")
m_, _ = rnNSE._decode_mask()
L = np.where(m_.reshape(-1) >= 0)[0]
src = "ssp370" if held == "final" else held
files = sorted(glob.glob(f"{ROOT}/results/full_gpu/cv_{src}_idx/blk_[0-9][0-9].npz"))
z0 = np.load(files[0])
ssp = z0["train_scn"] != "historical"
ns = int(ssp.sum())
nx = 86 if held == "final" else 0
Y = np.zeros((ns + nx, 15, N), np.float32)
for f in files:
    z = np.load(f)
    r0, r1 = z["rows"]
    c = slice(r0 * 288, r1 * 288)
    Y[:ns, :, c] = z["train_idx"][ssp].reshape(ns, 15, -1)
    if nx:
        Y[ns:, :, c] = z["gt_holdout"]
G = np.concatenate([z0["train_G"][ssp], z0["holdout_G"]] if nx else [z0["train_G"][ssp]]).astype(np.float64)
yr = np.concatenate([z0["train_year"][ssp], z0["holdout_years"]] if nx else [z0["train_year"][ssp]])
Yl = Y[:, :, L].astype(np.float64)
i15 = np.where(yr == 2015)[0]
assert len(i15) == (3 if nx else 2), i15
rb = (Yl[i15] - np.einsum("tn,nkc->tkc", cf.ll_matrix(G, G[i15]), Yl)).mean(0)  # (15, cases terre)
z9 = np.load(f"{ROOT}/results/" + ("v243_delta_final.npz" if held == "final" else f"v242_delta_{held}.npz"))
D = z9["D"].astype(np.float32).copy()
DT = np.zeros((86, 8, N), np.float32)
for n in SEL:
    v = (W * rb[IO.index(n)]).astype(np.float32)
    if n in GO.PR_ORDER:
        D[0, GO.PR_ORDER.index(n)][L] += v
    else:
        DT[0, GO.T_ORDER.index(n)][L] = v
    print(f"{held} {n:5s} |écart 2015| moyen terre {np.abs(v).mean():.3g}, max {np.abs(v).max():.3g}")
assert np.isfinite(D).all() and np.isfinite(DT).all() and not DT[1:].any()
np.savez(f"{ROOT}/results/v245_delta_{held}.npz", D=D, DT=DT, holdout=held)
print("écrit", f"results/v245_delta_{held}.npz")
