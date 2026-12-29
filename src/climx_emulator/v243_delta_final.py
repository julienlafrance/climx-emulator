"""v243 (26/11) — écart de cibles pluie FINAL pour la chaîne : écart v219 (fenêtre h 1,0 après 2035) + 0,5 × rétrécissement empirique-bayésien régional
(v241/v242 : +1,39/+4,47/+3,00 en chaîne). Même calcul que v241 mais sur historique + 3 SSP (années de cv_ssp370_idx + vérité ssp370) et au G de ssp245
corrigé (G_shift −0,0573 + G_corr_o6c12). Sortie results/v243_delta_final.npz (clés de v219 conservées, D remplacé). Usage : v243_delta_final.py"""

import glob, os, sys, numpy as np, pandas as pd
from climx_emulator import cvfold_common as cf, gpu_opt_c2 as GO
import rnNSE
from climx_emulator.config import ROOT

ROOT = str(ROOT)
IO = cf.IDX
N = 192 * 288
KP = [IO.index(n) for n in GO.PR_ORDER]
m_, _ = rnNSE._decode_mask()
mf = m_.reshape(-1)
L = np.where(mf >= 0)[0]
regl = mf[L]
regs = np.unique(regl)
files = sorted(glob.glob(f"{ROOT}/results/full_gpu/cv_ssp370_idx/blk_[0-9][0-9].npz"))
z0 = np.load(files[0])
n0 = len(z0["train_G"])
Y = np.zeros((n0 + 86, 6, N), np.float32)
for f in files:
    z = np.load(f)
    r0, r1 = z["rows"]
    c = slice(r0 * 288, r1 * 288)
    Y[:n0, :, c] = z["train_idx"].reshape(n0, 15, -1)[:, KP]
    Y[n0:, :, c] = z["gt_holdout"][:, KP]
G = np.concatenate([z0["train_G"], z0["holdout_G"]]).astype(np.float64)
n = len(G)
Y = Y[:, :, L].astype(np.float64)
Gc = pd.read_csv(f"{ROOT}/data/derived/G_forced.csv")
g = Gc[Gc.scenario == "ssp245"].set_index("year")["G"].reindex(range(2015, 2101)).values - 0.0573
Gh = g + pd.read_csv(f"{ROOT}/results/G_corr_o6c12.csv").set_index("year")["dG"].reindex(range(2015, 2101)).fillna(0.0).values
gm = G.mean()
g1 = G - gm
a_ = np.polyfit(g1, g1**2, 1)
X = np.stack([np.ones(n), g1, g1**2 - np.polyval(a_, g1)], 1)
V = np.linalg.inv(X.T @ X)
V2 = V[1:, 1:]
h1 = Gh - gm
Xh = np.stack([h1, h1**2 - np.polyval(a_, h1)], 1)
z9 = np.load(f"{ROOT}/results/v219_delta_final.npz")
out = {k: z9[k] for k in z9.files}
D = out["D"].astype(np.float32).copy()
print(
    f"{n} années d'entraînement (dont {int((np.arange(n) >= n0).sum())} ssp370), G entraînement [{G.min():.2f}, {G.max():.2f}], G ssp245 [{Gh.min():.2f}, {Gh.max():.2f}]"
)
for j, k in enumerate(KP):
    B = V @ X.T @ Y[:, j]
    res = Y[:, j] - X @ B
    s2 = (res**2).sum(0) / (n - 3)
    m = B[0]
    ok = (m > np.quantile(m, 0.02)) & (s2 > 0)
    th = B[1:] / np.where(ok, m, 1.0)
    s = s2 / np.where(ok, m, 1.0) ** 2
    ths = th.copy()
    for rc in regs:
        c = (regl == rc) & ok
        if c.sum() < 8:
            continue
        t = th[:, c]
        lo, hi = np.quantile(t, [0.02, 0.98], axis=1)
        tc = np.clip(t, lo[:, None], hi[:, None])
        mu = tc.mean(1)
        Sg = np.cov(tc) - s[c].mean() * V2
        ev, eV = np.linalg.eigh(Sg)
        Sg = (eV * np.maximum(ev, 0)) @ eV.T
        W = np.einsum("ab,nbc->nac", Sg, np.linalg.inv(Sg[None] + s[c][:, None, None] * V2[None]))
        ths[:, c] = mu[:, None] + np.einsum("nab,bn->an", W, t - mu[:, None])
    d = 0.5 * (Xh @ ((ths - th) * np.where(ok, m, 0.0)))
    D[:, j][:, L] += d.astype(np.float32)
    print(
        f"  {IO[k]:7s} |écart EB| moyen terre {np.abs(d).mean():.3g}, max {np.abs(d).max():.3g} ; niveau moyen {m.mean():.3g}",
        flush=True,
    )
assert np.isfinite(D).all()
out["D"] = D
np.savez(f"{ROOT}/results/v243_delta_final.npz", **out)
print("écrit results/v243_delta_final.npz, clés", list(out))
