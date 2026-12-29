"""v150 (06/11) — quantiles mensuels TabICL fine-tuné (v144) précalculés HORS CHAÎNE pour la cible décalée de gpu_full
(--shift_tab_dir) : mêmes donneurs (SSP d'entraînement, ordre de gpu_full), même grille G (shift_grid points entre min et max de
G donneurs + G cibles), niveaux QD.LEVELS (17). Inférence en AJUSTEMENT CROISÉ comme la carte tabft de v142 : Q_src d'une année
donneuse prédit avec le contexte des années de l'autre parité ; Q_grille = moyenne des deux moitiés. Cases terre seulement (NaN en
mer : la chaîne y garde les quantiles LL). Sortie DIR/blk_NN.npz : g_d, g_grid, Qd_<v> (nyd, 12, 17, C), Qg_<v> (ngrid, 12, 17, C).
Usage (environnement TabICL) : v150_tab_quantiles.py <tenu|final> <blocs,> --ckpt CK --out DIR [--grid 25] [--G_shift −0.0573 --G_corr F]"""

import argparse, os, sys, time, numpy as np, pandas as pd, torch
from climx_emulator.config import ROOT

ROOT = str(ROOT)
sys.path.insert(0, f"{ROOT}/ClimX")
import rnNSE
from climx_emulator import gpu_idx as GI, gpu_qdm as QD
from climx_emulator.data import read_rows, time_axis

p = argparse.ArgumentParser()
p.add_argument("held")
p.add_argument("blocks")
p.add_argument("--ckpt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--grid", type=int, default=25)
p.add_argument("--device", default="cuda:0")
p.add_argument("--G_shift", type=float, default=0.0)
p.add_argument("--G_corr", default="")
p.add_argument("--skip_existing", action="store_true")
p.add_argument(
    "--hist_ctx",
    type=int,
    default=0,
    help="v216 : ajoute au CONTEXTE TabICL (pas aux donneurs) les jours historiques des années ≥ cette année, dans les deux moitiés (0 = non)",
)
p.add_argument(
    "--full_ctx",
    action="store_true",
    help="v234 : quantiles de GRILLE (Qg) avec le contexte COMPLET (toutes les années donneuses du mois) au lieu de la moyenne des deux moitiés ; Qd inchangé",
)
p.add_argument(
    "--vars",
    default="tas,tasmax,tasmin",
    help="v179 : variables calculées ; les autres sont écrites en NaN (la chaîne y garde les quantiles LL)",
)
a = p.parse_args()
dev = torch.device(a.device)
os.makedirs(f"{ROOT}/{a.out}", exist_ok=True)
TV = ("tas", "tasmax", "tasmin")
scn_all = ["historical", "ssp126", "ssp370", "ssp585"]
held = None if a.held == "final" else a.held
don = [s for s in scn_all if s not in ("historical", held)]
tm = {s: time_axis(s) for s in don + ([held] if held else [])}
G = pd.read_csv(f"{ROOT}/data/derived/G_forced.csv")
G = {s: G[G.scenario == s].set_index("year")["G"] for s in G.scenario.unique()}
mask, _ = rnNSE._decode_mask()
maskf = mask.reshape(-1)
YRS = {s: np.unique(tm[s]["year"]) for s in tm}
Gs = {s: torch.as_tensor(G[s].reindex(YRS[s]).values, device=dev, dtype=torch.float32) for s in don}
if held:
    Gt = torch.as_tensor(
        G[held].reindex(YRS[held]).values, device=dev, dtype=torch.float32
    )  # CV : sans G_shift / G_corr (comme les plis cv*)
else:
    y245 = np.arange(2015, 2101)
    Gt = torch.as_tensor(G["ssp245"].reindex(y245).values, device=dev, dtype=torch.float32) + a.G_shift
    if a.G_corr:
        gc = pd.read_csv(f"{ROOT}/{a.G_corr}" if not a.G_corr.startswith("/") else a.G_corr).set_index("year")["dG"]
        Gt = Gt + torch.as_tensor(gc.reindex(y245).fillna(0.0).values, device=dev, dtype=torch.float32)
offs = np.cumsum([0] + [len(YRS[s]) for s in don])
nyd = int(offs[-1])
if a.hist_ctx > 0:  # v216 : jours historiques ≥ hist_ctx ajoutés au contexte (même mois), G de leur année
    th = time_axis("historical")
    hsel = th["year"] >= a.hist_ctx
    mo_h = torch.as_tensor(th["month"][hsel], device=dev)
    gh64 = torch.as_tensor(G["historical"].reindex(th["year"][hsel]).values, device=dev, dtype=torch.float64)
    assert torch.isfinite(gh64).all(), "G historique manquant"
yi_d = torch.cat(
    [torch.as_tensor(np.searchsorted(YRS[s], tm[s]["year"]) + int(offs[i]), device=dev) for i, s in enumerate(don)]
)
mo_d = torch.cat([torch.as_tensor(tm[s]["month"], device=dev) for s in don])
g_d = torch.cat([Gs[s] for s in don])
G_all = torch.cat([g_d, Gt])
g_grid = torch.linspace(float(G_all.min()), float(G_all.max()), a.grid, device=dev)
from tabicl import TabICLRegressor

ld = TabICLRegressor(n_estimators=1, norm_methods="none", device=a.device, verbose=False)
ld._resolve_device()
ld._load_model()
model = ld.model_.to(dev)
model.load_state_dict(torch.load(f"{ROOT}/{a.ckpt}" if not a.ckpt.startswith("/") else a.ckpt, map_location=dev))
model.eval()
LVt = QD.LEVELS.to(dev).double()
ALq = torch.linspace(0, 1, 1001, device=dev, dtype=torch.float64)[1:-1]
half = torch.arange(nyd, device=dev) % 2 == 0
j = torch.searchsorted(ALq, LVt).clamp(1, 998)
wq = (LVt - ALq[j - 1]) / (ALq[j] - ALq[j - 1])
gd64, gg64 = g_d.double(), g_grid.double()
print(
    f"{a.held} : {len(don)} SSP donneurs {don}, {nyd} années, grille {a.grid} points [{float(g_grid.min()):.2f}, {float(g_grid.max()):.2f}]",
    flush=True,
)
for blk in [int(b) for b in a.blocks.split(",")]:
    fo = f"{ROOT}/{a.out}/blk_{blk:02d}.npz"
    if a.skip_existing and os.path.exists(fo):
        continue
    t0 = time.time()
    r0, r1 = blk * 4, blk * 4 + 4
    C = (r1 - r0) * 288
    land = np.where(maskf[r0 * 288 : r1 * 288] >= 0)[0]
    Cl = len(land)
    out = {"g_d": g_d.cpu().numpy(), "g_grid": g_grid.cpu().numpy(), "land": land}
    for v in TV:
        if v not in a.vars.split(","):
            out[f"Qd_{v}"] = np.full((nyd, 12, len(LVt), C), np.nan, np.float32)
            out[f"Qg_{v}"] = np.full((a.grid, 12, len(LVt), C), np.nan, np.float32)
            continue
        Xv = torch.cat([torch.as_tensor(read_rows(s, v, slice(r0, r1))[:, land], device=dev) for s in don]).double()
        Xh = (
            torch.as_tensor(read_rows("historical", v, slice(r0, r1))[hsel][:, land], device=dev).double()
            if a.hist_ctx > 0
            else None
        )
        Qd = torch.full((nyd, 12, len(LVt), C), float("nan"), device=dev)
        Qg = torch.full((a.grid, 12, len(LVt), C), float("nan"), device=dev)
        Qd_l = torch.zeros((nyd, 12, len(LVt), Cl), device=dev, dtype=torch.float64)
        Qg_l = torch.zeros((a.grid, 12, len(LVt), Cl), device=dev, dtype=torch.float64)
        for m in range(12):
            rows = (mo_d == m).nonzero(as_tuple=True)[0]
            yr = yi_d[rows]
            for hh in (True, False):
                ic = rows[half[yr] == hh]
                qy = torch.nonzero(half != hh).flatten()
                gc_ = gd64[yi_d[ic]]
                xcv = Xv[ic]
                if Xh is not None:
                    rh = (mo_h == m).nonzero(as_tuple=True)[0]
                    gc_ = torch.cat([gc_, gh64[rh]])
                    xcv = torch.cat([xcv, Xh[rh]])
                gm, gsd = gc_.mean(), gc_.std().clamp(min=1e-8)
                gqq = torch.cat([gd64[qy], gg64])
                Xr = torch.cat([(gc_ - gm) / gsd, (gqq - gm) / gsd]).float()[None, :, None]
                ym, ys = xcv.mean(0), xcv.std(0).clamp(min=1e-6)
                for c0 in range(0, Cl, 32):
                    cs = slice(c0, min(Cl, c0 + 32))
                    B = cs.stop - cs.start
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        q = model(
                            Xr.expand(B, -1, -1).contiguous(), ((xcv[:, cs] - ym[cs]) / ys[cs]).T.float().contiguous()
                        ).float()
                    q = torch.sort(q.double(), -1).values
                    qL = (q[..., j - 1] * (1 - wq) + q[..., j] * wq) * ys[cs][:, None, None] + ym[cs][
                        :, None, None
                    ]  # (B, nq, 17)
                    Qd_l[qy, m, :, cs] = qL[:, : len(qy)].permute(1, 2, 0)
                    Qg_l[:, m, :, cs] += 0.5 * qL[:, len(qy) :].permute(1, 2, 0)
            if a.full_ctx:  # v234 : Qg avec toutes les années en contexte
                gc_ = gd64[yi_d[rows]]
                xcv = Xv[rows]
                if Xh is not None:
                    gc_ = torch.cat([gc_, gh64[rh]])
                    xcv = torch.cat([xcv, Xh[rh]])
                gm, gsd = gc_.mean(), gc_.std().clamp(min=1e-8)
                Xr = torch.cat([(gc_ - gm) / gsd, (gg64 - gm) / gsd]).float()[None, :, None]
                ym, ys = xcv.mean(0), xcv.std(0).clamp(min=1e-6)
                for c0 in range(0, Cl, 32):
                    cs = slice(c0, min(Cl, c0 + 32))
                    B = cs.stop - cs.start
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        q = model(
                            Xr.expand(B, -1, -1).contiguous(), ((xcv[:, cs] - ym[cs]) / ys[cs]).T.float().contiguous()
                        ).float()
                    q = torch.sort(q.double(), -1).values
                    qL = (q[..., j - 1] * (1 - wq) + q[..., j] * wq) * ys[cs][:, None, None] + ym[cs][:, None, None]
                    Qg_l[:, m, :, cs] = qL.permute(1, 2, 0)
        Qd[..., land] = Qd_l.float()
        Qg[..., land] = Qg_l.float()
        out[f"Qd_{v}"] = Qd.cpu().numpy()
        out[f"Qg_{v}"] = Qg.cpu().numpy()
        del Xv, Xh, Qd_l, Qg_l
        print(f"  bloc {blk} {v} : {Cl} cases terre ({time.time() - t0:.0f}s)", flush=True)
    np.savez(fo, **out)
    print(f"bloc {blk} écrit ({time.time() - t0:.0f}s)", flush=True)
print("V150 FIN", flush=True)
