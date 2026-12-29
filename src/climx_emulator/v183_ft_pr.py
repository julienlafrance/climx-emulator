"""v183 (09/11) — comme v144, pour la PLUIE journalière (pr) : y = racine cubique de pr en mm/j (queue écrasée ; quantiles
équivariants, retour exact par puissance 3) ; critère d'arrêt = CRPS des jours tenus en mm/j contre le mélange à noyau. Banque
results/v183_bank_pr_e<every>.npz. Usage : v183_ft_pr.py --held ssp370 --out DIR [--steps 2000]

v144 — FINE-TUNING de TabICL v2 comme estimateur de la LOI CONDITIONNELLE des valeurs journalières sachant G (brique du transport :
Q_src = quantiles au G de l'année donneuse, Q_tgt = quantiles au G*, carte de Monge = composition). Réponse au constat v142 : en
zéro-shot, l'année requête est dans le contexte → TabICL colle à son anomalie (corr 0,31) ; en croisé, il fait pire que la LL (2,53 K
contre 2,09 sur une case). Ici :
  tâche = (case, variable, mois) ; contexte = jours du mois pour la MOITIÉ des années des 2 SSP d'entraînement (X = G, y = valeur) ;
  requête = jours d'AUTRES années (jamais dans le contexte) ; perte = pinball sur les 999 quantiles de la tête (= CRPS, score propre de
  la loi conditionnelle, hors année) ; X et y standardisés par tâche (statistiques du contexte).
Protocole v112 : le scénario tenu n'apparaît dans AUCUNE tâche ; 80 % des cases échantillonnées pour l'entraînement, 20 % en validation.
Critère d'arrêt : sur les cases de validation (contexte = années paires, requête = années impaires), le CRPS sur les jours tenus doit
battre le mélange à noyau h = 0,65 des jours du contexte (même information : G seul). Le premier critère (écart aux quantiles d'UNE année,
≈ W2) favorisait par construction le barycentre (LL des quantiles année-mois) contre une loi prédictive (mélange sur les années) :
rapporté, non sélectif. Usage : v144_ft_transport.py --held ssp370 --out DIR [--steps 2000]"""

import argparse, json, os, time, numpy as np, torch
from pathlib import Path
from climx_emulator.config import ROOT

NP = ROOT / "data/full_np"
p = argparse.ArgumentParser()
p.add_argument("--held", default="ssp370")
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--tc", type=int, default=2048)
p.add_argument("--tq", type=int, default=256)
p.add_argument("--every", type=int, default=8)
p.add_argument("--val_every", type=int, default=250)
p.add_argument("--n_val", type=int, default=480)
p.add_argument("--device", default="cuda:0")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--split_seed", type=int, default=-1)
p.add_argument("--dry", action="store_true")
p.add_argument("--freeze", default="")
p.add_argument("--extract_only", action="store_true")
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
dev = torch.device(a.device)
if a.dry:
    a.steps, a.n_val, a.val_every, a.batch = 20, 24, 10, 4
torch.manual_seed(a.seed)
SPS = a.seed if a.split_seed < 0 else a.split_seed
rng = np.random.default_rng(
    SPS
)  # v185 (10/11) : partage cases/validation fixé par --split_seed (ensemble de graines sans fuite)
TV = ("pr",)
SSP = ["ssp126", "ssp370", "ssp585"]
# --- banque : une case terre sur `every`, 3 SSP, 3 variables (extraite une fois)
bank = ROOT / f"results/v183_bank_pr_e{a.every}.npz"
if not bank.exists():
    import sys

    sys.path.insert(0, str(ROOT / "ClimX"))
    import rnNSE

    mask, _ = rnNSE._decode_mask()
    land = np.where(mask.reshape(-1) >= 0)[0]
    cells = land[:: a.every]
    D = {}
    for s in SSP:
        tm = np.load(NP / s / "time.npz")
        D[f"{s}_year"], D[f"{s}_month"] = tm["year"], tm["month"]
        for v in TV:
            arr = np.load(NP / s / f"{v}.npy", mmap_mode="r")
            o = np.empty((arr.shape[0], len(cells)), np.float32)
            for b in range(48):
                m = (cells >= b * 4 * 288) & (cells < (b + 1) * 4 * 288)
                if m.any():
                    o[:, m] = np.ascontiguousarray(arr[:, b * 4 : (b + 1) * 4, :]).reshape(arr.shape[0], -1)[
                        :, cells[m] - b * 4 * 288
                    ]
            D[f"{s}_{v}"] = o
            print(f"banque {s} {v} : {o.shape} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(bank, cells=cells, **D)
if a.extract_only:
    raise SystemExit(f"banque {bank} prête")
Z = np.load(bank)
cells = Z["cells"]
NC = len(cells)
import pandas as pd

Gc = pd.read_csv(ROOT / "data/derived/G_forced.csv")
TR = [s for s in SSP if s != a.held]
Gy = {s: Gc[Gc.scenario == s].set_index("year")["G"] for s in TR}
DAT = {}  # (variable, mois) → valeurs (jours, cases), G des jours, identifiant d'année des jours
TM = {s: (Z[f"{s}_year"], Z[f"{s}_month"]) for s in TR}
for v in TV:
    ARR = {
        s: np.cbrt(Z[f"{s}_{v}"].astype(np.float64) * 86400.0).astype(np.float32) for s in TR
    }  # v183 : racine cubique des mm/j
    for m in range(12):
        xs, gs, ys = [], [], []
        for s in TR:
            yr, mo = TM[s]
            sel = (mo == m + 1) if mo.max() == 12 else (mo == m)
            xs.append(ARR[s][sel])
            gs.append(Gy[s].reindex(yr[sel]).values)
            ys.append(np.array([f"{s}{y}" for y in yr[sel]]))
        DAT[(v, m)] = (np.concatenate(xs), np.concatenate(gs).astype(np.float64), np.concatenate(ys))
    del ARR
YEARS = np.unique(DAT[(TV[0], 0)][2])
NY = len(YEARS)
print(f"{NC} cases, {NY} années ({TR}), tenu {a.held} absent ({time.time() - t0:.0f}s)", flush=True)
perm = rng.permutation(NC)
cells_tr, cells_va = perm[: int(0.8 * NC)], perm[int(0.8 * NC) :]


def task(c, v, m, ctx_years, q_years, tc, tq, r):
    x, g, yid = DAT[(v, m)]
    xc = x[:, c].astype(np.float64)
    ic = np.where(np.isin(yid, ctx_years))[0]
    iq = np.where(np.isin(yid, q_years))[0]
    if tc and len(ic) > tc:
        ic = r.choice(ic, tc, replace=False)
    if tq and len(iq) > tq:
        iq = r.choice(iq, tq, replace=False)
    ym, ys = xc[ic].mean(), max(xc[ic].std(), 1e-6)
    gm, gsd = g[ic].mean(), max(g[ic].std(), 1e-8)
    X = np.concatenate([(g[ic] - gm) / gsd, (g[iq] - gm) / gsd])[:, None]
    return X, (xc[ic] - ym) / ys, (xc[iq] - ym) / ys, (ym, ys), g[iq], yid[iq]


def batch(nb, cl, r):
    Xs, yc, yq = [], [], []
    for _ in range(nb):
        yy = r.permutation(YEARS)
        t = task(
            int(r.choice(cl)), TV[int(r.integers(len(TV)))], int(r.integers(12)), yy[: NY // 2], yy[NY // 2 :], a.tc, a.tq, r
        )
        Xs.append(t[0])
        yc.append(t[1])
        yq.append(t[2])
    return (
        torch.tensor(np.stack(Xs), dtype=torch.float32, device=dev),
        torch.tensor(np.stack(yc), dtype=torch.float32, device=dev),
        torch.tensor(np.stack(yq), dtype=torch.float32, device=dev),
    )


from tabicl import TabICLRegressor

ld = TabICLRegressor(n_estimators=1, norm_methods="none", device=a.device, verbose=False)
ld._resolve_device()
ld._load_model()
model = ld.model_.to(dev)
frz = {"col": model.col_embedder, "row": model.row_interactor, "icl": model.icl_predictor}
for nm in filter(None, a.freeze.split(",")):
    for p_ in frz[nm].parameters():
        p_.requires_grad = False
params = [p_ for p_ in model.parameters() if p_.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, a.steps))))
)
ALPHA = None


def pinball(q, y):
    global ALPHA
    if ALPHA is None:
        ALPHA = torch.linspace(0, 1, q.shape[-1] + 2, device=q.device)[1:-1]
    d = y.unsqueeze(-1) - q
    return torch.maximum(ALPHA * d, (ALPHA - 1) * d).mean()


ev, od = YEARS[0::2], YEARS[1::2]
rv = np.random.default_rng(SPS + 1)
VAL = [(int(rv.choice(cells_va)), TV[int(rv.integers(len(TV)))], int(rv.integers(12))) for _ in range(a.n_val)]
LVE = np.linspace(0.01, 0.99, 99)


def ll_w(gc, gq, h=0.65):
    dG = gc[None, :] - gq[:, None]
    w = np.exp(-0.5 * (dG / h) ** 2)
    S0, S1, S2 = w.sum(1, keepdims=True), (w * dG).sum(1, keepdims=True), (w * dG**2).sum(1, keepdims=True)
    return w * (S2 - dG * S1) / np.maximum(S0 * S2 - S1**2, 1e-12)


def wq(vals, w, levels):  # quantiles pondérés (CDF empirique pondérée, milieux de masse)
    o = np.argsort(vals)
    v_, w_ = vals[o], w[o]
    cw = (np.cumsum(w_) - 0.5 * w_) / w_.sum()
    return np.interp(levels, cw, v_)


ALE = np.linspace(0, 1, 1001)[1:-1]


def crps(qs, y):  # pinball moyen sur les 999 niveaux, qs (999,), y (n,) → moyenne sur les jours
    d = y[:, None] - qs[None, :]
    return float(np.maximum(ALE * d, (ALE - 1) * d).mean())


@torch.no_grad()
def evaluate(tag):
    """Par tâche (case de validation, variable, mois ; contexte = années paires, requête = années impaires) :
    (i) CRPS sur les JOURS des années requête (pinball moyen des 999 quantiles) : TabICL contre le MÉLANGE à noyau des jours du contexte
        (poids gaussiens h = 0,65 en G, même information) — critère de sélection, cohérent avec la perte ;
    (ii) écart RMS à la fonction quantile empirique de l'année requête (≈ W2, favorise le barycentre) : TabICL contre la LL des quantiles
        année-mois (barycentre W2 local). Unités physiques (K)."""
    model.eval()
    c_t, c_n, e_t, e_l = [], [], [], []
    for c, v, m in VAL:
        x, g, yid = DAT[(v, m)]
        xc = x[:, c].astype(np.float64)
        ic = np.where(np.isin(yid, ev))[0]
        ym, ys = xc[ic].mean(), max(xc[ic].std(), 1e-6)
        gm, gsd = g[ic].mean(), max(g[ic].std(), 1e-8)
        Qe = {yy: np.quantile(xc[yid == yy], LVE) for yy in YEARS}
        gyr = {yy: g[yid == yy][0] for yy in YEARS}
        gq = np.array([gyr[yy] for yy in od])
        X = np.concatenate([(g[ic] - gm) / gsd, (gq - gm) / gsd])[None, :, None]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            q = (
                model(
                    torch.tensor(X, dtype=torch.float32, device=dev),
                    torch.tensor(((xc[ic] - ym) / ys)[None], dtype=torch.float32, device=dev),
                )
                .float()[0]
                .cpu()
                .numpy()
            )
        q = np.sort(q, 1) * ys + ym  # (n_od, 999) racine cubique
        q = np.clip(q, 0, None) ** 3
        xc = np.clip(xc, 0, None) ** 3
        Qe = {yy: np.quantile(xc[yid == yy], LVE) for yy in YEARS}  # v183 : mm/j
        ct, cn = [], []
        for j, yy in enumerate(od):
            yd = xc[yid == yy]
            ct.append(crps(q[j], yd))
            wk = np.exp(-0.5 * ((g[ic] - gq[j]) / 0.65) ** 2)
            cn.append(crps(wq(xc[ic], wk, ALE), yd))
        c_t.append(np.mean(ct))
        c_n.append(np.mean(cn))
        Qt = np.stack([np.interp(LVE, ALE, qq) for qq in q])
        Qc = np.stack([Qe[yy] for yy in ev])
        gc = np.array([gyr[yy] for yy in ev])
        Ql = np.maximum.accumulate(ll_w(gc, gq) @ Qc, axis=1)
        Qo = np.stack([Qe[yy] for yy in od])
        e_t.append(np.sqrt(((Qt - Qo) ** 2).mean()))
        e_l.append(np.sqrt(((Ql - Qo) ** 2).mean()))
    c_t, c_n, e_t, e_l = map(np.array, (c_t, c_n, e_t, e_l))
    model.train()
    r = dict(
        crps_tabicl=float(c_t.mean()),
        crps_noyau=float(c_n.mean()),
        crps_win=float(np.mean(c_t < c_n)),
        w2_tabicl=float(e_t.mean()),
        w2_ll=float(e_l.mean()),
    )
    print(
        f"  [{tag}] CRPS jours tenus (mm/j) : TabICL {r['crps_tabicl']:.4f} | mélange noyau {r['crps_noyau']:.4f} | TabICL meilleur sur {r['crps_win']:.0%} des tâches"
        f" ;; écart RMS quantiles de l'année : TabICL {r['w2_tabicl']:.4f} | LL {r['w2_ll']:.4f}",
        flush=True,
    )
    return r


hist = [dict(step=0, **evaluate("zéro-shot"))]
best = hist[0]["crps_tabicl"]
torch.save(model.state_dict(), out / "best.pt")
losses = []
t1 = time.time()
rb = np.random.default_rng(a.seed + 2)
for step in range(1, a.steps + 1):
    X, yc, yq = batch(a.batch, cells_tr, rb)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = pinball(model(X, yc).float(), yq)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    losses.append(loss.item())
    if step % 50 == 0:
        print(
            f"pas {step}/{a.steps} : pinball {np.mean(losses[-50:]):.4f} ; lr {sched.get_last_lr()[0]:.2e} ; {(time.time() - t1) / step:.2f} s/pas",
            flush=True,
        )
    if step % a.val_every == 0 or step == a.steps:
        r = evaluate(f"pas {step}")
        hist.append(dict(step=step, **r))
        if r["crps_tabicl"] < best:
            best = r["crps_tabicl"]
            torch.save(model.state_dict(), out / "best.pt")
            print(f"  → meilleur CRPS {best:.4f} mm/j, sauvegardé", flush=True)
        json.dump(dict(args=vars(a), hist=hist), open(out / "hist.json", "w"), indent=1)
print(
    f"FIN : CRPS zéro-shot {hist[0]['crps_tabicl']:.4f} mm/j → meilleur {best:.4f} mm/j ; mélange noyau {hist[0]['crps_noyau']:.4f} mm/j ; {time.time() - t0:.0f}s",
    flush=True,
)
