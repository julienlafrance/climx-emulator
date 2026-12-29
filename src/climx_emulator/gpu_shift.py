"""Cible « ensemble décalé » (v41) en torch, par bloc : toutes les années donneuses (SSP d'entraînement) sont déplacées vers
un climat G* par décalage des moyennes mensuelles (quadratiques en G, base journalière interpolée) et, en option, par mise à
l'échelle de l'anomalie (écart-type intra-mois log-linéaire en G) ; les 15 indices sont recalculés sur chaque année déplacée
puis moyennés → F (ngrid, 15, C) sur une grille de G*, interpolée linéairement vers les G demandés. La pluie est multipliée
par le ratio mensuel des moyennes (log-linéaire en G) si pr_scale, sinon laissée telle quelle (indices pluie = climatologie)."""
from __future__ import annotations

import torch

from climx_emulator import gpu_idx as GI


def _fit_poly(g: torch.Tensor, Y: torch.Tensor, deg: int):
    gm, gs = g.mean(), g.std() + 1e-9
    z = ((g - gm) / gs).to(torch.float64)
    B = torch.stack([z ** k for k in range(deg + 1)], 1)
    coef = torch.linalg.pinv(B) @ Y.reshape(len(g), -1).to(torch.float64)
    return (coef, gm, gs, Y.shape[1:]), (B @ coef).reshape(len(g), *Y.shape[1:]).to(torch.float32)


def _eval_poly(fit, g: torch.Tensor) -> torch.Tensor:
    coef, gm, gs, sh = fit
    z = ((g - gm) / gs).to(torch.float64)
    B = torch.stack([z ** k for k in range(coef.shape[0])], 1)
    return (B @ coef).reshape(len(g), *sh).to(torch.float32)


def _wmean(I: torch.Tensor, g_d: torch.Tensor, gstar: torch.Tensor, hd: float) -> torch.Tensor:
    """Moyenne sur les années donneuses (axe 0) ; hd > 0 : poids ∝ exp(−(G_y−G*)²/2hd²) (donneurs proches en G favorisés :
    corrige le biais de forme de queue froide à faible réchauffement, v41w)."""
    if hd <= 0:
        return I.mean(0)
    w = torch.exp(-0.5 * ((g_d.to(I.device).float() - float(gstar)) / hd) ** 2); w = w / w.sum()
    return (w[:, None, None] * I).sum(0)


def _llm(g: torch.Tensor, gq: torch.Tensor, h) -> torch.Tensor:
    """Matrice de régression locale-linéaire (len(gq), len(g)), noyau gaussien h, float64. v220 : h peut être une fonction de gq
    (fenêtre adaptative : étroite au bord bas de G, plus large à l'intérieur)."""
    g, gq = g.to(torch.float64), gq.to(torch.float64); dG = g[None, :] - gq[:, None]
    hh = h(gq).to(torch.float64)[:, None] if callable(h) else h; w = torch.exp(-0.5 * (dG / hh) ** 2)
    S0, S1, S2 = w.sum(1, keepdim=True), (w * dG).sum(1, keepdim=True), (w * dG ** 2).sum(1, keepdim=True)
    return w * (S2 - dG * S1) / (S0 * S2 - S1 ** 2).clamp(min=1e-12)


_KP = [GI.INDEX_ORDER.index(n) for n in ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")]
_LVP = [0.0025, 0.005] + [round(0.01 * k, 2) for k in range(1, 100)] + [0.995, 0.9975]


def _atom_rank(x, yi_d, mo_d, nyd):
    """Rang u ∈ (0, 1) de chaque zéro dans l'atome de son (année, mois, case) : jours secs les plus proches d'un jour de pluie en haut."""
    dev = x.device; T, C = x.shape
    wet = x > 0; big = torch.full((C,), 1e4, device=dev, dtype=torch.float64); fwd = torch.empty_like(x); bwd = torch.empty_like(x)
    newy = torch.ones(T, dtype=torch.bool, device=dev); newy[1:] = yi_d[1:] != yi_d[:-1]; endy = torch.ones(T, dtype=torch.bool, device=dev); endy[:-1] = newy[1:]
    newy_l, endy_l = newy.tolist(), endy.tolist(); cur = big.clone()
    for t in range(T):
        if newy_l[t]: cur = big.clone()
        cur = torch.where(wet[t], torch.zeros_like(cur), cur + 1); fwd[t] = cur
    cur = big.clone()
    for t in range(T - 1, -1, -1):
        if endy_l[t]: cur = big.clone()
        cur = torch.where(wet[t], torch.zeros_like(cur), cur + 1); bwd[t] = cur
    dw = torch.minimum(fwd, bwd); zero = x <= 0; grp = (yi_d * 12 + mo_d)[:, None].expand(T, C)
    key = grp.double() * 1e6 + torch.where(zero, -dw, torch.full_like(x, 1e5)); order = torch.sort(key, dim=0, stable=True).indices  # stable : départage par ordre des jours, comme le tri CUDA du pli CV (vérifié 05/11)
    rank = torch.empty_like(order); rank.scatter_(0, order, torch.arange(T, device=dev)[:, None].expand(T, C).contiguous())
    first = torch.full((nyd * 12, C), 1 << 40, device=dev, dtype=torch.long).scatter_reduce(0, grp, rank, "amin")
    nz = torch.zeros((nyd * 12, C), device=dev, dtype=torch.float64).scatter_add(0, grp, zero.double())
    r_atom = ((rank - first.gather(0, grp)).double() + 0.5) / nz.gather(0, grp).clamp(min=1); del key, order, rank, first, nz, fwd, bwd, dw
    return r_atom


def _kant_pr_F(Xd, yi_d, mo_d, doy_d, g_d, g_grid, idx_fn, nyd, h, qtab_pr=None, qtab_pr_w: float = 0.5):
    """v143 (05/11) : indices pluie de l'ensemble transporté par couplage de Kantorovich 1-D par mois (monotone) entre la loi des
    jours au G de l'année donneuse et la loi au G* ; quantiles année-mois sur 103 niveaux lissés en G par LL (h), atome des zéros
    réparti uniformément en u ∈ [0, p0_src], jours secs les plus proches d'un jour de pluie en haut de l'atome. → (ngrid, 6, C)."""
    dev = Xd["pr"].device; LV = torch.tensor(_LVP, device=dev, dtype=torch.float64); L = len(LV); x = Xd["pr"].double(); T, C = x.shape
    starts = torch.cumsum(torch.tensor([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]), 0).to(dev); Qy = torch.empty((nyd, 12, L, C), device=dev, dtype=torch.float32)
    for m in range(12):
        sel = mo_d == m; pos = (doy_d[sel] - starts[m]).clamp(0, 30)
        buf = torch.full((nyd, 31, C), float("nan"), device=dev, dtype=torch.float64); buf[yi_d[sel], pos] = x[sel]
        srt, _ = torch.sort(buf, 1); cnt = (~torch.isnan(buf)).sum(1).double()
        pq = LV[None, :, None] * (cnt[:, None, :] - 1); lo = pq.floor().long(); hi = torch.minimum(lo + 1, (cnt[:, None, :] - 1).long()); fr = pq - lo
        Qy[:, m] = (torch.gather(srt, 1, lo) * (1 - fr) + torch.gather(srt, 1, hi) * fr).float(); del buf, srt
    fq = lambda gq: torch.cummax(torch.einsum("qn,nmlc->qmlc", _llm(g_d, gq, h).float(), Qy).clamp(min=0), dim=2).values  # noqa: E731
    Qs_all, Qt_all = fq(g_d), fq(g_grid); del Qy
    QSET = [(Qs_all, Qt_all, 1.0)]
    if qtab_pr is not None:  # v183 (09/11) : second transport avec les quantiles TabICL fine-tuné (pluie), mélangé avec le poids qtab_pr_w
        Qd_, Qg_ = qtab_pr
        Qs_tab = torch.where(torch.isnan(Qd_), Qs_all, torch.cummax(torch.nan_to_num(Qd_).clamp(min=0), dim=2).values)
        Qt_tab = torch.where(torch.isnan(Qg_), Qt_all, torch.cummax(torch.nan_to_num(Qg_).clamp(min=0), dim=2).values)
        QSET = [(Qs_all, Qt_all, 1.0 - qtab_pr_w), (Qs_tab, Qt_tab, qtab_pr_w)]
    r_atom = _atom_rank(x.cpu(), yi_d.cpu(), mo_d.cpu(), nyd).to(dev)  # rang dans l'atome sur CPU (05/11 : en finale, 258 années → OOM sur GPU)
    zero = x <= 0
    sl_y = [(yi_d == y).nonzero(as_tuple=True)[0] for y in range(nyd)]
    out = torch.zeros((len(g_grid), len(_KP), C), device=dev)

    def kant(xx, Qs, Qt, z0, ra):
        Qs, Qt = Qs.double(), Qt.double(); k = (xx[:, None, :] >= Qs).sum(1) - 1; kc = k.clamp(0, L - 2)
        gat = lambda Q, i: torch.gather(Q, 1, i[:, None, :])[:, 0]  # noqa: E731
        q0, q1 = gat(Qs, kc), gat(Qs, kc + 1); w = ((xx - q0) / (q1 - q0).clamp(min=1e-15)).clamp(0, 1)
        u = torch.where(k < 0, LV[0] * (xx / Qs[:, 0].clamp(min=1e-15)).clamp(0, 1), LV[kc] + w * (LV[kc + 1] - LV[kc]))
        p0 = (Qs <= 0).double().mul(LV[None, :, None]).amax(1); u = torch.where(z0, p0 * ra, u)
        j = torch.searchsorted(LV, u.T.contiguous()).T.clamp(1, L - 1); wl = ((u - LV[j - 1]) / (LV[j] - LV[j - 1])).clamp(0, 1)
        yy = gat(Qt, j - 1) * (1 - wl) + gat(Qt, j) * wl
        yy = torch.where(k >= L - 1, xx * (Qt[:, -1] / Qs[:, -1].clamp(min=1e-15)).clamp(0, 10), yy)
        yy = torch.where(u < LV[0], Qt[:, 0] * (u / LV[0]), yy)
        return yy.clamp(min=0)
    for QS_, QT_, wq_ in QSET:
        for gi in range(len(g_grid)):
            pr = torch.empty_like(x)
            for y in range(nyd):
                sl = sl_y[y]; m = mo_d[sl]; pr[sl] = kant(x[sl], QS_[y][m], QT_[gi][m], zero[sl], r_atom[sl])
            xs = {v: Xd[v] for v in ("tas", "tasmax", "tasmin")}; xs["pr"] = pr.to(Xd["pr"].dtype)
            out[gi] += wq_ * idx_fn(xs, yi_d, doy_d).mean(0)[_KP]; del pr, xs
    return out


class ShiftTarget:
    def __init__(self, Xd: dict, yi_d: torch.Tensor, mo_d: torch.Tensor, doy_d: torch.Tensor, g_d: torch.Tensor,
                 idx_fn, g_grid: torch.Tensor, scale: bool = True, pr_scale: bool = False, log: bool = False,
                 qdm_idx: set | None = None, qemu: dict | None = None, hd: float = 0.0, qfit: str = "lin", qh: float = 0.65,
                 qh_hi: float = 0.0, qh_g: tuple = (0.0, 1.0), qlev: int = 0, qmon: int = 0, pr_kant: bool = False, qtab_pr=None, qtab_pr_w: float = 0.5, qtab: dict | None = None, qtab_w: float = 0.5, qtab_idx: set | None = None, qh2: float = 0.0, qmix: torch.Tensor | None = None,
                 keep2: bool = False):
        """Xd : {var: (Td, C)} séries journalières des donneurs concaténées ; yi_d (Td,) indice d'année donneuse 0..nyd−1 ;
        g_d (nyd,) G de chaque année donneuse ; idx_fn(xs, years, doy) → (n_years, 15, C) ; g_grid (ngrid,).
        qdm_idx : noms d'indices dont la cible est calculée par déplacement PAR QUANTILES mensuels (17 niveaux, linéaires en G)
        plutôt que par décalage de moyenne (+échelle) : meilleur pour SU/TR/TXx/WSDI/GSL dans l'Arctique (v41q)."""
        # v220 : fenêtre LL adaptative en G pour les quantiles (T) et la pluie (Kantorovich) : qh sous qh_g[0], qh_hi au-dessus de qh_g[1], linéaire entre
        hq = qh if qh_hi <= 0 else (lambda gq, _a=float(qh), _b=float(qh_hi), _g0=float(qh_g[0]), _g1=float(qh_g[1]): _a + (_b - _a) * ((gq.to(torch.float64) - _g0) / (_g1 - _g0)).clamp(0.0, 1.0))
        if qh_hi > 0 and log: print(f"    cible décalée : fenêtre LL adaptative h = {qh} → {qh_hi} entre G = {qh_g[0]:.2f} et {qh_g[1]:.2f}", flush=True)
        nyd = int(yi_d.max().item()) + 1
        M = {v: GI.monthly_means(Xd[v], yi_d, mo_d, nyd) for v in GI.VARS}  # (nyd, 12, C)
        fitM, Mhat = {}, {}
        for v in GI.VARS:
            fitM[v], Mhat[v] = _fit_poly(g_d, torch.log(M[v].clamp(min=1e-9)) if v == "pr" else M[v], 1 if v == "pr" else 2)
        anom, fitS, Shat = {}, {}, {}
        for v in ("tas", "tasmax", "tasmin"):
            anom[v] = Xd[v] - GI.daily_base(Mhat[v], yi_d, mo_d, doy_d, interp=True)
            if scale:
                s2 = GI.monthly_means(anom[v] ** 2, yi_d, mo_d, nyd).clamp(min=1e-6)
                fitS[v], Shat[v] = _fit_poly(g_d, 0.5 * torch.log(s2), 1)
        C = Xd["tas"].shape[1]
        F = torch.zeros((len(g_grid), 15, C), device=Xd["tas"].device)
        z = torch.zeros_like(yi_d)
        for gi in range(len(g_grid)):
            gs_ = g_grid[gi].reshape(1)
            xs = {}
            for v in ("tas", "tasmax", "tasmin"):
                bstar = GI.daily_base(_eval_poly(fitM[v], gs_), z, mo_d, doy_d, interp=True)
                an = anom[v]
                if scale:
                    an = an * torch.exp(_eval_poly(fitS[v], gs_)[0][mo_d] - Shat[v][yi_d, mo_d])
                xs[v] = bstar + an
            if pr_scale:
                xs["pr"] = Xd["pr"] * torch.exp(_eval_poly(fitM["pr"], gs_)[0][mo_d] - Mhat["pr"][yi_d, mo_d])
            else:
                xs["pr"] = Xd["pr"]
            F[gi] = _wmean(idx_fn(xs, yi_d, doy_d), g_d, g_grid[gi], hd)
            del xs
        if qdm_idx:
            from climx_emulator import gpu_qdm as QD
            kq = [GI.INDEX_ORDER.index(n) for n in qdm_idx if n in GI.INDEX_ORDER]
            TV = ("tas", "tasmax", "tasmin")
            QA, QDON, QGRID = {}, {}, {}
            for v in TV:
                Qd = QD.monthly_quantiles(Xd[v], yi_d, mo_d, doy_d, nyd)  # (nyd, 12, L, C)
                if qfit == "lin":
                    QA[v] = QD.fit_linear_G(g_d, Qd)
                else:  # v142 (05/11) : quantiles lissés en G par LL (h = qh) ou quadratique, cummax en niveau (barycentre W2 local)
                    fq = (lambda gq: torch.einsum("qn,nmlc->qmlc", _llm(g_d, gq, hq).float(), Qd)) if qfit == "ll" else (lambda gq: _eval_poly(_fit_poly(g_d, Qd, 2)[0], gq))
                    qd_, qg_ = fq(g_d), fq(g_grid)
                    if qfit == "ll" and (qlev > 0 or qmon > 0):  # v247 (27/11) : mise en commun du CHANGEMENT de quantiles (écart à la moyenne des donneurs) entre niveaux (Legendre en Φ⁻¹(p), degré ≤ qlev) et/ou entre mois (qmon harmoniques) ; le niveau moyen reste brut
                        qb_ = qd_.mean(0, keepdim=True)
                        if qlev > 0:
                            z_ = torch.special.ndtri(QD.LEVELS.to(qd_.device).double()); z_ = z_ / z_.abs().max(); B_ = torch.stack([z_ ** k_ for k_ in range(qlev + 1)], 1); Pl_ = (B_ @ torch.linalg.pinv(B_)).float()
                            qd_ = qb_ + torch.einsum("kl,nmlc->nmkc", Pl_, qd_ - qb_); qg_ = qb_ + torch.einsum("kl,nmlc->nmkc", Pl_, qg_ - qb_)
                        if qmon > 0:
                            mo_ = torch.arange(12, device=qd_.device, dtype=torch.float64); Bm_ = torch.stack([torch.ones_like(mo_)] + [f_(2 * torch.pi * k_ * mo_ / 12) for k_ in range(1, qmon + 1) for f_ in (torch.cos, torch.sin)], 1); Pm_ = (Bm_ @ torch.linalg.pinv(Bm_)).float()
                            qd_ = qb_ + torch.einsum("jm,nmlc->njlc", Pm_, qd_ - qb_); qg_ = qb_ + torch.einsum("jm,nmlc->njlc", Pm_, qg_ - qb_)
                        del qb_
                    QDON[v] = torch.cummax(qd_, dim=2).values; QGRID[v] = torch.cummax(qg_, dim=2).values; del qd_, qg_
                del Qd
            sl_y = [(yi_d == y).nonzero(as_tuple=True)[0] for y in range(nyd)]

            def _Fq(QDONx, QGRIDx):
                Fq = torch.zeros_like(F)
                for gi in range(len(g_grid)):
                    gs_ = g_grid[gi].reshape(1)
                    Qt = {v: (QD.quantiles_at(QA[v][0], QA[v][1], gs_)[0] if qfit == "lin" else QGRIDx[v][gi]) for v in TV}  # (12, L, C)
                    xq = {v: Xd[v].clone() for v in TV}
                    for y in range(nyd):
                        sl = sl_y[y]; mo_y = mo_d[sl]
                        for v in TV:
                            Qs = (QD.quantiles_at(QA[v][0], QA[v][1], g_d[y:y + 1])[0] if qfit == "lin" else QDONx[v][y])[mo_y]  # (365, L, C) quantiles de l'année donneuse
                            xq[v][sl] = QD.map_sequence(Xd[v][sl], mo_y, None, Qs, Qt[v][mo_y], mult=False)
                    xq["pr"] = Xd["pr"] * torch.exp(_eval_poly(fitM["pr"], gs_)[0][mo_d] - Mhat["pr"][yi_d, mo_d]) if pr_scale else Xd["pr"]
                    Fq[gi] = _wmean(idx_fn(xq, yi_d, doy_d), g_d, g_grid[gi], hd)
                    del xq
                return Fq
            Fq = _Fq(QDON, QGRID); Fq2 = None
            if qh2 > 0 and qfit == "ll" and (keep2 or (qmix is not None and bool((qmix > 0).any()))):  # v168 (06/11) : cible décalée PAR RÉGIME — Fq ← Fq + w·(Fq(qh2) − Fq), w par case
                QD2 = {}; QG2 = {}
                for v in TV:
                    Qd = QD.monthly_quantiles(Xd[v], yi_d, mo_d, doy_d, nyd)
                    QD2[v] = torch.cummax(torch.einsum("qn,nmlc->qmlc", _llm(g_d, g_d, qh2).float(), Qd), dim=2).values; QG2[v] = torch.cummax(torch.einsum("qn,nmlc->qmlc", _llm(g_d, g_grid, qh2).float(), Qd), dim=2).values; del Qd
                if keep2:  # v172 (07/11) : seconde cible décalée GARDÉE à part (h = qh2), combinée indice par indice dans la chaîne (--shift_rule_file)
                    Fq2 = _Fq(QD2, QG2); del QD2, QG2
                    if log:
                        print(f"    cible décalée : seconde cible gardée à part, quantiles h = {qh2}", flush=True)
                else:
                    Fq = Fq + qmix.to(Fq.dtype)[None, None, :] * (_Fq(QD2, QG2) - Fq); del QD2, QG2
                    if log:
                        print(f"    cible décalée : mélange par régime avec quantiles h = {qh2} (poids moyen {float(qmix.mean()):.2f})", flush=True)
            if qtab is not None and qfit != "lin":  # v150 (06/11) : mélange avec le transport par quantiles TabICL fine-tuné (v144, ajustement croisé)
                QDt = {v: torch.where(torch.isnan(qtab[v][0]), QDON[v], torch.cummax(torch.nan_to_num(qtab[v][0]), dim=2).values) for v in TV}
                QGt = {v: torch.where(torch.isnan(qtab[v][1]), QGRID[v], torch.cummax(torch.nan_to_num(qtab[v][1]), dim=2).values) for v in TV}
                if qtab_idx:  # v179 (08/11) : mélange TabICL restreint à ces indices (les autres gardent le transport LL)
                    assert set(qtab_idx) <= set(GI.INDEX_ORDER), f"--shift_tab_idx inconnu : {set(qtab_idx) - set(GI.INDEX_ORDER)}"
                    wt = torch.tensor([qtab_w if n in qtab_idx else 0.0 for n in GI.INDEX_ORDER], device=Fq.device, dtype=Fq.dtype)[None, :, None]
                    Fq = (1 - wt) * Fq + wt * _Fq(QDt, QGt); del QDt, QGt
                else:
                    Fq = (1 - qtab_w) * Fq + qtab_w * _Fq(QDt, QGt); del QDt, QGt
                if log:
                    print(f"    cible décalée : mélange {1 - qtab_w:.2f} quantiles {qfit} + {qtab_w:.2f} quantiles TabICL" + (f" pour {sorted(qtab_idx)}" if qtab_idx else ""), flush=True)
            F[:, kq] = Fq[:, kq]
            if log:
                print(f"    cible décalée : quantiles ({qfit}) pour {sorted(qdm_idx)}", flush=True)
        if pr_kant:
            F[:, _KP] = _kant_pr_F(Xd, yi_d, mo_d, doy_d, g_d, g_grid, idx_fn, nyd, hq, qtab_pr=qtab_pr, qtab_pr_w=qtab_pr_w)
            if log and qtab_pr is not None:
                print(f"    cible décalée pluie : mélange {1 - qtab_pr_w:.2f} Kantorovich LL + {qtab_pr_w:.2f} Kantorovich TabICL (v183)", flush=True)
            if log:
                print("    cible décalée pluie : couplage de Kantorovich (quantiles LL, atome des zéros réparti)", flush=True)
        self.grid = g_grid.to(torch.float64); self.F = F; self.F2 = None
        if qdm_idx and keep2 and Fq2 is not None:
            self.F2 = F.clone(); self.F2[:, kq] = Fq2[:, kq]
        self.F_year = None; self.kq = []
        if qdm_idx and qemu is not None:
            # quantiles ÉMULÉS (U-Net spatial v51) : Q_src = émulation in-sample de l'année donneuse, Q_tgt = émulation de l'année cible
            # (avec ses aérosols) → une évaluation par année cible (86), pour les indices qdm_idx
            from climx_emulator import gpu_qdm as QD
            kq = [GI.INDEX_ORDER.index(n) for n in qdm_idx if n in GI.INDEX_ORDER]; self.kq = kq
            TV = ("tas", "tasmax", "tasmin"); nt = next(iter(qemu.values()))[1].shape[0]
            sl_y = [(yi_d == y).nonzero(as_tuple=True)[0] for y in range(nyd)]
            Fy = torch.zeros((nt, 15, C), device=F.device)
            for t in range(nt):
                xq = {v: Xd[v].clone() for v in TV}
                for y in range(nyd):
                    sl = sl_y[y]; mo_y = mo_d[sl]
                    for v in TV:
                        Qd_, Qt_ = qemu[v]  # (nyd, 12, L, C), (nt, 12, L, C) float16
                        Qs = torch.cummax(Qd_[y].float(), dim=1).values[mo_y]; Qt = torch.cummax(Qt_[t].float(), dim=1).values[mo_y]
                        xq[v][sl] = QD.map_sequence(Xd[v][sl], mo_y, None, Qs, Qt, mult=False)
                xq["pr"] = Xd["pr"]
                Fy[t] = idx_fn(xq, yi_d, doy_d).mean(0); del xq
            self.F_year = Fy
            if log:
                print(f"    cible décalée : quantiles ÉMULÉS pour {sorted(qdm_idx)} ({nt} années cibles)", flush=True)
        if log:
            print(f"    cible décalée : {nyd} donneurs, G* ∈ [{g_grid.min():.2f}, {g_grid.max():.2f}] ({len(g_grid)} points)", flush=True)

    def __call__(self, G_t: torch.Tensor, second: bool = False) -> torch.Tensor:
        """→ (len(G_t), 15, C) par interpolation linéaire en G (bornée aux extrémités de la grille) ; si des quantiles émulés
        existent et que G_t est l'axe des années cibles (même longueur), les indices qdm prennent la valeur par année."""
        g = G_t.to(torch.float64).clamp(self.grid[0], self.grid[-1])
        j = torch.searchsorted(self.grid, g, right=True).clamp(1, len(self.grid) - 1)
        g0, g1 = self.grid[j - 1], self.grid[j]
        w = ((g - g0) / (g1 - g0).clamp(min=1e-9)).to(torch.float32)[:, None, None]
        F_ = self.F2 if second else self.F
        assert F_ is not None, "seconde cible décalée absente (keep2 / qh2)"
        out = (1 - w) * F_[j - 1] + w * F_[j]
        if self.F_year is not None and len(G_t) == self.F_year.shape[0]:
            out = out.clone(); out[:, self.kq] = self.F_year[:, self.kq]
        return out
