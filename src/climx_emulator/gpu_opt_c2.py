"""Optimisation des séries journalières de pluie pour viser l'ESPÉRANCE de chaque indice (torch, GPU).

Idée : la métrique récompense E[indice | forçages] ; un gabarit réel porte un biais de niveau (~1 σ / indice).
On part de la série reconstruite (gabarit) et on la déforme le moins possible pour que les 6 indices de pluie,
calculés par des substituts dérivables (seuils adoucis, run-length par récurrence, soft-max), atteignent les cibles
T_k(t) = ajustement quadratique en G des indices d'entraînement. Les indices exacts sont recalculés ensuite.

API : optimise_pr(pr (T, C) kg m-2 s-1, year_idx (T,), doy (T,), thr95 (365, C) mm/j, targets (ny, 6, C), sigma (6, C))
      → pr' (T, C). Ordre des cibles : Rx5day, CDD, CWD, R95p, SDII, R10mm.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

MM_DAY = 86400.0
WET = 1.0
PR_ORDER = ["Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]


def _soft_longest_run(ind: torch.Tensor, tau: float) -> torch.Tensor:
    """ind (ny, 365, C) ∈ [0,1] → longueur de la plus longue série (soft-max de la récurrence r_t = (r_{t-1}+1)·ind_t)."""
    ny, T, C = ind.shape
    r = torch.zeros((ny, C), device=ind.device, dtype=ind.dtype)
    m = torch.full((ny, C), -1e9, device=ind.device, dtype=ind.dtype)
    for t in range(T):
        r = (r + 1.0) * ind[:, t]
        m = tau * torch.logaddexp(m / tau, r / tau)  # soft-max cumulatif
    return m


def soft_indices(pr_mm: torch.Tensor, thr: torch.Tensor, tau_w: float, tau_run: float, tau_max: float) -> torch.Tensor:
    """pr_mm (ny, 365, C) ; thr (ny, 365, C) seuil R95p ; → (ny, 6, C) substituts dérivables."""
    wet = torch.sigmoid((pr_mm - WET) / tau_w)
    dry = 1.0 - wet
    cdd = _soft_longest_run(dry, tau_run)
    cwd = _soft_longest_run(wet, tau_run)
    r10 = torch.sigmoid((pr_mm - 10.0) / tau_w).sum(1)
    sdii = (pr_mm * wet).sum(1) / (wet.sum(1) + 1e-3)
    r95 = (pr_mm * torch.sigmoid((pr_mm - thr) / tau_w)).sum(1)
    s5 = F.avg_pool1d(pr_mm.permute(0, 2, 1), kernel_size=5, stride=1) * 5.0  # (ny, C, 361)
    rx5 = tau_max * torch.logsumexp(s5 / tau_max, dim=2)
    return torch.stack([rx5, cdd, cwd, r95, sdii, r10], 1)


def _run_lengths(mask: torch.Tensor) -> torch.Tensor:
    """mask (ny, T, C) → longueur courante de la série de True se terminant à chaque jour (axe 1)."""
    cs = torch.cumsum(mask.to(torch.int32), 1)
    reset = torch.cummax(torch.where(mask, torch.zeros_like(cs), cs), 1).values
    return cs - reset


def _set_longest_run(P: torch.Tensor, tgt: torch.Tensor, kind: str, wet_fill: torch.Tensor) -> torch.Tensor:
    """Construit, par cellule-année, une série de `kind` (dry : pr<1 ; wet : pr≥1) de longueur EXACTE tgt à partir de
    la plus longue série existante (prolongée ou tronquée en place), puis casse toute autre série plus longue que tgt."""
    ny, T, C = P.shape
    dev = P.device
    fill_in = torch.zeros((ny, C), device=dev, dtype=P.dtype) if kind == "dry" else wet_fill  # valeur qui crée `kind`
    fill_out = wet_fill if kind == "dry" else torch.zeros((ny, C), device=dev, dtype=P.dtype)  # valeur qui casse `kind`
    mask = (P < WET) if kind == "dry" else (P >= WET)
    r = _run_lengths(mask)
    L = r.max(1).values; end = r.argmax(1); start = (end - L + 1).clamp(min=0)
    tgt = tgt.round().clamp(0, T).to(torch.long)
    # la série cible occupe [s, s+tgt) ; s = start si ça tient dans l'année, sinon recule
    s = torch.minimum(start, (T - tgt).clamp(min=0))
    days = torch.arange(T, device=dev)[None, :, None]  # (1, T, 1)
    inside = (days >= s[:, None, :]) & (days < (s + tgt)[:, None, :])  # (ny, T, C)
    P = torch.where(inside & ~mask, fill_in[:, None, :].expand(ny, T, C), P)
    # bornes : jour juste avant et juste après doivent casser la série (si dans l'année)
    before = days == (s - 1)[:, None, :]
    after = days == (s + tgt)[:, None, :]
    mask2 = (P < WET) if kind == "dry" else (P >= WET)
    P = torch.where((before | after) & mask2 & (tgt[:, None, :] > 0), fill_out[:, None, :].expand(ny, T, C), P)
    # casser les autres séries > tgt : le (tgt+1)-ième jour de toute série devient de l'autre nature (2 passes)
    for _ in range(2):
        mask3 = (P < WET) if kind == "dry" else (P >= WET)
        r3 = _run_lengths(mask3)
        brk = (r3 == (tgt + 1)[:, None, :]) & (tgt[:, None, :] < T)
        P = torch.where(brk, fill_out[:, None, :].expand(ny, T, C), P)
    return P


def repair_runs(P: torch.Tensor, target_cdd: torch.Tensor, target_cwd: torch.Tensor, max_iter: int = 3) -> torch.Tensor:
    """Réparation DISCRÈTE et EXACTE : la plus longue série sèche et la plus longue série humide de chaque cellule-année
    prennent la longueur cible (construction directe, pas d'itération jour par jour). Les deux constructions pouvant
    se gêner, on alterne max_iter fois. P (ny, 365, C) mm/j ; cibles (ny, C)."""
    P = P.clone()
    ny, T, C = P.shape
    wet_fill = torch.where((P >= WET).sum(1) > 0, (P * (P >= WET)).sum(1) / (P >= WET).sum(1).clamp(min=1),
                           torch.full((ny, C), 2.0, device=P.device, dtype=P.dtype)).clamp(min=1.5)  # mm/j
    for _ in range(max_iter):
        P = _set_longest_run(P, target_cdd, "dry", wet_fill)
        P = _set_longest_run(P, target_cwd, "wet", wet_fill)
    return P


T_ORDER = ["FD", "SU", "ID", "TR", "TXx", "TNn", "WSDI", "CSDI"]  # GSL exclu (laissé au gabarit)


def _soft_windowed_run_count(ind: torch.Tensor, w: int = 6) -> torch.Tensor:
    """ind (ny, T, C) ∈ (0,1) → substitut dérivable du nombre de jours appartenant à une série ≥ w jours :
    f_d = Π_{j<w} ind_{d+j} (fenêtre pleine), appartenance_d = 1 − Π_k (1 − f_{d−k}), somme sur d."""
    ny, T, C = ind.shape
    lg = torch.log(ind.clamp(min=1e-6))
    L = torch.cat([torch.zeros((ny, 1, C), device=ind.device, dtype=ind.dtype), torch.cumsum(lg, 1)], 1)
    logf = L[:, w:] - L[:, :-w]  # (ny, T-w+1, C) : fenêtres commençant en d = 0..T-w
    log1mf = torch.log((1 - torch.exp(logf)).clamp(min=1e-6))
    M = torch.cat([torch.zeros((ny, 1, C), device=ind.device, dtype=ind.dtype), torch.cumsum(log1mf, 1)], 1)
    nf = logf.shape[1]
    d = torch.arange(T, device=ind.device)
    lo = (d - w + 1).clamp(min=0); hi = torch.minimum(d, torch.tensor(nf - 1, device=ind.device)) + 1
    lo = torch.minimum(lo, hi)
    belong = 1 - torch.exp(M[:, hi] - M[:, lo])  # (ny, T, C)
    return belong.sum(1)


def soft_t_indices(TX, TN, thr_tx, thr_tn, tau: float, tau_m: float) -> torch.Tensor:
    """TX, TN (ny, 365, C) K ; seuils (ny, 365, C) ; → (ny, 8, C) dans T_ORDER."""
    fd = torch.sigmoid((273.15 - TN) / tau).sum(1)
    su = torch.sigmoid((TX - 298.15) / tau).sum(1)
    idd = torch.sigmoid((273.15 - TX) / tau).sum(1)
    tr = torch.sigmoid((TN - 293.15) / tau).sum(1)
    txx = tau_m * torch.logsumexp(TX / tau_m, dim=1)
    tnn = -tau_m * torch.logsumexp(-TN / tau_m, dim=1)
    wsdi = _soft_windowed_run_count(torch.sigmoid((TX - thr_tx) / tau))
    csdi = _soft_windowed_run_count(torch.sigmoid((thr_tn - TN) / tau))
    return torch.stack([fd, su, idd, tr, txx, tnn, wsdi, csdi], 1)


def optimise_temp(tas, tasmax, tasmin, year_idx, doy, tx90, tn10, targets, sigma, steps: int = 150, lr: float = 0.05,
                  lam: float = 0.3, log: bool = False, clamp: bool = True, trust: torch.Tensor | None = None):
    """Déforme additivement tasmax/tasmin (T, C) pour que 8 indices température visent targets (ny, 8, C) ;
    tas suit la déformation moyenne. Renvoie (tas', tasmax', tasmin')."""
    ny = int(year_idx.max().item()) + 1
    C = tas.shape[1]
    TX0 = to_years(tasmax, year_idx, doy, ny, float("nan")); TN0 = to_years(tasmin, year_idx, doy, ny, float("nan"))
    miss = torch.isnan(TX0)
    TX0 = torch.where(miss, torch.nan_to_num(TX0, nan=0.0) + 273.15 * miss, TX0); TN0 = torch.where(miss, 273.15 * torch.ones_like(TN0), TN0)
    thx = tx90[None].expand(ny, -1, -1); thn = tn10[None].expand(ny, -1, -1)
    dx = torch.zeros_like(TX0, requires_grad=True); dn = torch.zeros_like(TN0, requires_grad=True)
    opt = torch.optim.Adam([dx, dn], lr=lr)
    # planchers de σ (comptages ≥ 1 j, extrêmes ≥ 0,25 K, durées ≥ 2 j) et exclusion des indices quasi dégénérés
    # (cible moyenne < 1 j) : sinon 1/σ explose et l'optimiseur sacrifie TXx/TNn pour créer des fractions de jour de gel
    floor = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 2.0, 2.0], device=sigma.device)[:, None]
    sig = torch.maximum(sigma, floor)
    targets = targets.clone()
    counts = [0, 1, 2, 3, 6, 7]
    targets[:, counts] = targets[:, counts].clamp(min=0.0)
    degenerate = torch.zeros((8, C), dtype=torch.bool, device=sigma.device)
    degenerate[counts] = targets[:, counts].mean(0) < 1.0
    w = torch.where(degenerate, torch.zeros_like(sig), 1.0 / sig)[None]  # (1, 8, C)
    if trust is not None:
        w = w * trust[None]  # (1, 8, C) : 0 là où la cible ne bat pas le gabarit
    sched = [(0.6, 0.6), (0.4, 0.4), (0.25, 0.25), (0.15, 0.15)]
    for i in range(steps):
        tau, tau_m = sched[min(i * len(sched) // steps, len(sched) - 1)]
        est = soft_t_indices(TX0 + dx, TN0 + dn, thx, thn, tau, tau_m)
        fit = (((est - targets) * w) ** 2).mean()
        reg = (dx**2 + dn**2).mean()
        loss = fit + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
        if log and (i % 50 == 0 or i == steps - 1):
            print(f"    T it {i:3d} fit {fit.item():.4f} reg {reg.item():.4f}", flush=True)
    with torch.no_grad():
        TX = (TX0 + dx)[year_idx, doy]; TN = (TN0 + dn)[year_idx, doy]
        TA = tas + ((dx + dn) / 2)[year_idx, doy]
        if clamp:
            TX = torch.maximum(TX, TN); TA = torch.minimum(torch.maximum(TA, TN), TX)
        # acceptation par cellule sur les indices EXACTS : on ne garde la déformation que si l'écart pondéré aux cibles
        # diminue (garde-fou contre les substituts qui trompent sur les comptages à seuil)
        from climx_emulator import gpu_idx as GI
        ks = [GI.INDEX_ORDER.index(n) for n in T_ORDER]
        years = year_idx + 2000
        dummy = torch.zeros_like(tas); big = torch.full_like(tx90, 1e9)
        e0 = GI.compute_indices(tas, tasmax, tasmin, dummy, years, doy, tx90, tn10, big)[:, ks]
        e1 = GI.compute_indices(TA, TX, TN, dummy, years, doy, tx90, tn10, big)[:, ks]
        l0 = (((e0 - targets) * w) ** 2).mean((0, 1)); l1 = (((e1 - targets) * w) ** 2).mean((0, 1))  # (C,)
        keep = (l1 < l0)[None, :]
        if log:
            print(f"    T acceptation : {keep.float().mean().item():.0%} des cellules gardent la déformation", flush=True)
        TA = torch.where(keep, TA, tas); TX = torch.where(keep, TX, tasmax); TN = torch.where(keep, TN, tasmin)
    return TA.detach(), TX.detach(), TN.detach()


def refine_intensities(P: torch.Tensor, thr: torch.Tensor, targets: torch.Tensor, sigma: torch.Tensor, steps: int = 80,
                       lr: float = 0.03, lam: float = 0.3) -> torch.Tensor:
    """Après la réparation des séries : ajuste multiplicativement les intensités des jours HUMIDES (≥ 1 mm, plancher 1 mm,
    jours secs figés → CDD/CWD intacts) pour viser Rx5day, R95p, SDII, R10mm avec des substituts à seuils fins.
    P (ny, 365, C) mm/j ; thr (ny, 365, C) ; targets (ny, 6, C) ordre PR_ORDER ; sigma (6, C)."""
    wet = P >= WET
    u = torch.zeros_like(P, requires_grad=True)
    opt = torch.optim.Adam([u], lr=lr)
    w = (1.0 / sigma.clamp(min=1e-3))[None].clone()
    w[:, 1] = 0.0; w[:, 2] = 0.0  # CDD/CWD exclus : la structure sec/humide ne bouge pas
    for i in range(steps):
        tau_w, tau_max = (0.1, 1.0) if i < steps // 2 else (0.05, 0.5)
        Pw = torch.where(wet, (WET + (P - WET) * torch.exp(u)).clamp(min=WET), P)
        est = soft_indices(Pw, thr, tau_w, 1.0, tau_max)
        fit = (((est - targets) * w) ** 2).mean()
        loss = fit + lam * (u**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return torch.where(wet, (WET + (P - WET) * torch.exp(u)).clamp(min=WET), P)


def to_years(x: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor, ny: int, fill: float) -> torch.Tensor:
    out = torch.full((ny, 365, x.shape[1]), fill, device=x.device, dtype=x.dtype)
    out[year_idx, doy] = x
    return out


def optimise_pr(pr: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor, thr95: torch.Tensor, targets: torch.Tensor,
                sigma: torch.Tensor, steps: int = 200, lr: float = 0.05, lam: float = 0.3, log: bool = False,
                repair: bool = False, refine: int = 0) -> torch.Tensor:
    """Déforme pr (T, C) pour que les indices de pluie visent targets (ny, 6, C) ; sigma (6, C) pondère la perte.
    steps=0 → pas d'optimisation continue ; repair → réparation discrète CDD/CWD après coup ;
    refine>0 → passe finale d'intensités des jours humides (refine_intensities, `refine` pas) après la réparation."""
    ny = int(year_idx.max().item()) + 1
    C = pr.shape[1]
    pr_mm = (pr * MM_DAY).clamp(min=0)
    P0 = to_years(pr_mm, year_idx, doy, ny, 0.0)  # (ny, 365, C) ; jour manquant → sec
    thr = thr95[None].expand(ny, -1, -1)
    scale = (P0.sum(1) / 365.0).clamp(min=0.05)[:, None, :]  # mm/j moyen par cellule-année
    z0 = torch.log(torch.expm1(P0 / scale).clamp(min=1e-6))  # softplus⁻¹(P0/scale)
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    w = 1.0 / sigma.clamp(min=1e-3)[None]  # (1, 6, C)
    sched = [(0.5, 3.0, 20.0), (0.3, 2.0, 10.0), (0.15, 1.0, 5.0), (0.1, 0.7, 3.0)]
    for i in range(steps):
        tau_w, tau_run, tau_max = sched[min(i * len(sched) // steps, len(sched) - 1)]
        P = F.softplus(z) * scale
        est = soft_indices(P, thr, tau_w, tau_run, tau_max)
        fit = (((est - targets) * w) ** 2).mean()
        reg = ((P - P0) ** 2 / scale**2).mean()
        loss = fit + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
        if log and (i % 50 == 0 or i == steps - 1):
            print(f"    it {i:3d} fit {fit.item():.4f} reg {reg.item():.4f}", flush=True)
    with torch.no_grad():
        P = F.softplus(z) * scale if steps > 0 else P0
        # garde-fou : cellules où la passe continue a divergé (NaN/inf, pluie quasi nulle) → série d'origine
        bad = ~torch.isfinite(P).all(1).all(0)  # (C,)
        if bool(bad.any()):
            if log:
                print(f"    pluie : {int(bad.sum())} cellules non finies → repli sur la série d'origine", flush=True)
            P = torch.where(bad[None, None, :], P0, torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0))
        if repair:
            P = repair_runs(P, targets[:, 1], targets[:, 2])
    if refine > 0:
        P = refine_intensities(P.detach(), thr, targets, sigma, steps=refine, lam=lam)
    with torch.no_grad():
        out = P[year_idx, doy] / MM_DAY
    return out.detach()


def repair_r10(P: torch.Tensor, target: torch.Tensor, u: float | None = None, delta: float = 0.05) -> torch.Tensor:
    """R10mm EXACT par (année, cellule) : N = round(cible) (ou ⌊cible+u⌋ : tramage) jours ≥ 10 mm, en basculant les jours
    humides (≥ 1 mm) les plus proches de 10 mm (par en dessous → 10+δ ; par au-dessus → 10−δ). Jours secs figés (CDD/CWD
    intacts) ; Rx5day/R95p/SDII bougent de quelques dixièmes de mm. P (ny, 365, C) mm/j ; target (ny, C)."""
    ny, T, C = P.shape
    wet = P >= WET
    t = target.clamp(min=0)
    N = torch.minimum(torch.round(t) if u is None else torch.floor(t + u), wet.sum(1).to(t.dtype))
    sat = (P >= 10.0) & wet
    k = (N - sat.sum(1).to(N.dtype)).to(torch.int64)  # (ny, C)
    dist = (P - 10.0).abs()
    inf = torch.tensor(float("inf"), device=P.device, dtype=P.dtype)
    key_add = torch.where(wet & ~sat, dist, inf); key_rem = torch.where(sat, dist, inf)
    ar = torch.arange(T, device=P.device)[None, :, None].expand(ny, T, C).contiguous()
    r_add = torch.empty_like(ar); r_add.scatter_(1, key_add.argsort(1), ar)
    r_rem = torch.empty_like(ar); r_rem.scatter_(1, key_rem.argsort(1), ar)
    add = (r_add < k.clamp(min=0)[:, None, :]) & torch.isfinite(key_add)
    rem = (r_rem < (-k).clamp(min=0)[:, None, :]) & torch.isfinite(key_rem)
    return torch.where(add, torch.full_like(P, 10.0 + delta), torch.where(rem, torch.full_like(P, 10.0 - delta), P))


def repair_pr_disc(pr: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor, targets: torch.Tensor, u: float,
                   r10: bool = True) -> torch.Tensor:
    """Passe discrète TRAMÉE par membre, après la série de pluie commune (réparation + intensités) : CDD/CWD (repair_runs) puis
    R10mm (repair_r10) vers ⌊cible+u⌋ → la moyenne des membres vaut la cible. pr (T, C) kg m-2 s-1 ; targets (ny, 6, C) PR_ORDER."""
    ny = int(year_idx.max().item()) + 1
    P = to_years((pr * MM_DAY).clamp(min=0), year_idx, doy, ny, 0.0)
    t = targets.clamp(min=0)
    P = repair_runs(P, torch.floor(t[:, 1] + u), torch.floor(t[:, 2] + u))
    if r10:
        P = repair_r10(P, t[:, 5], u=u)
    return P[year_idx, doy] / MM_DAY


def repair_t_counts(tasmax: torch.Tensor, tasmin: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor,
                    targets: torch.Tensor, trust: torch.Tensor | None = None, delta: float = 0.05,
                    extremes: bool = False, log: bool = False, sat_freq: torch.Tensor | None = None, p_sat: float = 0.9,
                    u: float | None = None, coh: torch.Tensor | None = None, K: int | None = None, coh_dmax: float = 3.0, coh2: bool = False):
    """Réparation discrète EXACTE (après optimise_temp) : FD (tasmin<0 °C), SU (tasmax>25 °C), ID (tasmax<0 °C),
    TR (tasmin>20 °C) atteignent round(cible) jours par (année, cellule) en basculant de ±delta K les jours les plus
    proches du seuil ; en option TXx/TNn exacts (écrêtage puis pose de l'extrême). targets (ny, 8, C) dans T_ORDER ;
    trust (8, C) : 0 = indice non réparé dans la cellule. Cibles saturées → tous les jours (365, ou 364 en 2100)."""
    ny = int(year_idx.max().item()) + 1
    TX = to_years(tasmax, year_idx, doy, ny, float("nan")); TN = to_years(tasmin, year_idx, doy, ny, float("nan"))
    valid = ~torch.isnan(TX)
    ndays = valid.sum(1).to(targets.dtype)  # (ny, C)
    C = TX.shape[2]
    on = (lambda j: torch.ones(C, dtype=torch.bool, device=TX.device)) if trust is None else (lambda j: trust[j] > 0)
    ar = torch.arange(365, device=TX.device)[None, :, None].expand(ny, 365, C).contiguous()

    def counts():
        return torch.stack([((TN < 273.15) & valid).sum(1), ((TX > 298.15) & valid).sum(1),
                            ((TX < 273.15) & valid).sum(1), ((TN > 293.15) & valid).sum(1)], 1).to(targets.dtype)
    if log:
        c0 = counts(); tgt0 = torch.minimum(torch.round(targets[:, :4].clamp(min=0)), ndays[:, None])
    # v312 (12/12) TRAMAGE COHÉRENT (coh (2, C) = moyenne des comptages positifs FD, SU chez les donneurs ; K membres ; u = (m + ½)/K) :
    #  (a) petits comptages FD et SU portés par une fraction φ = cible / coh des membres (les autres à 0) ; la moyenne d'ensemble reste round(K·cible)/K ;
    #  (b) cible d'extrême PAR MEMBRE cohérente avec son comptage (membre avec ≥ 1 jour : extrême du bon côté du seuil) et de moyenne d'ensemble = cible.
    NCOH, TEXT = {}, {}
    if coh is not None and u is not None and K and extremes:
        mm = torch.arange(K, device=TX.device, dtype=targets.dtype); m_cur = int(round(u * K - 0.5)); assert 0 <= m_cur < K
        for j, jx, thr_ in ((0, 5, 273.15), (1, 4, 298.15)):
            c = torch.nan_to_num(targets[:, j]).clamp(min=0); c1 = coh[j].clamp(min=1.0)[None, :]
            nact = torch.floor(K * (c / c1).clamp(max=1.0) + 0.5).clamp(max=K)
            nact = torch.where((c * K >= 0.5) & (nact < 1), torch.ones_like(nact), nact)
            r = mm[:, None, None] - (K - nact)[None]
            Nall = torch.where(r >= 0, torch.floor(c[None] * K / nact.clamp(min=1)[None] + (r + 0.5) / nact.clamp(min=1)[None]), torch.zeros_like(r))
            Nall = torch.minimum(Nall, ndays[None])
            satm = targets[:, j] >= 364.5
            if sat_freq is not None: satm = satm | (sat_freq[j][None, :] >= p_sat)
            Nall = torch.where(satm[None], ndays[None].expand_as(Nall), Nall)
            f = (Nall >= 1).to(targets.dtype).mean(0); N_ = Nall[m_cur]
            t_ = targets[:, jx]; act = N_ >= 1; hi_, lo_ = thr_ + delta, thr_ - delta
            if j == 1:   # SU ↔ TXx : membre actif → TXx au-dessus de 25 °C
                Ta = torch.where(t_ < thr_, torch.full_like(t_, hi_), (t_ - (1 - f) * lo_) / f.clamp(min=1e-6)); Ti = torch.where(t_ < thr_, (t_ - f * hi_) / (1 - f).clamp(min=1e-6), torch.full_like(t_, lo_))
            else:        # FD ↔ TNn : membre actif → TNn sous 0 °C
                Ta = torch.where(t_ > thr_, torch.full_like(t_, lo_), (t_ - (1 - f) * hi_) / f.clamp(min=1e-6)); Ti = torch.where(t_ > thr_, (t_ - f * lo_) / (1 - f).clamp(min=1e-6), torch.full_like(t_, hi_))
            Tm = torch.where(act, Ta, Ti); Tm = torch.minimum(torch.maximum(Tm, t_ - coh_dmax), t_ + coh_dmax)
            ok = (on(j) & on(jx))[None, :] & torch.isfinite(t_)
            ok = ok & (c > 0) & ((t_ < thr_) if j == 1 else (t_ > thr_)) & ~satm  # v312b (13/12) : SEULEMENT en conflit strict (cible d'extrême du mauvais côté du seuil alors que le comptage cible est > 0) ; partout ailleurs, code d'origine (v314 : la 1re version dispersait aussi les GRANDS comptages → membres à 0 jour de gel pour une cible de 150)
            TEXT[jx] = torch.where(ok & (f > 0) & (f < 1), Tm, t_)
            N0 = torch.minimum(torch.floor(c + u), ndays)
            if sat_freq is not None: N0 = torch.where(satm, ndays, N0)
            NCOH[j] = torch.where(ok, N_, N0)
    # v329 (14/12) CONFLIT TR ↔ TNn : cible TNn > 20 °C alors que le tramage d'origine garde une nuit à ≤ 20 °C chez une fraction f des membres (N_TR < ndays, soit
    # une cible TR entre 364 et 364,5 hors saturation) → ces membres ont TNn = 20 °C − δ et la moyenne d'ensemble tombe à t − f·(t − 20 + δ) (v327/v328 : tout l'écart
    # TNn restant de J14). Comptages INCHANGÉS, membres avec nuit fraîche INCHANGÉS ; seuls les membres sans nuit fraîche reçoivent la cible (t − f·lo)/(1 − f), bornée
    # à t ± coh_dmax, pour que la moyenne d'ensemble vaille t. Rien n'est fait là où le conflit FD ↔ TNn a déjà fixé une cible par membre.
    if coh2 and u is not None and K and extremes:
        mm2 = torch.arange(K, device=TX.device, dtype=targets.dtype); m2 = int(round(u * K - 0.5)); assert 0 <= m2 < K
        j, jx, thr_ = 3, 5, 293.15
        Nall = torch.minimum(torch.floor(targets[:, j].clamp(min=0)[None] + (mm2[:, None, None] + 0.5) / K), ndays[None])
        satm = targets[:, j] >= 364.5
        if sat_freq is not None: satm = satm | (sat_freq[j][None, :] >= p_sat)
        Nall = torch.where(satm[None], ndays[None].expand_as(Nall), Nall)
        frais = Nall < ndays[None]; f = frais.to(targets.dtype).mean(0); t_ = targets[:, jx]; lo_ = thr_ - delta
        Ti = (t_ - f * lo_) / (1 - f).clamp(min=1e-6); Ti = torch.minimum(torch.maximum(Ti, t_ - coh_dmax), t_ + coh_dmax)
        ok = (on(j) & on(jx))[None, :] & torch.isfinite(t_) & (t_ > thr_) & (f > 0) & (f < 1) & ~frais[m2]
        if jx in TEXT: ok = ok & (TEXT[jx] == t_)
        TEXT[jx] = torch.where(ok, Ti, TEXT.get(jx, t_))
    if extremes:
        for X, j, kind in ((TX, 4, "max"), (TN, 5, "min")):
            t = TEXT.get(j, targets[:, j])[:, None, :].to(X.dtype); m = on(j)[None, None, :]
            if kind == "max":
                Y = torch.where(valid, torch.minimum(X, t), X); arg = torch.nan_to_num(Y, nan=-1e9).argmax(1, keepdim=True)
            else:
                Y = torch.where(valid, torch.maximum(X, t), X); arg = torch.nan_to_num(Y, nan=1e9).argmin(1, keepdim=True)
            Y = Y.scatter(1, arg, t)
            X.copy_(torch.where(m, Y, X))
    # jours extrêmes protégés pendant les comptages (TXx/TNn restent exacts)
    pTX = torch.zeros_like(valid).scatter(1, torch.nan_to_num(TX, nan=-1e9).argmax(1, keepdim=True), True) if extremes else torch.zeros_like(valid)
    pTN = torch.zeros_like(valid).scatter(1, torch.nan_to_num(TN, nan=1e9).argmin(1, keepdim=True), True) if extremes else torch.zeros_like(valid)
    inf = torch.tensor(float("inf"), device=TX.device, dtype=TX.dtype)
    for X, j, thr, below in ((TN, 0, 273.15, True), (TX, 1, 298.15, False), (TX, 2, 273.15, True), (TN, 3, 293.15, False)):
        tj = targets[:, j].clamp(min=0)
        N = torch.minimum(torch.round(tj) if u is None else torch.floor(tj + u), ndays)  # (ny, C) ; u : tramage d'ensemble
        if sat_freq is not None:  # saturation décidée aussi par la fréquence observée à l'entraînement
            N = torch.where((sat_freq[j][None, :] >= p_sat) | (targets[:, j] >= 364.5), ndays, N)
        if j in NCOH: N = NCOH[j]  # v312 : comptage du membre selon le tramage cohérent (saturation déjà traitée)
        sat = ((X < thr) if below else (X > thr)) & valid
        k = (N - sat.sum(1).to(N.dtype)).to(torch.int64)
        dist = (X - thr).abs()
        P_ = pTN if X is TN else pTX
        key_add = torch.where(valid & ~sat & ~P_, dist, inf); key_rem = torch.where(sat & ~P_, dist, inf)
        r_add = torch.empty_like(ar); r_add.scatter_(1, key_add.argsort(1), ar)
        r_rem = torch.empty_like(ar); r_rem.scatter_(1, key_rem.argsort(1), ar)
        m = on(j)[None, None, :]
        add = (r_add < k.clamp(min=0)[:, None, :]) & torch.isfinite(key_add) & m
        rem = (r_rem < (-k).clamp(min=0)[:, None, :]) & torch.isfinite(key_rem) & m
        v_in, v_out = (thr - delta, thr + delta) if below else (thr + delta, thr - delta)
        X.copy_(torch.where(add, torch.full_like(X, v_in), torch.where(rem, torch.full_like(X, v_out), X)))
    if log:
        c1 = counts()
        print("    réparation T : " + "  ".join(f"{n} |écart| {((c0[:, i] - tgt0[:, i]).abs()).mean().item():.2f}→{((c1[:, i] - tgt0[:, i]).abs()).mean().item():.2f}"
                                          for i, n in enumerate(["FD", "SU", "ID", "TR"])), flush=True)
    return TX[year_idx, doy], TN[year_idx, doy]


def exact_extremes(tasmax: torch.Tensor, tasmin: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor,
                   targets: torch.Tensor, trust: torch.Tensor | None = None):
    """v181 (09/11) : TXx/TNn EXACTS en fin de membre (écrêtage puis pose de l'extrême, comme l'option extremes de repair_t_counts) ;
    repair_spells, appelé après repair_t_counts, déplace les extrêmes (v178d : perte −24/−12 TXx, −19/−12 TNn, 3 % des (année, case)).
    targets (ny, 8, C) dans T_ORDER ; trust (8, C) : 0 = indice non réparé dans la cellule."""
    ny = int(year_idx.max().item()) + 1
    TX = to_years(tasmax, year_idx, doy, ny, float("nan")); TN = to_years(tasmin, year_idx, doy, ny, float("nan"))
    valid = ~torch.isnan(TX); C = TX.shape[2]
    on = (lambda j: torch.ones(C, dtype=torch.bool, device=TX.device)) if trust is None else (lambda j: trust[j] > 0)
    for X, j, kind in ((TX, 4, "max"), (TN, 5, "min")):
        t = targets[:, j][:, None, :].to(X.dtype); m = on(j)[None, None, :]
        if kind == "max":
            Y = torch.where(valid, torch.minimum(X, t), X); arg = torch.nan_to_num(Y, nan=-1e9).argmax(1, keepdim=True)
        else:
            Y = torch.where(valid, torch.maximum(X, t), X); arg = torch.nan_to_num(Y, nan=1e9).argmin(1, keepdim=True)
        Y = Y.scatter(1, arg, t)
        X.copy_(torch.where(m, Y, X))
    return TX[year_idx, doy], TN[year_idx, doy]


def repair_gsl(tas: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor, target: torch.Tensor,
               dmax: float = 5.0, delta: float = 0.05, mid: int = 181, thr: float = 278.15, w: int = 6, log: bool = False,
               snap: float = 5.0, sat_freq: torch.Tensor | None = None, p_sat: float = 0.9, u: float | None = None):
    """Réparation discrète EXACTE de GSL (tas n'entre dans aucun autre indice) : par (année, cellule), 4 options —
    retarder/avancer la fin (1re vague froide ≥ w j après mid), avancer/retarder le début (1re vague chaude ≥ w j
    finissant avant mid + w − 1) ; on prend l'option réalisable de moindre coût Σ|Δtas|, si max|Δtas| ≤ dmax, puis
    acceptation sur le GSL exact. target (ny, C) ; renvoie tas modifiée (T, C)."""
    from climx_emulator import gpu_idx as GI
    out = tas.clone()
    ny = int(year_idx.max().item()) + 1
    up, dn = thr + delta, thr - delta
    nbefore = nafter = 0.0; n_ok = 0; n_tot = 0
    for y in range(ny):
        m = year_idx == y
        X = out[m]; dy = doy[m]; n, C = X.shape
        g0 = GI.gsl(X, dy, mid, thr, w)
        satL = (target[y] >= 365.0 - snap) if sat_freq is None else ((sat_freq >= p_sat) | (target[y] >= 364.5))
        tr_ = torch.round(target[y].clamp(min=0)) if u is None else torch.floor(target[y].clamp(min=0) + u)
        L = torch.where(satL, torch.full_like(target[y], float(n)), tr_.clamp(max=n)).to(torch.long)  # saturées : 365 (364 en 2100)
        k = L - g0.to(torch.long)
        warm = X > thr
        s = GI.first_run_start(warm & (dy <= mid + w - 2)[:, None], w)
        e = GI.first_run_start(~warm & (dy >= mid)[:, None], w); e = torch.where(e < 0, torch.full_like(e, n), e)
        d = torch.arange(n, device=X.device)[:, None]
        rel_w = (up - X).clamp(min=0); rel_c = (X - dn).clamp(min=0)  # coût de forcer chaud / froid, par jour
        opts = []
        # (1) allonger par la fin : [e, e+k) chaud, [e+k, e+k+w) froid
        ep = e + k
        Mw = (d >= e) & (d < ep); Mc = (d >= ep) & (d < ep + w)
        opts.append((Mw, Mc, (k > 0) & (s >= 0) & (e < n) & (ep + w <= n)))
        # (2) allonger par le début : [s−k, s−k+w) chaud, jour s−k−1 froid s'il est chaud
        sp = s - k
        Mw = (d >= sp) & (d < sp + w); Mc = (d == sp - 1) & warm
        opts.append((Mw, Mc, (k > 0) & (s >= 0) & (sp >= 0) & (sp + w <= n)))
        # (3) raccourcir par la fin : [e+k, e+k+w) froid, jour e+k−1 chaud s'il est froid
        Mc = (d >= ep) & (d < ep + w); Mw = (d == ep - 1) & ~warm & (d >= mid)
        opts.append((Mw, Mc, (k < 0) & (s >= 0) & (ep >= mid) & (ep > s) & (ep + w <= n)))
        # (4) raccourcir par le début : [s, s−k) froid, [s−k, s−k+w) chaud
        Mc = (d >= s) & (d < sp); Mw = (d >= sp) & (d < sp + w)
        opts.append((Mw, Mc, (k < 0) & (s >= 0) & (sp <= mid - 1) & (sp + w <= n)))
        best_cost = torch.full((C,), float("inf"), device=X.device); best = torch.full((C,), -1, device=X.device, dtype=torch.long)
        for i, (Mw, Mc, feas) in enumerate(opts):
            cw = torch.where(Mw, rel_w, torch.zeros_like(X)); cc = torch.where(Mc, rel_c, torch.zeros_like(X))
            cost = (cw + cc).sum(0); mx = torch.maximum(cw.max(0).values, cc.max(0).values)
            ok = feas & (mx <= dmax) & (cost < best_cost)
            best_cost = torch.where(ok, cost, best_cost); best = torch.where(ok, torch.full_like(best, i), best)
        Y = X.clone()
        for i, (Mw, Mc, _) in enumerate(opts):
            sel = (best == i)[None, :]
            Y = torch.where(sel & Mw, torch.maximum(Y, torch.full_like(Y, up)), Y)
            Y = torch.where(sel & Mc, torch.minimum(Y, torch.full_like(Y, dn)), Y)
        g1 = GI.gsl(Y, dy, mid, thr, w)
        keep = (g1.to(torch.long) - L).abs() < (g0.to(torch.long) - L).abs()
        out[m] = torch.where(keep[None, :], Y, X)
        nbefore += (g0.to(torch.long) - L).abs().float().sum().item(); nafter += torch.where(keep, (g1.to(torch.long) - L).abs(), (g0.to(torch.long) - L).abs()).float().sum().item()
        n_ok += int(((torch.where(keep, g1.to(torch.long), g0.to(torch.long)) - L) == 0).sum().item()); n_tot += C
    if log:
        print(f"    réparation GSL : |écart| moyen {nbefore / n_tot:.2f} → {nafter / n_tot:.2f} j ; exact dans {n_ok / n_tot:.0%} des (année, cellule)", flush=True)
    return out


def small_spell_member(t: torch.Tensor, u: float, K: int | None, w: int) -> torch.Tensor:
    """Tramage d'une cible t < w (valeurs réalisables 0 ou ≥ w) pour le membre u = (m+½)/K : si K est inconnu, vague de w jours
    avec probabilité t/w (moyenne quantifiée au pas w/K). Sinon, k = ⌊K·t/w⌋ membres portent une vague de longueur ℓ_m ≥ w avec
    Σ ℓ_m = round(K·t) → la moyenne des K membres vaut t à 1/(2K) près ; si k = 0, un seul membre porte w jours quand t ≥ w/(2K)."""
    if K is None:
        return torch.where(torch.full_like(t, u) < t / w, torch.full_like(t, float(w)), torch.zeros_like(t))
    m = int(round(u * K - 0.5))
    R = torch.round(K * t); k = torch.floor(K * t / w)
    base = torch.floor(R / k.clamp(min=1)); extra = R - base * k
    ell = torch.where(torch.full_like(t, float(m)) < extra, base + 1, base).clamp(min=float(w))
    one = torch.where((t >= w / (2 * K)) & (m == 0), torch.full_like(t, float(w)), torch.zeros_like(t))
    return torch.where(k >= 1, torch.where(torch.full_like(t, float(m)) < k, ell, torch.zeros_like(t)), one)


def repair_gsl_build(tas: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor, target: torch.Tensor,
                     dmax: float = 8.0, delta: float = 0.05, mid: int = 181, thr: float = 278.15, w: int = 6, log: bool = False,
                     snap: float = 5.0, sat_freq: torch.Tensor | None = None, p_sat: float = 0.9, u: float | None = None,
                     tasmin: torch.Tensor | None = None, tasmax: torch.Tensor | None = None, K: int | None = None) -> torch.Tensor:
    """Construction EXACTE de GSL par (année, cellule), appliquée après repair_gsl aux cas non exacts (tas n'entre que dans GSL).
    GSL = e − s : s = début de la 1re vague chaude (w jours > thr) finissant au plus tard à mid+w−2 ; e = début de la 1re vague
    froide (w jours ≤ thr) commençant ≥ mid, ou e = n (aucune). Valeurs réalisables : 0 ou w..n → cible < w : 0 ou w (tramage :
    w avec probabilité cible/w). Pour chaque s candidat (0..mid−1, e = s+L), coût Σ|Δtas| de : forcer [s,s+w) chaud, le jour s−1
    froid, un jour sur w froid dans les vagues chaudes antérieures ; forcer [e,e+w) froid, e−1 chaud, un jour sur w chaud dans les
    vagues froides de [mid,e). On applique le s de coût minimal si max|Δ| ≤ dmax (et tasmin ≤ tas ≤ tasmax si fournis), puis on
    garde si le GSL exact se rapproche de L. target (ny, C)."""
    from climx_emulator import gpu_idx as GI
    out = tas.clone(); dev = tas.device
    ny = int(year_idx.max().item()) + 1
    up, dn = thr + delta, thr - delta
    BIG = 1e6
    nb = na = 0.0; n_ok0 = n_ok = 0; n_tot = 0
    zero1 = lambda C: torch.zeros((1, C), device=dev, dtype=torch.float32)  # noqa: E731
    for y in range(ny):
        m = year_idx == y
        X = out[m]; dy = doy[m]; n, C = X.shape
        g0 = GI.gsl(X, dy, mid, thr, w).to(torch.long)
        satL = (target[y] >= 365.0 - snap) if sat_freq is None else ((sat_freq >= p_sat) | (target[y] >= 364.5))
        t_ = target[y].clamp(min=0)
        if u is None:
            small = torch.where(t_ < w / 2, torch.zeros_like(t_), torch.full_like(t_, float(w)))
            tr_ = torch.where(t_ < w, small, torch.round(t_))
        else:
            tr_ = torch.where(t_ < w, small_spell_member(t_, u, K, w), torch.floor(t_ + u))
        L = torch.where(satL, torch.full_like(t_, float(n)), tr_.clamp(max=n)).to(torch.long)  # (C,)
        todo = g0 != L
        nb += (g0 - L).abs().float().sum().item(); n_tot += C; n_ok0 += int((~todo).sum().item())
        if not bool(todo.any()):
            n_ok += C; continue
        warm = X > thr
        cw = (up - X).clamp(min=0); cc = (X - dn).clamp(min=0)  # coût de forcer chaud / froid
        if tasmax is not None:
            TX = tasmax[m]; cw = torch.where((X >= up) | (TX >= up), cw, torch.full_like(cw, BIG))
        if tasmin is not None:
            TN = tasmin[m]; cc = torch.where((X <= dn) | (TN <= dn), cc, torch.full_like(cc, BIG))
        # fenêtres de w jours : somme et max glissants (indices d ≤ n−w), BIG au-delà
        def win(c):
            S = torch.full_like(c, BIG); M = torch.full_like(c, BIG)
            cs = torch.cat([zero1(C), torch.cumsum(c, 0)], 0)
            S[:n - w + 1] = cs[w:] - cs[:-w]; M[:n - w + 1] = c.unfold(0, w, 1).max(-1).values
            return S, M
        W6, MW6 = win(cw); C6, MC6 = win(cc)
        d = torch.arange(n, device=dev)
        before = (dy <= mid + w - 2)[:, None]; after = (dy >= mid)[:, None]
        wb = warm & before; mark_w = wb & (GI.run_lengths(wb) % w == 0)  # w-ième, 2w-ième… jour des vagues chaudes (à casser)
        ca = (~warm) & after; mark_c = ca & (GI.run_lengths(ca) % w == 0)
        mwc = torch.where(mark_w, cc, torch.zeros_like(cc)); mcc = torch.where(mark_c, cw, torch.zeros_like(cw))
        PW = torch.cat([zero1(C), torch.cumsum(mwc, 0)], 0); PWM = torch.cat([zero1(C), torch.cummax(mwc, 0).values], 0)  # [k] : jours < k
        PC = torch.cat([zero1(C), torch.cumsum(mcc, 0)], 0); PCM = torch.cat([zero1(C), torch.cummax(mcc, 0).values], 0)
        # candidats s = 0..mid−1 ; e = s + L
        S = torch.arange(mid, device=dev)[:, None]  # (mid, 1)
        E = S + L[None, :]  # (mid, C)
        at_n = E == n; e_cl = E.clamp(0, n - 1); em1 = (E - 1).clamp(0, n)
        sm1 = (S - 1).clamp(min=0)
        z = torch.zeros((mid, C), device=dev, dtype=torch.float32)
        cost = W6[S[:, 0]] + torch.where(S >= 1, PW[sm1[:, 0]] + cc[sm1[:, 0]], z)
        mx = torch.maximum(MW6[S[:, 0]], torch.where(S >= 1, torch.maximum(PWM[sm1[:, 0]], cc[sm1[:, 0]]), z))
        g = lambda A, I: torch.gather(A, 0, I)  # noqa: E731
        em1c = em1.clamp(max=n - 1)
        cold_in = g(C6, e_cl) + (g(PC, em1) - PC[mid][None]) + torch.where(E - 1 >= mid, g(cw, em1c), z)
        mx_in = torch.maximum(torch.maximum(g(MC6, e_cl), g(PCM, em1)), torch.where(E - 1 >= mid, g(cw, em1c), z))
        cold_n = (PC[n] - PC[mid])[None].expand_as(cost); mx_n = PCM[n][None].expand_as(cost)
        cost = cost + torch.where(at_n, cold_n, cold_in); mx = torch.maximum(mx, torch.where(at_n, mx_n, mx_in))
        feas = (E >= mid) & ((E <= n - w) | at_n) & (mx <= dmax) & (cost < BIG / 2) & (L[None, :] > 0) & todo[None, :]
        cost = torch.where(feas, cost, torch.full_like(cost, float("inf")))
        best = cost.argmin(0); ok = torch.isfinite(cost.gather(0, best[None])[0])  # (C,)
        # L = 0 : casser toutes les vagues chaudes de la zone « avant »
        zero_ok = todo & (L == 0) & (PWM[mid + w - 1] <= dmax) & (PW[mid + w - 1] < BIG / 2)
        s_ = torch.where(ok, best, torch.full_like(best, -1)); e_ = s_ + L
        Y = X.clone()
        dd = d[:, None]
        e_lim = torch.where(e_ < n, e_ - 1, torch.full_like(e_, n))
        force_w = ok[None] & (((dd >= s_[None]) & (dd < s_[None] + w)) | ((e_[None] < n) & (dd == e_[None] - 1) & (e_[None] - 1 >= mid))
                              | (mark_c & (dd >= mid) & (dd < e_lim[None])))
        force_c = ok[None] & (((dd == s_[None] - 1) & (s_[None] >= 1)) | (mark_w & (dd < s_[None] - 1))
                              | ((e_[None] < n) & (dd >= e_[None]) & (dd < e_[None] + w)))
        force_c = force_c | (zero_ok[None] & mark_w & (dd <= mid + w - 2))
        Y = torch.where(force_w, torch.maximum(Y, torch.full_like(Y, up)), Y)
        Y = torch.where(force_c, torch.minimum(Y, torch.full_like(Y, dn)), Y)
        g1 = GI.gsl(Y, dy, mid, thr, w).to(torch.long)
        keep = (g1 - L).abs() < (g0 - L).abs()
        out[m] = torch.where(keep[None, :], Y, X)
        gf = torch.where(keep, g1, g0)
        na += (gf - L).abs().float().sum().item(); n_ok += int((gf == L).sum().item())
    if log:
        print(f"    construction GSL : |écart| moyen {nb / n_tot:.2f} → {na / n_tot:.2f} j ; exact {n_ok0 / n_tot:.0%} → {n_ok / n_tot:.0%} des (année, cellule)", flush=True)
    return out


def _run_end_start(ind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ind (ny, D, C) bool → longueur de la série en cours finissant en d, et commençant en d (0 hors série)."""
    def end(x):
        cs = torch.cumsum(x.to(torch.int32), 1)
        return cs - torch.cummax(torch.where(x, torch.zeros_like(cs), cs), 1).values
    return end(ind), end(ind.flip(1)).flip(1)


def repair_spells(tasmax: torch.Tensor, tasmin: torch.Tensor, tas: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor,
                  tx90: torch.Tensor, tn10: torch.Tensor, targets: torch.Tensor, trust: torch.Tensor | None = None,
                  cut: tuple[float, float] = (3.0, 4.0), delta: float = 0.05, dmax: float = 5.0, iters: int = 80,
                  w: int = 6, log: bool = False, u: float | None = None, K: int | None = None, iters2: int = 0):
    """v320 (13/12) : iters2 > 0 → seconde phase d'au plus iters2 itérations restreinte aux ANNÉES où il reste un écart après les `iters` premières
    (v318/v319 : en 2015, cible relevée par la mémoire de l'état initial, il manque 50-80 j dans 2 % des cases car la boucle s'arrête à 80 bascules) ;
    la première phase est inchangée au bit près.
    Réparation discrète EXACTE de WSDI (tasmax > tx90) et CSDI (tasmin < tn10), séries ≥ w jours comptées DANS
    l'année (comme le code officiel) : valeur réalisable 0 ou ≥ w → N = 0 si cible < cut, sinon round(max(w, cible)).
    Glouton : à chaque itération, par (année, cellule), on bascule (seuil ± delta) le jour dont l'effet exact ΔS
    (fusion / coupure de séries) rapproche le plus de N, au moindre |Δ| ; création d'une série de w jours si besoin.
    Contraintes : aucun franchissement de 0 / 20 / 25 °C (FD, SU, ID, TR intacts), extrêmes annuels et leur jour intacts
    (TXx, TNn), tasmin ≤ tas ≤ tasmax. targets (ny, 8, C) dans T_ORDER ; trust (8, C)."""
    ny = int(year_idx.max().item()) + 1
    TX = to_years(tasmax, year_idx, doy, ny, float("nan")); TN = to_years(tasmin, year_idx, doy, ny, float("nan"))
    TA = to_years(tas, year_idx, doy, ny, float("nan"))
    valid = ~torch.isnan(TX); ndays = valid.sum(1)
    C = TX.shape[2]; dev = TX.device
    inf = torch.tensor(float("inf"), device=dev)
    f = lambda x: torch.where(x >= w, x, torch.zeros_like(x))  # noqa: E731
    msgs = []
    for X, j, th, above, c in ((TX, 6, tx90, True, cut[0]), (TN, 7, tn10, False, cut[1])):
        thr = th[None].expand(ny, -1, -1)
        tgt = targets[:, j]
        if u is None:
            N = torch.where(tgt < c, torch.zeros_like(tgt), torch.round(tgt.clamp(min=float(w)))).to(torch.int64)
        else:  # tramage : E[N] = cible (sous w : small_spell_member — vague de w jours avec probabilité cible/w, ou longueurs réparties si K)
            t_ = tgt.clamp(min=0)
            N = torch.where(t_ < w, small_spell_member(t_, u, K, w), torch.floor(t_ + u)).to(torch.int64)
        N = torch.minimum(N, ndays)
        on = torch.ones(C, dtype=torch.bool, device=dev) if trust is None else trust[j] > 0
        if above:
            ext = torch.nan_to_num(X, nan=-1e9).max(1, keepdim=True).values
            prot = torch.zeros_like(valid).scatter(1, torch.nan_to_num(X, nan=-1e9).argmax(1, keepdim=True), True)
        else:
            ext = torch.nan_to_num(X, nan=1e9).min(1, keepdim=True).values
            prot = torch.zeros_like(valid).scatter(1, torch.nan_to_num(X, nan=1e9).argmin(1, keepdim=True), True)
        def _loop(X, thr, valid, prot, ext, TN, TX, TA, N, n_it):
            e_first = None; last = None; it = -1
            for it in range(n_it):
                ind = ((X > thr) if above else (X < thr)) & valid
                r_end, r_start = _run_end_start(ind)
                S = (ind & (r_end + r_start - 1 >= w)).sum(1)
                e = torch.where(on[None, :], N - S, torch.zeros_like(S))
                if e_first is None:
                    e_first = e.abs().float().mean().item()
                tot = int(e.abs().sum().item())
                if tot == 0 or tot == last:
                    break
                last = tot
                a = torch.cat([torch.zeros_like(r_end[:, :1]), r_end[:, :-1]], 1)
                b = torch.cat([r_start[:, 1:], torch.zeros_like(r_start[:, :1])], 1)
                g = f(a + 1 + b) - f(a) - f(b)
                dS = torch.where(ind, -g, g)
                up, dn = thr + delta, thr - delta
                new = torch.where(ind, dn, up) if above else torch.where(ind, up, dn)
                cost = (new - X).abs()
                ok = valid & ~prot & (cost <= dmax)
                if above:
                    ok &= ((new > 298.15) == (X > 298.15)) & ((new < 273.15) == (X < 273.15)) & (new <= ext) & (new >= TN) & (new >= TA)
                else:
                    ok &= ((new < 273.15) == (X < 273.15)) & ((new > 293.15) == (X > 293.15)) & (new >= ext) & (new <= TX) & (new <= TA)
                ea = e.abs()[:, None, :]
                nerr = (e[:, None, :] - dS).abs()
                good = ok & (nerr < ea)
                key = torch.where(good, nerr.to(cost.dtype) * 1e4 + cost, inf)
                kmin, best = key.min(1)
                has = torch.isfinite(kmin) & (e != 0)
                sel = torch.zeros_like(valid).scatter(1, best[:, None, :], True) & has[:, None, :]
                # création d'une série de w jours là où aucune bascule simple n'aide et où il manque ≥ w jours
                need = (~has) & (e >= w)
                if bool(need.any()):
                    cin = torch.where(ind, torch.zeros_like(cost), torch.where(ok, cost, torch.full_like(cost, 1e6)))
                    cs = torch.cat([torch.zeros_like(cin[:, :1]), torch.cumsum(cin.to(torch.float64), 1)], 1)
                    win = cs[:, w:] - cs[:, :-w]  # (ny, D-w+1, C)
                    vmin, s0 = win.min(1)
                    need &= vmin < 1e5
                    d = torch.arange(X.shape[1], device=dev)[None, :, None]
                    inw = (d >= s0[:, None, :]) & (d < s0[:, None, :] + w) & need[:, None, :] & ~ind
                    sel = sel | inw
                X.copy_(torch.where(sel, new, X))
            return e_first, it
        e_first, it = _loop(X, thr, valid, prot, ext, TN, TX, TA, N, iters)
        it2 = 0; na2 = 0
        if iters2 > 0:  # v320 : seconde phase sur les seules années encore en écart (sous-tenseurs, mêmes règles et mêmes contraintes)
            ind = ((X > thr) if above else (X < thr)) & valid
            r_end, r_start = _run_end_start(ind)
            e = torch.where(on[None, :], N - (ind & (r_end + r_start - 1 >= w)).sum(1), torch.zeros_like(N))
            ya = (e != 0).any(1).nonzero().flatten(); na2 = int(ya.numel())
            if na2 > 0:
                Xs = X[ya].clone()
                _, it2 = _loop(Xs, thr[ya], valid[ya], prot[ya], ext[ya], Xs if not above else TN[ya], Xs if above else TX[ya], TA[ya], N[ya], iters2)
                X[ya] = Xs; it2 += 1
        ind = ((X > thr) if above else (X < thr)) & valid
        r_end, r_start = _run_end_start(ind)
        S = (ind & (r_end + r_start - 1 >= w)).sum(1)
        e = torch.where(on[None, :], N - S, torch.zeros_like(S))
        msgs.append(f"{'WSDI' if above else 'CSDI'} |écart| {e_first:.2f}→{e.abs().float().mean().item():.2f} j, exact {(e == 0).float().mean().item():.0%} ({it + 1} it" + (f" + {it2} it sur {na2} années" if iters2 > 0 else "") + ")")
    if log:
        print("    réparation vagues : " + " ; ".join(msgs), flush=True)
    return TX[year_idx, doy], TN[year_idx, doy]


# ----------------------------------------------------------------------------- passe exacte pluie (v91 + repli v93, 24/10)
LIM_EXACT = 3.0  # bornes de la bissection sur le log-facteur (e^±3 ≈ ×20)


def _r5(P: torch.Tensor) -> torch.Tensor:
    """P (ny, 365, C) → somme glissante de 5 jours finissant chaque jour, sur la série APLATIE (fenêtres à cheval sur deux années
    comptées pour l'année du dernier jour, comme gpu_idx.compute_indices) ; 4 premiers jours → −1."""
    ny, T, C = P.shape
    f = P.reshape(ny * T, C)
    r = f.clone()
    for s in range(1, 5):
        r[s:] += f[:-s]
    r[:4] = -1.0
    return r.reshape(ny, T, C)


def exact_pr(pr: torch.Tensor, year_idx: torch.Tensor, doy: torch.Tensor, thr95: torch.Tensor, targets: torch.Tensor,
             rounds: int = 2, iters: int = 18, delta: float = 1e-3, revert_tol: float = 0.03, log: bool = False,
             sig: torch.Tensor | None = None, best: bool = False) -> torch.Tensor:
    """Passe EXACTE finale (par membre, après repair_pr_disc) : Rx5day, R95p, SDII atteignent leurs cibles par mise à l'échelle des
    jours HUMIDES de trois ensembles disjoints (fenêtre Rx5day : b ; jours > seuil hors fenêtre : c ; autres : a), bornes par jour
    figeant sec/humide (CDD, CWD), le côté 10 mm (R10mm) et le côté du seuil R95p ; bissections Rx5day → R95p → SDII.
    pr (T, C) kg m-2 s-1 → pr' (T, C) ; thr95 (365, C) mm/j ; targets (ny, 6, C) ordre PR_ORDER.
    revert_tol (v93) : (année, cellule) dont l'une des trois cibles reste à plus de revert_tol (relatif, dénominateur max(1, cible))
    → champ d'origine restauré (cellules sèches : 2 jours libres médians, SDII inatteignable ; la passe partielle y perdait −0,10 de nNSE)."""
    ny = int(year_idx.max().item()) + 1
    P0 = to_years((pr * MM_DAY).clamp(min=0).float(), year_idx, doy, ny, 0.0)  # (ny, 365, C)
    C = P0.shape[2]
    thr = thr95[None].float()  # (1, 365, C)
    wet = P0 >= WET
    hi10 = P0 >= 10.0
    above = P0 > thr
    lo = torch.where(hi10, torch.full_like(P0, 10.0), torch.full_like(P0, WET))
    lo = torch.where(above, torch.maximum(lo, thr + delta), lo)
    hi = torch.where(hi10, torch.full_like(P0, float("inf")), torch.full_like(P0, 10.0 - delta))
    hi = torch.where(above, hi, torch.minimum(hi, (thr - delta).expand_as(P0)))  # seuil − delta (28/10) : un jour monté pile au seuil float32 était compté par xclim (R95p 93-97 % au lieu de 100 %)
    frozen = (~wet) | (lo > hi)
    lo = torch.where(frozen, P0, lo); hi = torch.where(frozen, P0, hi)
    free = wet & ~frozen
    cnt = wet.sum(1).float()  # (ny, C) jours humides (fixe)
    tg = targets.clamp(min=0).float()
    t_rx, t_r95, t_sdii = tg[:, 0], tg[:, 3], tg[:, 4]
    cur = (_r5(P0).max(1).values, (P0 * above).sum(1), torch.where(cnt > 0, (P0 * wet).sum(1) / cnt.clamp(min=1), torch.zeros_like(cnt)))
    t_rx, t_r95, t_sdii = (torch.where(torch.isfinite(t_), t_, c_) for t_, c_ in zip((t_rx, t_r95, t_sdii), cur))  # cible non finie → inchangé
    a = torch.zeros((ny, C), device=P0.device); b = torch.zeros_like(a); c = torch.zeros_like(a)
    inW = torch.zeros_like(wet); inA = above & free; inR = free & ~above

    def apply(a_, b_, c_):
        s = b_[:, None, :] * inW + c_[:, None, :] * inA + a_[:, None, :] * inR
        return torch.where(frozen, P0, torch.minimum(torch.maximum(P0 * torch.exp(s), lo), hi))

    def f_sdii(P):
        return torch.where(cnt > 0, (P * wet).sum(1) / cnt.clamp(min=1), torch.zeros_like(cnt))

    def f_r95(P):
        return (P * above).sum(1)

    def f_rx5(P):
        return _r5(P).max(1).values

    def bisect(fn, target, which):
        L = torch.full_like(a, -LIM_EXACT); H = torch.full_like(a, LIM_EXACT)
        for _ in range(iters):
            mid = 0.5 * (L + H)
            P = apply(mid, b, c) if which == 0 else (apply(a, mid, c) if which == 1 else apply(a, b, mid))
            less = fn(P) < target
            L = torch.where(less, mid, L); H = torch.where(less, H, mid)
        return 0.5 * (L + H)

    ar = torch.arange(365, device=P0.device)[None, :, None]
    for _ in range(rounds):
        P = apply(a, b, c)
        k = _r5(P).argmax(1, keepdim=True)  # (ny, 1, C) jour de fin de la fenêtre max courante
        inW = (ar <= k) & (ar >= k - 4) & free
        inA = above & free & ~inW
        inR = free & ~above & ~inW
        b = bisect(f_rx5, t_rx, 1)
        c = bisect(f_r95, t_r95, 2)
        a = bisect(f_sdii, t_sdii, 0)
    P = apply(a, b, c)
    bad = torch.zeros((ny, C), dtype=torch.bool, device=P0.device)
    for nm, fn, t in (("Rx5day", f_rx5, t_rx), ("R95p", f_r95, t_r95), ("SDII", f_sdii, t_sdii)):
        v = fn(P); rel_ = (v - t).abs() / t.clamp(min=1.0)
        if revert_tol > 0:
            bad |= rel_ > revert_tol
        if log:
            print(f"    pluie exacte {nm}: {(rel_ <= 1e-3).float().mean():.1%} des (année, cellule) à 1e-3 ; |écart|/cible médian {((v - t).abs() / t.clamp(min=1e-6)).median():.2e}", flush=True)
    if revert_tol > 0:
        if best and sig is not None:  # v321 (13/12) : pas de repli si la passe exacte est, au total, plus proche des trois cibles que le champ d'origine
            def err(vals):            # (écarts normalisés par la σ résiduelle d'entraînement de chaque indice, planchers 0,5 mm / 1 mm / 0,1 mm/j)
                return sum(((v_ - t_) / s_.float().clamp(min=fl_)[None]) ** 2 for v_, t_, s_, fl_ in zip(vals, (t_rx, t_r95, t_sdii), (sig[0], sig[3], sig[4]), (0.5, 1.0, 0.1)))
            keep = err((f_rx5(P), f_r95(P), f_sdii(P))) < err(cur)
            if log:
                print(f"    pluie exacte (v321) : {bad.float().mean():.1%} des (année, cellule) manquent une cible à plus de {revert_tol:.0%} ; dont plus proches des cibles que le champ d'origine (gardées) : {(bad & keep).float().sum() / bad.float().sum().clamp(min=1):.1%}", flush=True)
            bad = bad & ~keep
        P = torch.where(bad[:, None, :], P0, P)
        if log:
            print(f"    pluie exacte : repli au champ d'origine pour {bad.float().mean():.1%} des (année, cellule) (cible manquée à plus de {revert_tol:.0%})", flush=True)
    return (P[year_idx, doy] / MM_DAY).to(pr.dtype)
