"""Indices ClimX et briques du pipeline gabarit en torch (GPU), vectorisés sur les cellules.
Port de fastidx.py (validé contre xclim) ; validé contre fastidx par v9_valide_gpu.py.

Conventions : tableaux journaliers (T, C) float32 ; years (T,) int ; doy (T,) int 0..364 ; month (T,) int 0..11.
Seuils (365, C). Indices → (n_years, 15, C) dans l'ordre INDEX_ORDER.
"""
from __future__ import annotations

import numpy as np
import torch

INDEX_ORDER = ["FD", "SU", "ID", "TR", "GSL", "TXx", "TNn", "WSDI", "CSDI", "Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]
MM_DAY = 86400.0
WET = 1.0
GROUP = {"T": ["FD", "SU", "ID", "TR", "GSL", "TXx", "TNn", "WSDI", "CSDI"],
         "P": ["Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]}
VAR_GROUP = {"tas": "T", "tasmax": "T", "tasmin": "T", "pr": "P"}
VARS = ["tas", "tasmax", "tasmin", "pr"]


# ----------------------------------------------------------------------------- séries (axe 0)
def run_lengths(mask: torch.Tensor) -> torch.Tensor:
    cs = torch.cumsum(mask.to(torch.int32), 0)
    reset = torch.cummax(torch.where(mask, torch.zeros_like(cs), cs), 0).values
    return cs - reset


def longest_run(mask: torch.Tensor) -> torch.Tensor:
    return run_lengths(mask).max(0).values


def windowed_run_count(mask: torch.Tensor, w: int) -> torch.Tensor:
    T, C = mask.shape
    if T < w:
        return torch.zeros(C, dtype=torch.int32, device=mask.device)
    z = torch.zeros((1, C), dtype=torch.int32, device=mask.device)
    cs = torch.cat([z, torch.cumsum(mask.to(torch.int32), 0)], 0)
    starts = (cs[w:] - cs[:-w]) == w  # (T-w+1, C)
    cs2 = torch.cat([z, torch.cumsum(starts.to(torch.int32), 0)], 0)
    ar = torch.arange(T, device=mask.device)
    lo = (ar - w + 1).clamp(min=0)
    hi = torch.minimum(ar, torch.tensor(T - w, device=mask.device)) + 1
    belong = (cs2[hi] - cs2[lo]) > 0
    return belong.sum(0)


def first_run_start(mask: torch.Tensor, w: int) -> torch.Tensor:
    T, C = mask.shape
    if T < w:
        return torch.full((C,), -1, dtype=torch.long, device=mask.device)
    z = torch.zeros((1, C), dtype=torch.int32, device=mask.device)
    cs = torch.cat([z, torch.cumsum(mask.to(torch.int32), 0)], 0)
    starts = (cs[w:] - cs[:-w]) == w
    any_ = starts.any(0)
    idx = starts.to(torch.int8).argmax(0)
    return torch.where(any_, idx, torch.full_like(idx, -1))


def gsl(tas_y: torch.Tensor, doy_y: torch.Tensor, mid_doy: int = 181, thresh: float = 278.15, w: int = 6) -> torch.Tensor:
    T = tas_y.shape[0]
    before = (doy_y <= mid_doy + w - 2)[:, None]
    after = (doy_y >= mid_doy)[:, None]
    warm = tas_y > thresh
    start = first_run_start(warm & before, w)
    end = first_run_start(~warm & after, w)
    end = torch.where(end < 0, torch.full_like(end, T), end)
    length = torch.where(start < 0, torch.zeros_like(end), end - start)
    return length.clamp(min=0)


# ----------------------------------------------------------------------------- seuils type 8
def percentile_doy(x: torch.Tensor, doy: torch.Tensor, per: float, window: int = 5) -> torch.Tensor:
    """Réplique de xclim percentile_doy (fenêtre centrée sur l'axe continu, quantile type 8, NaN des bords ignorés)."""
    T, C = x.shape
    h = window // 2
    pad = torch.full((h, C), float("nan"), device=x.device, dtype=x.dtype)
    xp = torch.cat([pad, x, pad], 0)
    win = torch.stack([xp[k:k + T] for k in range(window)], 0)  # (window, T, C)
    out = torch.empty((365, C), device=x.device, dtype=torch.float64)
    p = per / 100.0
    for d in range(365):
        sel = win[:, doy == d, :].reshape(-1, C).to(torch.float64)
        s, _ = torch.sort(sel, 0)  # NaN en fin
        n = (~torch.isnan(sel)).sum(0)  # (C,)
        pos = (n.to(torch.float64) + 1.0 / 3.0) * p + 1.0 / 3.0 - 1.0  # 0-based
        pos = pos.clamp(min=0)
        lo = torch.floor(pos).to(torch.long).clamp(max=s.shape[0] - 1)
        hi = torch.minimum(lo + 1, n - 1).clamp(min=0)
        lo = torch.minimum(lo, n - 1).clamp(min=0)
        frac = (pos - lo.to(torch.float64)).clamp(0, 1)
        ar = torch.arange(C, device=x.device)
        out[d] = s[lo, ar] + frac * (s[hi, ar] - s[lo, ar])
    return out.to(x.dtype)


# ----------------------------------------------------------------------------- indices
def compute_indices(tas, tasmax, tasmin, pr, years: torch.Tensor, doy: torch.Tensor, tx90, tn10, pr95) -> torch.Tensor:
    """→ (n_years, 15, C) float32. pr en kg m-2 s-1 ; seuils (365, C) en K et mm/jour."""
    dev = tas.device
    pr_mm = pr * MM_DAY
    uy = torch.unique(years)
    C = tas.shape[1]
    out = torch.full((len(uy), 15, C), float("nan"), device=dev, dtype=torch.float32)
    cs = torch.cat([torch.zeros((1, C), device=dev, dtype=torch.float64), torch.cumsum(pr_mm.to(torch.float64), 0)], 0)
    r5 = torch.full_like(pr_mm, float("nan"))
    r5[4:] = (cs[5:] - cs[:-5]).to(pr_mm.dtype)
    thr_tx, thr_tn, thr_pr = tx90[doy], tn10[doy], pr95[doy]
    for i, y in enumerate(uy.tolist()):
        m = years == y
        TX, TN, TA, P = tasmax[m], tasmin[m], tas[m], pr_mm[m]
        out[i, 0] = (TN < 273.15).sum(0)
        out[i, 1] = (TX > 298.15).sum(0)
        out[i, 2] = (TX < 273.15).sum(0)
        out[i, 3] = (TN > 293.15).sum(0)
        out[i, 4] = gsl(TA, doy[m])
        out[i, 5] = TX.max(0).values
        out[i, 6] = TN.min(0).values
        out[i, 7] = windowed_run_count(TX > thr_tx[m], 6)
        out[i, 8] = windowed_run_count(TN < thr_tn[m], 6)
        out[i, 9] = torch.nan_to_num(r5[m], nan=-1.0).max(0).values
        out[i, 10] = longest_run(P < WET)
        out[i, 11] = longest_run(P >= WET)
        out[i, 12] = torch.where(P > thr_pr[m], P, torch.zeros_like(P)).sum(0)
        wet = P >= WET
        cnt = wet.sum(0)
        out[i, 13] = torch.where(cnt > 0, torch.where(wet, P, torch.zeros_like(P)).sum(0) / cnt.clamp(min=1), torch.zeros_like(cnt, dtype=P.dtype))
        out[i, 14] = (P >= 10.0).sum(0)
    return out


# ----------------------------------------------------------------------------- pipeline gabarit
def monthly_means(x: torch.Tensor, year_idx: torch.Tensor, month: torch.Tensor, ny: int) -> torch.Tensor:
    """x (T, C) → (ny, 12, C) moyennes par (année, mois)."""
    key = year_idx * 12 + month
    C = x.shape[1]
    s = torch.zeros((ny * 12, C), device=x.device, dtype=torch.float64).index_add_(0, key, x.to(torch.float64))
    n = torch.zeros(ny * 12, device=x.device, dtype=torch.float64).index_add_(0, key, torch.ones_like(key, dtype=torch.float64))
    return (s / n.clamp(min=1)[:, None]).reshape(ny, 12, C).to(x.dtype)


_MONTH_LEN = torch.tensor([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=torch.float32)
_MONTH_MID = (torch.cumsum(_MONTH_LEN, 0) - _MONTH_LEN / 2 - 0.5)  # doy (0-based) du milieu de chaque mois, noleap


def daily_base(M: torch.Tensor, year_idx: torch.Tensor, month: torch.Tensor, doy: torch.Tensor, interp: bool) -> torch.Tensor:
    """Base journalière (T, C) à partir des moyennes mensuelles M (ny, 12, C) : en escalier (interp=False) ou interpolée
    linéairement entre milieux de mois (interp=True, continue, sans marche de fin de mois ; bouclée Déc↔Jan)."""
    if not interp:
        return M[year_idx, month]
    mid = _MONTH_MID.to(M.device)
    d = doy.to(torch.float32)
    # mois précédent/suivant au sens des milieux : m0 = dernier milieu ≤ d (Déc de l'année si d < mid[0])
    m0 = (torch.searchsorted(mid, d, right=True) - 1) % 12
    m1 = (m0 + 1) % 12
    a = mid[m0]; b = mid[m1]
    span = torch.where(b > a, b - a, b - a + 365.0)
    dd = torch.where(d >= a, d - a, d - a + 365.0)
    w = (dd / span).clamp(0, 1)[:, None]
    return (1 - w) * M[year_idx, m0] + w * M[year_idx, m1]


def templates(x: torch.Tensor, M: torch.Tensor, year_idx: torch.Tensor, month: torch.Tensor, doy: torch.Tensor,
              ny: int, ratio: bool, interp: bool = False) -> torch.Tensor:
    """(ny, 365, C) anomalies (x − M) ou ratios (x / M) journaliers ; jour manquant (année tronquée) → report."""
    base = daily_base(M, year_idx, month, doy, interp)
    val = torch.where(base > 0, x / base.clamp(min=1e-30), torch.zeros_like(x)) if ratio else x - base
    out = torch.full((ny, 365, x.shape[1]), float("nan"), device=x.device, dtype=x.dtype)
    out[year_idx, doy] = val
    miss = torch.isnan(out[:, 364, 0])
    out[miss, 364] = out[miss, 363]
    return out


def fit_quadratic(G: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Y (n, k) ~ [1, G, G²] → coef (3, k) (moindres carrés, float64)."""
    A = torch.stack([torch.ones_like(G), G, G**2], 1).to(torch.float64)
    # "gels" is the only driver on CUDA; the CPU default ("gelsy") returns slightly different solutions from call to call
    return torch.linalg.lstsq(A, Y.to(torch.float64), driver="gels").solution


def predict_quadratic(coef: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    A = torch.stack([torch.ones_like(G), G, G**2], 1).to(torch.float64)
    return A @ coef


def fit_monthly(G: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """M (n, 12, C) → coef (3, 12, C)."""
    n, _, C = M.shape
    return fit_quadratic(G, M.reshape(n, -1)).reshape(3, 12, C)


def predict_monthly(coef: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    return predict_quadratic(G=G, coef=coef.reshape(3, -1)).reshape(len(G), coef.shape[1], coef.shape[2]).to(torch.float32)


def reconstruct(coef: dict, G_t: torch.Tensor, tmpl: dict, sel: dict, year_idx: torch.Tensor, month: torch.Tensor,
                doy: torch.Tensor, interp: bool = False) -> dict:
    """Champs journaliers (T, C) : M̂(mois, G_t) + anomalies du gabarit sélectionné (tas*), max(M̂,0)·ratios (pr).
    sel : var → (C,) indice d'année gabarit dans tmpl[var] (ny, 365, C)."""
    C = tmpl["tas"].shape[2]
    ar = torch.arange(C, device=G_t.device)
    out = {}
    for v in VARS:
        Mhat = predict_monthly(coef[v], G_t)  # (nt, 12, C)
        base = daily_base(Mhat, year_idx, month, doy, interp)  # (T, C)
        tp = tmpl[v][sel[v], :, ar].T  # (365, C)
        a = tp[doy]
        out[v] = base.clamp(min=0) * a if v == "pr" else base + a
    return out


# ----------------------------------------------------------------------------- morphing de distribution (μ, σ, κ ; θ₂ pluie)
def monthly_stats(x: torch.Tensor, year_idx: torch.Tensor, month: torch.Tensor, ny: int, ratio: bool) -> dict:
    """Statistiques mensuelles par année : température → mu, sd (écart-type journalier), sk (asymétrie) ;
    pluie (ratio=True) → mu et m2 = moyenne des ratios² (concentration). Toutes (ny, 12, C)."""
    key = year_idx * 12 + month
    C = x.shape[1]
    xd = x.to(torch.float64)
    n = torch.zeros(ny * 12, device=x.device, dtype=torch.float64).index_add_(0, key, torch.ones_like(key, dtype=torch.float64))
    s1 = torch.zeros((ny * 12, C), device=x.device, dtype=torch.float64).index_add_(0, key, xd)
    mu = s1 / n.clamp(min=1)[:, None]
    if ratio:
        r = torch.where(mu[key] > 0, xd / mu[key].clamp(min=1e-30), torch.zeros_like(xd))
        m2 = torch.zeros((ny * 12, C), device=x.device, dtype=torch.float64).index_add_(0, key, r**2) / n.clamp(min=1)[:, None]
        return {"mu": mu.reshape(ny, 12, C).float(), "m2": m2.reshape(ny, 12, C).float()}
    d = xd - mu[key]
    s2 = torch.zeros((ny * 12, C), device=x.device, dtype=torch.float64).index_add_(0, key, d**2) / (n - 1).clamp(min=1)[:, None]
    sd = torch.sqrt(s2.clamp(min=0))
    s3 = torch.zeros((ny * 12, C), device=x.device, dtype=torch.float64).index_add_(0, key, d**3) / n.clamp(min=1)[:, None]
    sk = torch.where(sd > 1e-6, s3 / sd.clamp(min=1e-6) ** 3, torch.zeros_like(s3)).clamp(-3, 3)
    return {"mu": mu.reshape(ny, 12, C).float(), "sd": sd.reshape(ny, 12, C).float(), "sk": sk.reshape(ny, 12, C).float()}


def _theta_for_m2(R: torch.Tensor, m2_target: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """R (365, C) ratios du gabarit ; m2_target (12, C) ; → θ (12, C) tel que mean((R^θ/mean(R^θ))²) = m2_target par mois,
    bissection vectorisée sur θ ∈ [0.3, 3] (m2 est croissant en θ)."""
    dev = R.device
    mo = torch.repeat_interleave(torch.arange(12, device=dev), _MONTH_LEN.to(dev).to(torch.long))  # (365,) mois de chaque doy
    lo = torch.full_like(m2_target, 0.3); hi = torch.full_like(m2_target, 3.0)
    logR = torch.log(R.clamp(min=1e-6))
    for _ in range(iters):
        th = (lo + hi) / 2
        Rt = torch.exp(th[mo] * logR)  # (365, C)
        n = torch.zeros((12, R.shape[1]), device=dev, dtype=Rt.dtype).index_add_(0, mo, torch.ones_like(Rt))
        s1 = torch.zeros_like(n).index_add_(0, mo, Rt); s2 = torch.zeros_like(n).index_add_(0, mo, Rt**2)
        m2 = (s2 / n.clamp(min=1)) / (s1 / n.clamp(min=1)).clamp(min=1e-12) ** 2
        too_high = m2 > m2_target
        hi = torch.where(too_high, th, hi); lo = torch.where(too_high, lo, th)
    return (lo + hi) / 2


def reconstruct_morph(coef: dict, G_t: torch.Tensor, tmpl: dict, sel: dict, year_idx: torch.Tensor, month: torch.Tensor,
                      doy: torch.Tensor, tstats: dict, interp: bool = False) -> dict:
    """Comme reconstruct, mais la forme de la distribution journalière suit le forçage :
    température x = μ̂ + ŝ·[z + (κ̂ − κ_y*)/6·(z² − 1)], z = anomalie du gabarit / s_y* ;
    pluie P = M̂·R^θ / mean(R^θ) avec θ tel que la concentration m₂ atteigne m̂₂(G).
    coef[v] = {"mu","sd","sk"} ou {"mu","m2"} (3, 12, C) ; tstats[v] = stats des années d'entraînement (ny, 12, C)."""
    C = tmpl["tas"].shape[2]
    ar = torch.arange(C, device=G_t.device)
    nt = len(G_t)
    out = {}
    for v in VARS:
        mu_hat = predict_monthly(coef[v]["mu"], G_t)  # (nt, 12, C)
        base = daily_base(mu_hat, year_idx, month, doy, interp)
        tp = tmpl[v][sel[v], :, ar].T  # (365, C) anomalies (température) ou ratios (pluie) du gabarit
        if v == "pr":
            m2_hat = predict_monthly(coef[v]["m2"], G_t).clamp(min=1.0)  # (nt, 12, C)
            mo = torch.repeat_interleave(torch.arange(12, device=G_t.device), _MONTH_LEN.to(G_t.device).to(torch.long))
            Pt = torch.empty((nt, 365, C), device=G_t.device, dtype=tp.dtype)
            for t in range(nt):
                th = _theta_for_m2(tp, m2_hat[t])  # (12, C)
                Rt = torch.exp(th[mo] * torch.log(tp.clamp(min=1e-6)))
                n = torch.zeros((12, C), device=G_t.device, dtype=Rt.dtype).index_add_(0, mo, torch.ones_like(Rt))
                s1 = torch.zeros_like(n).index_add_(0, mo, Rt)
                Pt[t] = Rt / (s1 / n.clamp(min=1))[mo].clamp(min=1e-12)
            out[v] = base.clamp(min=0) * Pt[year_idx, doy]
        else:
            sd_hat = predict_monthly(coef[v]["sd"], G_t)
            sk_hat = predict_monthly(coef[v]["sk"], G_t)
            sd_y = tstats[v]["sd"][sel[v], :, ar].T  # (12, C) du gabarit
            sk_y = tstats[v]["sk"][sel[v], :, ar].T
            mo = torch.repeat_interleave(torch.arange(12, device=G_t.device), _MONTH_LEN.to(G_t.device).to(torch.long))
            z = torch.where(sd_y[mo] > 1e-3, tp / sd_y[mo].clamp(min=1e-3), torch.zeros_like(tp))  # (365, C)
            sd_floor = 0.1 * tstats[v]["sd"].mean(0)  # (12, C)
            sd_t = torch.maximum(sd_hat, sd_floor[None])  # (nt, 12, C)
            dk = (sk_hat - sk_y[None]).clamp(-2, 2)  # (nt, 12, C)
            zz = z[doy]  # (T, C)
            out[v] = base + sd_t[year_idx, month] * (zz + dk[year_idx, month] / 6.0 * (zz**2 - 1.0))
    return out


def cell_nnse(gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """(n, k, C) → nNSE (k, C) ; NaN si var ≤ 1e-6."""
    var = gt.var(0, unbiased=False)
    mse = ((gt - pred) ** 2).mean(0)
    valid = var > 1e-6
    r2 = torch.where(valid, 1 - mse / var.clamp(min=1e-6), torch.full_like(var, float("nan")))
    return r2 / (2 - r2)
