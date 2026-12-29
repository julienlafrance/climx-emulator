"""Pattern scaling par quantiles + quantile-delta mapping.

Ajustement : pour chaque (variable, mois, niveau q, cellule), le quantile empirique des valeurs journalières de chaque
(année, mois) est régressé linéairement sur G :  Q_q = a_q + b_q·G  (années d'entraînement).
Génération : chaque jour x du gabarit (année y*) est situé à son niveau u dans les quantiles AJUSTÉS de l'année
donneuse Q(G_y*) et déplacé au même niveau des quantiles ajustés de l'année cible Q(G_t) :
   additif  x' = x + [Q_u(G_t) − Q_u(G_y*)]   (température) ;   multiplicatif x' = x·Q_u(G_t)/Q_u(G_y*) (pluie, garde sec).
Au-delà des niveaux extrêmes, le delta du bord s'applique.
"""
from __future__ import annotations

import torch

LEVELS = torch.tensor([0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995])
MONTH_LEN = torch.tensor([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
EPS = 1e-9


def monthly_quantiles(x: torch.Tensor, year_idx: torch.Tensor, month: torch.Tensor, doy: torch.Tensor, ny: int) -> torch.Tensor:
    """x (T, C) → (ny, 12, L, C) quantiles empiriques par (année, mois) (interpolation linéaire, NaN ignorés)."""
    dev = x.device
    C = x.shape[1]
    out = torch.empty((ny, 12, len(LEVELS), C), device=dev, dtype=torch.float32)
    starts = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(MONTH_LEN, 0)[:-1]])
    for m in range(12):
        n = int(MONTH_LEN[m])
        sel = month == m
        pos = (doy[sel] - starts[m].to(dev)).clamp(0, n - 1)
        buf = torch.full((ny, n, C), float("nan"), device=dev, dtype=torch.float32)
        buf[year_idx[sel], pos] = x[sel].float()
        s, _ = torch.sort(buf, 1)  # NaN en fin
        cnt = (~torch.isnan(buf)).sum(1)  # (ny, C)
        lv = LEVELS.to(dev)
        posq = lv[None, :, None] * (cnt[:, None, :] - 1).float()  # (ny, L, C) position fractionnaire
        lo = torch.floor(posq).long().clamp(min=0)
        hi = torch.minimum(lo + 1, (cnt[:, None, :] - 1).clamp(min=0))
        lo = torch.minimum(lo, hi)
        fr = (posq - lo.float()).clamp(0, 1)
        g_lo = torch.gather(s, 1, lo); g_hi = torch.gather(s, 1, hi)
        out[:, m] = g_lo + fr * (g_hi - g_lo)
    return out


def fit_linear_G(G: torch.Tensor, Q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Q (n, 12, L, C) ~ a + b·G → a, b (12, L, C)."""
    Gm = G.mean(); Gc = (G - Gm).to(torch.float64)
    var = (Gc**2).sum()
    Qd = Q.to(torch.float64)
    Qm = Qd.mean(0)
    b = torch.einsum("n,nmlc->mlc", Gc, Qd - Qm) / var
    a = Qm - b * Gm
    return a.float(), b.float()


def quantiles_at(a: torch.Tensor, b: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """→ (len(G), 12, L, C), rendus monotones en niveau."""
    q = a[None] + b[None] * G[:, None, None, None].float()
    return torch.cummax(q, dim=2).values


def map_sequence(x: torch.Tensor, month: torch.Tensor, doy_pos_year: torch.Tensor, Q_src: torch.Tensor, Q_tgt: torch.Tensor,
                 mult: bool) -> torch.Tensor:
    """x (T, C) jours du gabarit déjà alignés sur l'axe cible ; Q_src (T, L, C) quantiles ajustés de l'année donneuse
    pour chaque jour ; Q_tgt (T, L, C) quantiles cibles ; → x' (T, C)."""
    L = Q_src.shape[1]
    xs = x.float()
    k = (xs[:, None, :] >= Q_src).sum(1) - 1  # (T, C) ∈ [-1, L-1]
    kc = k.clamp(0, L - 2)
    g = lambda Q, idx: torch.gather(Q, 1, idx[:, None, :])[:, 0]  # noqa: E731
    q0, q1 = g(Q_src, kc), g(Q_src, kc + 1)
    t0, t1 = g(Q_tgt, kc), g(Q_tgt, kc + 1)
    w = ((xs - q0) / (q1 - q0).clamp(min=EPS)).clamp(0, 1)
    inside = (k >= 0) & (k <= L - 2)
    if mult:
        r0 = t0 / q0.clamp(min=EPS); r1 = t1 / q1.clamp(min=EPS)
        ratio = (1 - w) * r0 + w * r1
        edge = torch.where(k < 0, t0 / q0.clamp(min=EPS), t1 / q1.clamp(min=EPS))
        ratio = torch.where(inside, ratio, edge)
        ratio = torch.where(torch.minimum(q0, q1) < 1e-7, torch.ones_like(ratio), ratio)  # régime sec : pas d'échelle
        return xs * ratio.clamp(0.0, 10.0)
    delta = (1 - w) * (t0 - q0) + w * (t1 - q1)
    edge = torch.where(k < 0, t0 - q0, t1 - q1)
    return xs + torch.where(inside, delta, edge)
