"""Target value of each index, year and cell of the scenario to predict.

The score rewards the expected value of an index, not one realistic draw. The target is built in this order:

1. forced response: regressions of the training indices on the warming level G;
2. mixture with the transported targets: indices recomputed on training years moved to the same G (gpu_shift);
3. optional maps, at full resolution only: analogue cells for rain, corrections of the targets;
4. memory of the initial state in 2015-2017, shared by all scenarios;
5. first-order correction for the ratio in the score, which is not linear in the prediction.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from climx_emulator import gpu_idx as GI
from climx_emulator import gpu_shift as GS
from climx_emulator.config import ROOT
from climx_emulator.data import Period
from climx_emulator.gpu_opt_c2 import PR_ORDER, T_ORDER
from climx_emulator.training import Training

T_ROWS = [GI.INDEX_ORDER.index(n) for n in T_ORDER]
P_ROWS = [GI.INDEX_ORDER.index(n) for n in PR_ORDER]
GSL = GI.INDEX_ORDER.index("GSL")
SEASONS = [(11, 0, 1), (2, 3, 4), (5, 6, 7), (8, 9, 10)]
SEASONAL_VARIABLE = {"FD": "tasmin", "ID": "tasmax", "TNn": "tasmin", "CSDI": "tasmin", "TXx": "tasmax", "GSL": "tas"}
MEMORY_DECAY = (1.0, 0.5, 0.25)  # 2015, 2016, 2017

IndexFunction = Callable[[torch.Tensor], torch.Tensor]  # warming levels (years,) -> (years, 15, cells)


@dataclass
class Maps:
    """Optional per-cell inputs of one block; None on the reduced grid."""

    rain_analogue: torch.Tensor | None = None  # (86, 6, cells), NaN over sea
    rain_change: torch.Tensor | None = None  # (86, 6, cells), added to the rain targets
    temperature_change: torch.Tensor | None = None  # (86, 8, cells)
    regime: torch.Tensor | None = None  # (cells,), share of the wider quantile smoothing
    temperature_quantiles: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None  # TabICL, donor years and grid of G
    rain_quantiles: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass
class Targets:
    temperature: torch.Tensor  # (years, 8, cells), order T_ORDER
    growing_season: torch.Tensor  # (years, cells)
    rain: torch.Tensor  # (years, 6, cells), order PR_ORDER
    sigma_temperature: torch.Tensor  # (8, cells), residual standard deviation of the training years
    sigma_rain: torch.Tensor  # (6, cells)
    saturation: torch.Tensor  # (15, cells), share of the projected training years at 365 days
    positive_count: torch.Tensor  # (2, cells), mean of FD and SU over the training years where they are not zero


def local_linear_weights(g: torch.Tensor, query: torch.Tensor, bandwidth: float) -> torch.Tensor:
    """Weights (queries, years) of a local linear regression on G with a Gaussian kernel."""
    distance = g[None, :] - query[:, None]
    w = torch.exp(-0.5 * (distance / bandwidth) ** 2)
    s0, s1, s2 = w.sum(1, keepdim=True), (w * distance).sum(1, keepdim=True), (w * distance**2).sum(1, keepdim=True)
    return w * (s2 - distance * s1) / (s0 * s2 - s1**2).clamp(min=1e-12)


class SeasonalFit:
    """Index from the four seasonal means, themselves quadratic in G; per cell, ridge regression on the projected years."""

    def __init__(self, warming: torch.Tensor, monthly: torch.Tensor, index: torch.Tensor):
        self.centre = warming.mean()
        basis = self._basis(warming)
        means = torch.stack([monthly[:, list(months)].mean(1) for months in SEASONS], 2)  # (years, cells, 4)
        self.coef = torch.einsum("kn,ncs->kcs", torch.linalg.pinv(basis), means)
        spread = ((means - torch.einsum("nk,kcs->ncs", basis, self.coef)) ** 2).mean(0)
        self.mean, self.sd = means.mean(0), means.std(0) + 1e-9
        self.spread = spread / self.sd**2
        z = (means - self.mean) / self.sd
        a = torch.cat([torch.ones_like(z[..., :1]), z, z**2], 2).permute(1, 0, 2)  # (cells, years, 9)
        ridge = torch.eye(9, dtype=a.dtype, device=a.device) * 1e-3 * a.shape[1]
        ridge[0, 0] = 0
        gram, moment = torch.einsum("cnp,cnq->cpq", a, a), torch.einsum("cnp,cn->cp", a, index.T)
        self.beta = torch.linalg.solve(gram + ridge, moment[..., None])[..., 0]

    def _basis(self, g: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.ones_like(g), g - self.centre, (g - self.centre) ** 2], 1)

    def __call__(self, warming: torch.Tensor) -> torch.Tensor:
        z = (torch.einsum("tk,kcs->tcs", self._basis(warming.to(torch.float64)), self.coef) - self.mean) / self.sd
        a = torch.cat([torch.ones_like(z[..., :1]), z, z**2 + self.spread[None]], 2)  # expected square, not square of the mean
        return torch.einsum("tcp,cp->tc", a, self.beta).float()


class ForcedResponse:
    """Regressions of the indices on G over the projected training years (rain: all years, quadratic)."""

    def __init__(self, training: Training, stacked: list[str], bandwidth: float):
        self.bandwidth = bandwidth
        self.shape = training.indices.shape[1:]
        projected = training.projection_rows()
        self.warming = training.warming[projected].to(torch.float64)
        self.values = training.indices[projected].reshape(len(self.warming), -1).to(torch.float64)
        self.all_years = GI.fit_quadratic(training.warming, training.indices.reshape(len(training.warming), -1))
        self.seasonal = {}
        for name in stacked:
            k = GI.INDEX_ORDER.index(name)
            monthly = training.monthly[SEASONAL_VARIABLE[name]][projected].to(torch.float64)
            self.seasonal[k] = SeasonalFit(self.warming, monthly, training.indices[projected][:, k].to(torch.float64))

    def quadratic(self, warming: torch.Tensor) -> torch.Tensor:
        return GI.predict_quadratic(self.all_years, warming).reshape(len(warming), *self.shape)

    def local_linear(self, warming: torch.Tensor, bandwidth: float) -> torch.Tensor:
        weights = local_linear_weights(self.warming, warming.to(torch.float64), bandwidth)
        return (weights @ self.values).reshape(len(warming), *self.shape).float()

    def _stack(self, warming: torch.Tensor, k: int, narrow: torch.Tensor) -> torch.Tensor:
        """Mean of three estimates: narrow and wide local regressions, and the seasonal fit."""
        return (narrow + self.local_linear(warming, 1.0)[:, k] + self.seasonal[k](warming)) / 3.0

    def temperature(self, warming: torch.Tensor) -> torch.Tensor:
        """(years, 8, cells)"""
        local = self.local_linear(warming, self.bandwidth)
        out = local[:, T_ROWS].clone()
        for j, k in enumerate(T_ROWS):
            if k in self.seasonal:
                out[:, j] = self._stack(warming, k, local[:, k])
        return out

    def growing_season(self, warming: torch.Tensor) -> torch.Tensor:
        return self._stack(warming, GSL, self.local_linear(warming, 0.5)[:, GSL])


def _names(text: str) -> list[str]:
    return [x for x in text.split(",") if x]


def _weights(text: str) -> dict[str, float]:
    """ "SU:1,TXx:0.5" -> {"SU": 1.0, "TXx": 0.5}"""
    return {name: float(value) for name, value in (item.split(":") for item in _names(text))}


def _joined(training: Training, historical_from: int | None) -> dict[str, torch.Tensor]:
    """Donor years laid end to end: the projected training years, then the historical years from `historical_from` on."""
    runs = list(training.projections.values())
    offsets = np.cumsum([0] + [len(s.years) for s in runs])
    donors = {
        "year_index": torch.cat([s.year_index + int(o) for s, o in zip(runs, offsets[:-1], strict=True)]),
        "month": torch.cat([s.month for s in runs]),
        "doy": torch.cat([s.doy for s in runs]),
        "warming": torch.cat([s.warming for s in runs]),
    }
    if historical_from is not None:
        h = training.scenarios["historical"]
        first = int(np.searchsorted(h.years, historical_from))
        days = h.year >= historical_from
        donors["year_index"] = torch.cat([donors["year_index"], h.year_index[days] - first + int(offsets[-1])])
        donors["month"] = torch.cat([donors["month"], h.month[days]])
        donors["doy"] = torch.cat([donors["doy"], h.doy[days]])
        donors["warming"] = torch.cat([donors["warming"], h.warming[first:]])
    return donors


def load_tabicl(folder: str, block: int, names: list[str], donors: torch.Tensor, grid: torch.Tensor) -> dict:
    """TabICL quantiles of one block, made beforehand for the same donor years and the same grid of G."""
    with np.load(ROOT / folder / f"blk_{block:02d}.npz") as f:
        for key, expected in (("g_d", donors), ("g_grid", grid)):
            if not np.allclose(f[key], expected.cpu().numpy(), atol=1e-5):
                raise ValueError(f"{folder}: block {block} was made for other donor years or another grid of G ({key})")
        return {
            v: tuple(torch.as_tensor(f[f"{part}_{v}"], device=grid.device, dtype=torch.float32) for part in ("Qd", "Qg"))
            for v in names
        }


def transported_targets(
    training: Training, target: Period, block: int, opt: argparse.Namespace, maps: Maps, log: bool
) -> IndexFunction:
    """Indices of training years moved to a given G, as a function of G.

    Donors are the projected training years. Two groups of indices also use the historical years since `shift_hist`, which reduces the
    bias of the cold tail at low warming: `shift_hist_idx` entirely, `shift_hist_tab_idx` for the part that does not come from TabICL.
    """
    runs = training.projections.values()
    fields = {v: torch.cat([s.fields[v] for s in runs], 0) for v in GI.VARS}
    donors = _joined(training, None)
    lowest = float(donors["warming"].min())
    ramp = tuple(lowest + float(x) for x in opt.shift_qh_ramp.split(","))

    def grid(levels: torch.Tensor) -> torch.Tensor:
        reached = torch.cat([levels, target.warming])
        return torch.linspace(float(reached.min()), float(reached.max()), opt.shift_grid, device=levels.device)

    def transport(x: dict[str, torch.Tensor], d: dict[str, torch.Tensor], **options) -> GS.ShiftTarget:
        calendar = (d["year_index"], d["month"], d["doy"], d["warming"])
        return GS.ShiftTarget(
            x,
            *calendar,
            training.thresholds.indices,
            grid(d["warming"]),
            qdm_idx=set(_names(opt.shift_qdm_idx)),
            qh=opt.shift_qh,
            qh_hi=opt.shift_qh_hi,
            qh_g=ramp,
            qh2=opt.shift_qh2,
            qmix=maps.regime,
            **options,
        )

    g = donors["warming"]
    if opt.shift_tab_dir:
        maps.temperature_quantiles = load_tabicl(opt.shift_tab_dir, block, ["tas", "tasmax", "tasmin"], g, grid(g))
    if opt.shift_tab_pr_dir:
        maps.rain_quantiles = load_tabicl(opt.shift_tab_pr_dir, block, ["pr"], g, grid(g))["pr"]
    main = transport(
        fields,
        donors,
        pr_scale=True,
        pr_kant=True,
        qtab=maps.temperature_quantiles,
        qtab_w=opt.shift_tab_w,
        qtab_idx=set(_names(opt.shift_tab_idx)),
        qtab_pr=maps.rain_quantiles,
        qtab_pr_w=opt.shift_tab_pr_w,
        log=log,
    )
    torch.cuda.empty_cache()
    without_tabicl = transport(fields, donors)
    torch.cuda.empty_cache()
    historical = training.scenarios["historical"]
    recent = historical.year >= opt.shift_hist
    longer = {v: torch.cat([fields.pop(v), historical.fields[v][recent]], 0) for v in GI.VARS}
    with_history = transport(longer, _joined(training, opt.shift_hist), log=log)
    replaced = [GI.INDEX_ORDER.index(n) for n in _names(opt.shift_hist_idx)]
    adjusted = [GI.INDEX_ORDER.index(n) for n in _names(opt.shift_hist_tab_idx)]
    if not set(replaced + adjusted) <= set(T_ROWS + [GSL]) or set(replaced) & set(adjusted):
        raise ValueError("shift_hist_idx and shift_hist_tab_idx: temperature indices only, without overlap")

    def combined(warming: torch.Tensor) -> torch.Tensor:
        out, recent_donors = main(warming).clone(), with_history(warming)
        out[:, replaced] = recent_donors[:, replaced]
        change = recent_donors[:, adjusted] - without_tabicl(warming)[:, adjusted]
        out[:, adjusted] = out[:, adjusted] + float(opt.shift_tab_w) * change
        return out

    return combined


def _transport_weights(
    names: list[str], opt: argparse.Namespace, regime: torch.Tensor | None, device: torch.device
) -> torch.Tensor:
    """Share of the transported target, (1, indices, 1), or (1, indices, cells) with a map of regimes."""
    usual, by_regime = _weights(opt.tgt_shift_w), _weights(opt.tgt_shift_w_reg)
    w = torch.tensor([usual.get(n, 0.0) for n in names], device=device)[:, None]
    if regime is not None:
        other = torch.tensor([by_regime.get(n, usual.get(n, 0.0)) for n in names], device=device)[:, None]
        w = w + (regime > 0).float()[None, :] * (other - w)
    return w[None]


def residual_moments(
    query: torch.Tensor, g: torch.Tensor, residuals: torch.Tensor, bandwidth: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance and third central moment of training residuals around each queried G, (queries, 15, cells)."""
    w = torch.exp(-0.5 * ((g[None, :] - query[:, None]) / bandwidth) ** 2)
    w = w / w.sum(1, keepdim=True)
    m1, m2, m3 = (torch.einsum("tn,nkc->tkc", w, residuals**p) for p in (1, 2, 3))
    return (m2 - m1**2).clamp(min=0.0), m3 - 3 * m1 * m2 + 2 * m1**3


def correct_for_score(
    target: torch.Tensor,
    variance: torch.Tensor,
    third: torch.Tensor,
    strength: float,
    shrink: float,
    low: torch.Tensor,
    high: torch.Tensor,
) -> torch.Tensor:
    """First-order optimum of the expected score. Its denominator, the variance of the truth over the years, is itself random: a skewed
    index (third moment) and a noisy trend (variance) both move the best prediction away from the expected value."""
    centre = target.mean(0, keepdim=True)
    total = ((target - centre) ** 2).sum(0, keepdim=True) + variance.sum(0, keepdim=True)
    varies = total > 1e-6
    total = torch.where(varies, total, torch.ones_like(total))
    step = (2 * (target - centre) * variance) * (shrink / strength) + third
    return torch.minimum(torch.maximum(target - strength * varies.float() * step / total, low), high)


def _bounds(names: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Lowest and highest possible value of each index, (1, indices, 1)."""
    days = {"FD", "SU", "ID", "TR", "GSL", "WSDI", "CSDI", "CDD", "CWD", "R10mm"}
    low = [-1e9 if n in ("TXx", "TNn") else 0.0 for n in names]
    high = [365.0 if n in days else 1e9 for n in names]
    return tuple(torch.tensor(x, device=device)[None, :, None] for x in (low, high))


def build_targets(
    training: Training, target: Period, sigma: torch.Tensor, block: int, opt: argparse.Namespace, maps: Maps, log: bool
) -> Targets:
    device = training.warming.device
    response = ForcedResponse(training, _names(opt.tgt_stack), opt.tgt_local)
    transported = transported_targets(training, target, block, opt, maps, log)
    weight = {names[0]: _transport_weights(names, opt, maps.regime, device) for names in (T_ORDER, ["GSL"])}

    def temperature(warming: torch.Tensor) -> torch.Tensor:
        w = weight[T_ORDER[0]]
        return (1.0 - w) * response.temperature(warming) + w * transported(warming)[:, T_ROWS]

    def growing_season(warming: torch.Tensor) -> torch.Tensor:
        w = weight["GSL"][0]
        return (1.0 - w) * response.growing_season(warming) + w * transported(warming)[:, GSL]

    rain = response.quadratic(target.warming).float()[:, P_ROWS]
    if maps.rain_analogue is not None:
        mixed = (1.0 - opt.pr_shrink_lam) * rain + opt.pr_shrink_lam * maps.rain_analogue
        rain = torch.where(torch.isfinite(maps.rain_analogue), mixed, rain)
    rain = (1.0 - opt.shift_pr) * rain + opt.shift_pr * transported(target.warming)[:, P_ROWS]

    # initial state: what the training scenarios have in common in their first three years, beyond the forced response
    first = [
        torch.arange(training.rows(name).start, training.rows(name).start + 3, device=device) for name in training.projections
    ]
    decay = (opt.ic_mem * torch.tensor(MEMORY_DECAY, device=device))[:, None, None]
    remembered = torch.tensor([float(n in _names(opt.ic_idx)) for n in T_ORDER], device=device)[None, :, None]
    common = torch.stack([training.indices[r][:, T_ROWS].float() - temperature(training.warming[r]) for r in first]).mean(0)
    common_season = torch.stack(
        [training.indices[r][:, GSL].float() - growing_season(training.warming[r]) for r in first]
    ).mean(0)
    warm, season = temperature(target.warming).clone(), growing_season(target.warming).clone()
    warm[:3] += common * decay * remembered
    season[:3] += common_season * decay[:, 0] * float("GSL" in _names(opt.ic_idx))

    t_low, t_high = _bounds(T_ORDER, device)
    p_low, p_high = _bounds(PR_ORDER, device)
    if maps.rain_change is not None:
        rain = torch.minimum(torch.clamp(rain + maps.rain_change, min=0.0), p_high)
    if maps.temperature_change is not None:
        warm = torch.minimum(torch.maximum(warm + maps.temperature_change, t_low), t_high)

    query, h = target.warming.to(torch.float64), opt.tgt_local
    projected = training.projection_rows()
    left = training.indices[projected].to(torch.float64) - response.local_linear(response.warming, h).to(torch.float64)
    variance, third = residual_moments(query, response.warming, left, h)
    left_rain = training.indices.to(torch.float64) - response.quadratic(training.warming).to(torch.float64)
    rain_variance, rain_third = residual_moments(query, training.warming.to(torch.float64), left_rain, h)
    force = {"strength": opt.ns_skew, "shrink": opt.ns_shrink_lam}
    warm = correct_for_score(warm, variance[:, T_ROWS].float(), third[:, T_ROWS].float(), low=t_low, high=t_high, **force)
    rain = correct_for_score(
        rain, rain_variance[:, P_ROWS].float(), rain_third[:, P_ROWS].float(), low=p_low, high=p_high, **force
    )
    g_low, g_high = _bounds(["GSL"], device)
    season = correct_for_score(
        season[:, None], variance[:, [GSL]].float(), third[:, [GSL]].float(), low=g_low, high=g_high, **force
    )[:, 0]

    full_years = training.indices[training.projection_rows(skip_last=1)]
    counts = full_years[:, [GI.INDEX_ORDER.index("FD"), GI.INDEX_ORDER.index("SU")]].float()
    positive = (counts > 0.5).float()
    mean_count = (counts * positive).sum(0) / positive.sum(0).clamp(min=1.0)
    return Targets(
        temperature=warm,
        growing_season=season,
        rain=rain,
        sigma_temperature=sigma[T_ROWS].float(),
        sigma_rain=sigma[P_ROWS].float(),
        saturation=(full_years >= 364.999).float().mean(0),
        positive_count=torch.where(positive.sum(0) > 0, mean_count, torch.ones_like(mean_count)).clamp(min=1.0),
    )
