"""Target value of each index, year and cell of the scenario to predict.

The score rewards the expected value of an index, not one realistic draw. The target is built in this order:

1. forced response: regressions of the training indices on the warming level G;
2. mixture with the transported targets: indices recomputed on training years moved to the same G (transport);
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

from climx_emulator import indices as I
from climx_emulator import transport as T
from climx_emulator.config import ROOT
from climx_emulator.data import Period
from climx_emulator.indices import GSL, PR_ORDER, PR_ROWS, T_ORDER, T_ROWS
from climx_emulator.training import Training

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
    regime: torch.Tensor | None = None  # (cells,), share of the quantiles smoothed with the constant bandwidth


@dataclass
class Targets:
    temperature: torch.Tensor  # (years, 8, cells), order T_ORDER
    growing_season: torch.Tensor  # (years, cells)
    rain: torch.Tensor  # (years, 6, cells), order PR_ORDER
    sigma_temperature: torch.Tensor  # (8, cells), residual standard deviation of the training years
    sigma_rain: torch.Tensor  # (6, cells)
    saturation: torch.Tensor  # (15, cells), share of the projected training years at 365 days
    positive_count: torch.Tensor  # (2, cells), mean of FD and SU over the training years where they are not zero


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
        self.all_years = I.fit_quadratic(training.warming, training.indices.reshape(len(training.warming), -1))
        self.seasonal = {}
        for name in stacked:
            k = I.INDEX_ORDER.index(name)
            monthly = training.monthly[SEASONAL_VARIABLE[name]][projected].to(torch.float64)
            self.seasonal[k] = SeasonalFit(self.warming, monthly, training.indices[projected][:, k].to(torch.float64))

    def quadratic(self, warming: torch.Tensor) -> torch.Tensor:
        return I.predict_quadratic(self.all_years, warming).reshape(len(warming), *self.shape)

    def local_linear(self, warming: torch.Tensor, bandwidth: float) -> torch.Tensor:
        weights = T.local_linear_weights(self.warming, warming, bandwidth)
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


def donors_from(training: Training, historical_from: int | None = None) -> T.Donors:
    """The projected training years laid end to end, then the historical years from `historical_from` on if it is given."""
    runs = list(training.projections.values())
    offsets = np.cumsum([0] + [len(s.years) for s in runs])
    year_index = [s.year_index + int(o) for s, o in zip(runs, offsets[:-1], strict=True)]
    parts = [(s.fields, slice(None), s.month, s.doy, s.warming) for s in runs]
    if historical_from is not None:
        h = training.scenarios["historical"]
        days, first = h.year >= historical_from, int(np.searchsorted(h.years, historical_from))
        year_index.append(h.year_index[days] - first + int(offsets[-1]))
        parts.append((h.fields, days, h.month[days], h.doy[days], h.warming[first:]))
    fields, days, month, doy, warming = zip(*parts, strict=True)
    joined = {v: torch.cat([f[v][d] for f, d in zip(fields, days, strict=True)], 0) for v in I.VARIABLES}
    return T.Donors(joined, torch.cat(year_index), torch.cat(month), torch.cat(doy), torch.cat(warming))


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


def transported_targets(training: Training, target: Period, block: int, opt: argparse.Namespace, maps: Maps) -> IndexFunction:
    """Indices of training years moved to a given G, as a function of G.

    Donors are the projected training years. Two groups of temperature indices also use the historical years since
    `history_from`, which reduces the bias of the cold tail at low warming: `history_indices` entirely,
    `history_indices_partial` for the part that does not come from TabICL. Without TabICL quantiles this part keeps the same
    weight."""
    device = target.warming.device
    indices_of = training.thresholds.indices
    donors = donors_from(training)
    start, end = (float(donors.warming.min()) + float(x) for x in opt.quantile_ramp.split(","))
    bandwidth = T.ramp(opt.quantile_bandwidth, opt.quantile_bandwidth_high, start, end)

    def grid_for(d: T.Donors) -> torch.Tensor:
        reached = torch.cat([d.warming, target.warming])
        return torch.linspace(float(reached.min()), float(reached.max()), opt.grid, device=device)

    def temperature(d: T.Donors, **tabicl) -> T.OnGrid:
        grid = grid_for(d)
        return T.OnGrid(
            grid, T.temperature_targets(d, grid, indices_of, bandwidth, opt.quantile_bandwidth_regime, maps.regime, **tabicl)
        )

    grid = grid_for(donors)
    quantiles = rain_quantiles = None
    if opt.tabicl_temperature:
        quantiles = load_tabicl(opt.tabicl_temperature, block, list(T.TEMPERATURE), donors.warming, grid)
    if opt.tabicl_rain:
        rain_quantiles = load_tabicl(opt.tabicl_rain, block, ["pr"], donors.warming, grid)["pr"]
    weight = torch.tensor([opt.tabicl_weight * (n in _names(opt.tabicl_indices)) for n in I.INDEX_ORDER], device=device)[
        None, :, None
    ]
    main = temperature(donors, tabicl=quantiles, tabicl_weight=weight)
    rain = T.OnGrid(grid, T.rain_targets(donors, grid, indices_of, bandwidth, rain_quantiles, opt.tabicl_weight_rain))
    without_tabicl = temperature(donors) if quantiles is not None else main
    del donors, quantiles, rain_quantiles
    with_history = temperature(donors_from(training, opt.history_from))
    replaced = [I.INDEX_ORDER.index(n) for n in _names(opt.history_indices)]
    adjusted = [I.INDEX_ORDER.index(n) for n in _names(opt.history_indices_partial)]
    if not set(replaced + adjusted) <= set(T_ROWS + [GSL]) or set(replaced) & set(adjusted):
        raise ValueError("history_indices and history_indices_partial: temperature indices only, without overlap")

    def combined(warming: torch.Tensor) -> torch.Tensor:
        out, recent_donors = main(warming).clone(), with_history(warming)
        out[:, replaced] = recent_donors[:, replaced]
        change = recent_donors[:, adjusted] - without_tabicl(warming)[:, adjusted]
        out[:, adjusted] = out[:, adjusted] + (1.0 - float(opt.tabicl_weight)) * change
        out[:, PR_ROWS] = rain(warming)
        return out

    return combined


def _transport_weights(
    names: list[str], opt: argparse.Namespace, regime: torch.Tensor | None, device: torch.device
) -> torch.Tensor:
    """Share of the transported target, (1, indices, 1), or (1, indices, cells) with a map of regimes."""
    usual, by_regime = _weights(opt.transport_weights), _weights(opt.transport_weights_regime)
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
    """Move the expected value towards the prediction with the best expected score.

    The denominator of the score, the variance of the truth over the years, is itself random: a skewed index (third moment)
    and a noisy trend (variance) both move the best prediction away from the expected value. strength = shrink = 1 is the
    first-order optimum; the recipe uses 2 and 0.5, chosen on held-out scenarios."""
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


class Response:
    """Expected temperature indices at a given G: regressions mixed with the transported training years."""

    def __init__(self, forced: ForcedResponse, transported: IndexFunction, opt: argparse.Namespace, maps: Maps):
        device = forced.warming.device
        self.forced, self.transported = forced, transported
        self.weight = _transport_weights(T_ORDER, opt, maps.regime, device)
        self.season_weight = _transport_weights(["GSL"], opt, maps.regime, device)[0]

    def temperature(self, warming: torch.Tensor) -> torch.Tensor:
        w = self.weight
        return (1.0 - w) * self.forced.temperature(warming) + w * self.transported(warming)[:, T_ROWS]

    def growing_season(self, warming: torch.Tensor) -> torch.Tensor:
        w = self.season_weight
        return (1.0 - w) * self.forced.growing_season(warming) + w * self.transported(warming)[:, GSL]


def rain_target(response: Response, warming: torch.Tensor, opt: argparse.Namespace, maps: Maps) -> torch.Tensor:
    """(years, 6, cells)"""
    rain = response.forced.quadratic(warming).float()[:, PR_ROWS]
    if maps.rain_analogue is not None:
        mixed = (1.0 - opt.rain_analogues_weight) * rain + opt.rain_analogues_weight * maps.rain_analogue
        rain = torch.where(torch.isfinite(maps.rain_analogue), mixed, rain)
    return (1.0 - opt.transport_weight_rain) * rain + opt.transport_weight_rain * response.transported(warming)[:, PR_ROWS]


def initial_state(training: Training, response: Response, opt: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor]:
    """What the training scenarios have in common in 2015-2017 beyond the expected indices: (3, 8, cells) and (3, cells).

    All scenarios continue the same historical run, so their first years share its internal variability."""
    device = training.warming.device
    names = _names(opt.memory_indices)
    warm, season = [], []
    for name in training.projections:
        start = training.rows(name).start
        rows = torch.arange(start, start + len(MEMORY_DECAY), device=device)
        warm.append(training.indices[rows][:, T_ROWS].float() - response.temperature(training.warming[rows]))
        season.append(training.indices[rows][:, GSL].float() - response.growing_season(training.warming[rows]))
    decay = (opt.memory * torch.tensor(MEMORY_DECAY, device=device))[:, None, None]
    concerned = torch.tensor([float(n in names) for n in T_ORDER], device=device)[None, :, None]
    return torch.stack(warm).mean(0) * decay * concerned, torch.stack(season).mean(0) * decay[:, 0] * float("GSL" in names)


def occurrence(training: Training) -> tuple[torch.Tensor, torch.Tensor]:
    """Over the full projected years: share at 365 days, (15, cells), and mean of FD and SU where not zero, (2, cells)."""
    years = training.indices[training.projection_rows(skip_last=1)]
    counts = years[:, [I.INDEX_ORDER.index("FD"), I.INDEX_ORDER.index("SU")]].float()
    positive = (counts > 0.5).float()
    mean = (counts * positive).sum(0) / positive.sum(0).clamp(min=1.0)
    mean = torch.where(positive.sum(0) > 0, mean, torch.ones_like(mean)).clamp(min=1.0)
    return (years >= 364.999).float().mean(0), mean


def build_targets(
    training: Training, target: Period, sigma: torch.Tensor, block: int, opt: argparse.Namespace, maps: Maps
) -> Targets:
    """sigma: residual standard deviation of the training years around their quadratic fit, (15, cells)."""
    device = training.warming.device
    forced = ForcedResponse(training, _names(opt.averaged), opt.bandwidth)
    response = Response(forced, transported_targets(training, target, block, opt, maps), opt, maps)
    t_low, t_high = _bounds(T_ORDER, device)
    g_low, g_high = _bounds(["GSL"], device)
    p_low, p_high = _bounds(PR_ORDER, device)

    warm, season = response.temperature(target.warming).clone(), response.growing_season(target.warming).clone()
    rain = rain_target(response, target.warming, opt, maps)
    shared_warm, shared_season = initial_state(training, response, opt)
    warm[: len(shared_warm)] += shared_warm
    season[: len(shared_season)] += shared_season
    if maps.rain_change is not None:
        rain = torch.minimum(torch.clamp(rain + maps.rain_change, min=0.0), p_high)
    if maps.temperature_change is not None:
        warm = torch.minimum(torch.maximum(warm + maps.temperature_change, t_low), t_high)

    # correction for the score, from the residuals of the training years around the forced response
    query, h = target.warming.to(torch.float64), opt.bandwidth
    left = training.indices[training.projection_rows()].to(torch.float64) - forced.local_linear(forced.warming, h)
    variance, third = (m.float() for m in residual_moments(query, forced.warming, left, h))
    left = training.indices.to(torch.float64) - forced.quadratic(training.warming)
    rain_variance, rain_third = (m.float() for m in residual_moments(query, training.warming.to(torch.float64), left, h))
    force = {"strength": opt.score_correction, "shrink": opt.score_shrinkage}
    warm = correct_for_score(warm, variance[:, T_ROWS], third[:, T_ROWS], low=t_low, high=t_high, **force)
    season = correct_for_score(season[:, None], variance[:, [GSL]], third[:, [GSL]], low=g_low, high=g_high, **force)
    rain = correct_for_score(rain, rain_variance[:, PR_ROWS], rain_third[:, PR_ROWS], low=p_low, high=p_high, **force)

    full_share, positive_count = occurrence(training)
    return Targets(
        temperature=warm,
        growing_season=season[:, 0],
        rain=rain,
        sigma_temperature=sigma[T_ROWS].float(),
        sigma_rain=sigma[PR_ROWS].float(),
        saturation=full_share,
        positive_count=positive_count,
    )
