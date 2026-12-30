"""Indices of training years moved to another warming level G by transport of their daily distributions.

For each month and cell, a day keeps its rank in the distribution expected at the G of its own year and takes the value
of the same rank in the distribution expected at the new G. The indices are computed on every moved year, then averaged.
This is done on a grid of G and interpolated in between.

Expected distributions are monthly quantiles smoothed over the years by local linear regression on G. They can be mixed with
quantiles predicted by a fine-tuned TabICL model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from climx_emulator import indices as I
from climx_emulator import quantile_mapping as Q

TEMPERATURE = ("tas", "tasmax", "tasmin")
RAIN_ROWS = I.PR_ROWS
RAIN_LEVELS = [0.0025, 0.005] + [round(0.01 * k, 2) for k in range(1, 100)] + [0.995, 0.9975]
MONTH_START = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]

Fields = dict[str, torch.Tensor]
Bandwidth = float | Callable[[torch.Tensor], torch.Tensor]


@dataclass
class Donors:
    """Training years laid end to end."""

    fields: Fields  # variable -> (days, cells)
    year_index: torch.Tensor  # 0 to number of donor years - 1
    month: torch.Tensor
    doy: torch.Tensor
    warming: torch.Tensor  # G of each donor year

    def __post_init__(self):
        self.days = [(self.year_index == y).nonzero(as_tuple=True)[0] for y in range(len(self.warming))]


@dataclass
class Quantiles:
    """Expected monthly quantiles, (years or grid points, 12, levels, cells)."""

    donors: torch.Tensor  # at the G of each donor year
    grid: torch.Tensor  # at each G of the grid

    def filled(self, donors: torch.Tensor, grid: torch.Tensor, floor: float | None = None) -> Quantiles:
        """Quantiles given elsewhere, with these ones where they are missing (NaN over sea)."""

        def merge(given: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
            clean = torch.nan_to_num(given)
            clean = clean if floor is None else clean.clamp(min=floor)
            return torch.where(torch.isnan(given), own, torch.cummax(clean, dim=2).values)

        return Quantiles(merge(donors, self.donors), merge(grid, self.grid))


def local_linear_weights(g: torch.Tensor, query: torch.Tensor, bandwidth: Bandwidth) -> torch.Tensor:
    """Weights (queries, years) of a local linear regression on G with a Gaussian kernel, in float64."""
    g, query = g.to(torch.float64), query.to(torch.float64)
    h = bandwidth(query).to(torch.float64)[:, None] if callable(bandwidth) else bandwidth
    distance = g[None, :] - query[:, None]
    w = torch.exp(-0.5 * (distance / h) ** 2)
    s0, s1, s2 = w.sum(1, keepdim=True), (w * distance).sum(1, keepdim=True), (w * distance**2).sum(1, keepdim=True)
    return w * (s2 - distance * s1) / (s0 * s2 - s1**2).clamp(min=1e-12)


def ramp(low: float, high: float, start: float, end: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bandwidth equal to `low` below G = start, to `high` above G = end, linear in between."""
    return lambda g: low + (high - low) * ((g.to(torch.float64) - start) / (end - start)).clamp(0.0, 1.0)


def smooth(
    per_year: torch.Tensor, g: torch.Tensor, grid: torch.Tensor, bandwidth: Bandwidth, floor: float | None = None
) -> Quantiles:
    """Regress the quantiles of each donor year on G. A running maximum over the levels keeps them in order."""

    def at(query: torch.Tensor) -> torch.Tensor:
        q = torch.einsum("qn,nmlc->qmlc", local_linear_weights(g, query, bandwidth).float(), per_year)
        return torch.cummax(q if floor is None else q.clamp(min=floor), dim=2).values

    return Quantiles(at(g), at(grid))


def move_temperature(donors: Donors, quantiles: dict[str, Quantiles], n_grid: int, indices: Callable) -> torch.Tensor:
    """Mean indices of the donor years moved to each G of the grid, (grid, 15, cells). Rain is not moved: ignore its indices."""
    out = []
    for i in range(n_grid):
        fields = {v: donors.fields[v].clone() for v in TEMPERATURE} | {"pr": donors.fields["pr"]}
        for y, days in enumerate(donors.days):
            month = donors.month[days]
            for v in TEMPERATURE:
                own, new = quantiles[v].donors[y][month], quantiles[v].grid[i][month]
                fields[v][days] = Q.map_days(donors.fields[v][days], own, new)
        out.append(indices(fields, donors.year_index, donors.doy).mean(0))
    return torch.stack(out)


def temperature_targets(
    donors: Donors,
    grid: torch.Tensor,
    indices: Callable,
    bandwidth: Bandwidth,
    wide: float,
    regime: torch.Tensor | None = None,
    tabicl: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    tabicl_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """(grid, 15, cells); only the temperature indices are meaningful.

    regime: weight, per cell, of quantiles smoothed with the constant bandwidth `wide`. tabicl_weight: weight of the TabICL
    quantiles, per index."""
    n = len(donors.warming)
    per_year = {v: Q.monthly_quantiles(donors.fields[v], donors.year_index, donors.month, donors.doy, n) for v in TEMPERATURE}
    usual = {v: smooth(per_year[v], donors.warming, grid, bandwidth) for v in TEMPERATURE}
    out = move_temperature(donors, usual, len(grid), indices)
    if regime is not None and bool((regime > 0).any()):
        wider = {v: smooth(per_year[v], donors.warming, grid, wide) for v in TEMPERATURE}
        out = out + regime[None, None, :] * (move_temperature(donors, wider, len(grid), indices) - out)
    if tabicl is not None:
        mixed = {v: usual[v].filled(*tabicl[v]) for v in TEMPERATURE}
        out = (1 - tabicl_weight) * out + tabicl_weight * move_temperature(donors, mixed, len(grid), indices)
    return out


# --- rain ---------------------------------------------------------------------------------------------------------------------


def rain_quantiles(donors: Donors, levels: torch.Tensor) -> torch.Tensor:
    """Empirical quantiles of each (donor year, month), (years, 12, levels, cells)."""
    x = donors.fields["pr"].double()
    n, n_cells = len(donors.warming), x.shape[1]
    out = torch.empty((n, 12, len(levels), n_cells), device=x.device, dtype=torch.float32)
    for m in range(12):
        in_month = donors.month == m
        position = (donors.doy[in_month] - MONTH_START[m]).clamp(0, 30)
        days = torch.full((n, 31, n_cells), float("nan"), device=x.device, dtype=torch.float64)
        days[donors.year_index[in_month], position] = x[in_month]
        ordered, _ = torch.sort(days, 1)  # missing days come last
        count = (~torch.isnan(days)).sum(1).double()
        rank = levels[None, :, None] * (count[:, None, :] - 1)
        low = rank.floor().long()
        high = torch.minimum(low + 1, (count[:, None, :] - 1).long())
        part = rank - low
        out[:, m] = (torch.gather(ordered, 1, low) * (1 - part) + torch.gather(ordered, 1, high) * part).float()
    return out


def _days_since_rain(wet: torch.Tensor, year_index: torch.Tensor) -> torch.Tensor:
    """Days since the last wet day of the same year; large when there was none."""
    none_yet = torch.full((wet.shape[1],), 1e4, dtype=torch.float64)
    out = torch.empty(wet.shape, dtype=torch.float64)
    years, current = year_index.tolist(), none_yet
    for t in range(len(wet)):
        if t == 0 or years[t] != years[t - 1]:
            current = none_yet
        current = torch.where(wet[t], torch.zeros_like(current), current + 1)
        out[t] = current
    return out


def dry_day_rank(rain: torch.Tensor, year_index: torch.Tensor, month: torch.Tensor, n_years: int) -> torch.Tensor:
    """Rank in (0, 1) of each dry day among the dry days of its month: the closest to a wet day comes last.

    All dry days have the same value, so their rank has to be chosen. This choice makes rain appear next to existing wet
    days when the number of wet days grows. Computed on CPU, where memory is not short."""
    device = rain.device
    rain, year_index, month = rain.cpu(), year_index.cpu(), month.cpu()
    n_days, n_cells = rain.shape
    wet = rain > 0
    backward = _days_since_rain(wet.flip(0), year_index.flip(0)).flip(0)
    distance = torch.minimum(_days_since_rain(wet, year_index), backward)
    dry = ~wet
    group = (year_index * 12 + month)[:, None].expand(n_days, n_cells)
    key = group.double() * 1e6 + torch.where(dry, -distance, torch.full_like(rain, 1e5))
    order = torch.sort(key, dim=0, stable=True).indices  # stable: ties follow the calendar
    rank = torch.empty_like(order)
    rank.scatter_(0, order, torch.arange(n_days)[:, None].expand(n_days, n_cells).contiguous())
    first = torch.full((n_years * 12, n_cells), 1 << 40, dtype=torch.long).scatter_reduce(0, group, rank, "amin")
    count = torch.zeros((n_years * 12, n_cells), dtype=torch.float64).scatter_add(0, group, dry.double())
    return (((rank - first.gather(0, group)).double() + 0.5) / count.gather(0, group).clamp(min=1)).to(device)


def move_rain(
    x: torch.Tensor, own: torch.Tensor, new: torch.Tensor, levels: torch.Tensor, dry_rank: torch.Tensor
) -> torch.Tensor:
    """Give each day the value of the same rank in the new distribution. x: (days, cells); own, new: (days, levels, cells)."""
    own, new = own.double(), new.double()
    last = len(levels) - 1

    def at(q: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return torch.gather(q, 1, i[:, None, :])[:, 0]

    k = (x[:, None, :] >= own).sum(1) - 1  # level just below each day, -1 under the lowest one
    kc = k.clamp(0, last - 1)
    q0, q1 = at(own, kc), at(own, kc + 1)
    part = ((x - q0) / (q1 - q0).clamp(min=1e-15)).clamp(0, 1)
    below = levels[0] * (x / own[:, 0].clamp(min=1e-15)).clamp(0, 1)
    rank = torch.where(k < 0, below, levels[kc] + part * (levels[kc + 1] - levels[kc]))
    dry_share = (own <= 0).double().mul(levels[None, :, None]).amax(1)
    rank = torch.where(x <= 0, dry_share * dry_rank, rank)
    j = torch.searchsorted(levels, rank.T.contiguous()).T.clamp(1, last)
    part = ((rank - levels[j - 1]) / (levels[j] - levels[j - 1])).clamp(0, 1)
    moved = at(new, j - 1) * (1 - part) + at(new, j) * part
    above = x * (new[:, -1] / own[:, -1].clamp(min=1e-15)).clamp(0, 10)  # beyond the last level: scaled
    moved = torch.where(k >= last, above, moved)
    moved = torch.where(rank < levels[0], new[:, 0] * (rank / levels[0]), moved)
    return moved.clamp(min=0)


def rain_targets(
    donors: Donors,
    grid: torch.Tensor,
    indices: Callable,
    bandwidth: Bandwidth,
    tabicl: tuple[torch.Tensor, torch.Tensor] | None = None,
    tabicl_weight: float = 0.5,
) -> torch.Tensor:
    """Rain indices (order PR_ORDER) of the donor years moved to each G of the grid, (grid, 6, cells)."""
    x = donors.fields["pr"].double()
    levels = torch.tensor(RAIN_LEVELS, device=x.device, dtype=torch.float64)
    smoothed = smooth(rain_quantiles(donors, levels), donors.warming, grid, bandwidth, floor=0)
    sources = [(smoothed, 1.0)]
    if tabicl is not None:
        sources = [(smoothed, 1.0 - tabicl_weight), (smoothed.filled(*tabicl, floor=0), tabicl_weight)]
    dry_rank = dry_day_rank(x, donors.year_index, donors.month, len(donors.warming))
    out = torch.zeros((len(grid), len(RAIN_ROWS), x.shape[1]), device=x.device)
    for quantiles, weight in sources:
        for i in range(len(grid)):
            rain = torch.empty_like(x)
            for y, days in enumerate(donors.days):
                month = donors.month[days]
                rain[days] = move_rain(x[days], quantiles.donors[y][month], quantiles.grid[i][month], levels, dry_rank[days])
            fields = {v: donors.fields[v] for v in TEMPERATURE} | {"pr": rain.to(donors.fields["pr"].dtype)}
            out[i] += weight * indices(fields, donors.year_index, donors.doy).mean(0)[RAIN_ROWS]
    return out


class OnGrid:
    """Linear interpolation in G of values computed on a grid, constant beyond its ends."""

    def __init__(self, grid: torch.Tensor, values: torch.Tensor):
        self.grid, self.values = grid.to(torch.float64), values

    def __call__(self, warming: torch.Tensor) -> torch.Tensor:
        g = warming.to(torch.float64).clamp(self.grid[0], self.grid[-1])
        j = torch.searchsorted(self.grid, g, right=True).clamp(1, len(self.grid) - 1)
        left, right = self.grid[j - 1], self.grid[j]
        part = ((g - left) / (right - left).clamp(min=1e-9)).to(torch.float32)[:, None, None]
        return (1 - part) * self.values[j - 1] + part * self.values[j]
