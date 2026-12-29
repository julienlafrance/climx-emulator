"""Warm and cold spells: WSDI and CSDI, days in runs of at least 6 days beyond a calendar-day percentile."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from climx_emulator import indices as I
from climx_emulator.repair import NUDGE, Member, run_lengths

LENGTH = 6
WSDI, CSDI = I.T_ORDER.index("WSDI"), I.T_ORDER.index("CSDI")


@dataclass
class Series:
    """One temperature variable and what may be done to it; every tensor is (years, 365, cells) unless noted."""

    x: torch.Tensor
    percentile: torch.Tensor
    warm: bool  # warm spells are above the percentile, cold spells below
    bound: torch.Tensor  # the other temperatures of the day: tasmin <= tas <= tasmax must hold
    extreme: torch.Tensor  # (years, 1, cells), annual extreme, not to be passed
    free: torch.Tensor  # days that may change: real days, except the one of the annual extreme

    def years(self, rows: torch.Tensor) -> Series:
        parts = (self.x[rows], self.percentile[rows], self.bound[rows], self.extreme[rows], self.free[rows])
        x, percentile, bound, extreme, free = parts
        return Series(x, percentile, self.warm, bound, extreme, free)

    def inside(self) -> torch.Tensor:
        return (self.x > self.percentile) if self.warm else (self.x < self.percentile)  # False on missing days (NaN)

    def proposal(self, inside: torch.Tensor, largest: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Each day moved just across the percentile: new value, size of the change, and whether it is allowed."""
        out, into = (-NUDGE, NUDGE) if self.warm else (NUDGE, -NUDGE)
        new = torch.where(inside, self.percentile + out, self.percentile + into)
        cost = (new - self.x).abs()
        crossed = [(new < 273.15) != (self.x < 273.15)]  # counts of FD, SU, ID, TR must not change
        crossed += [(new > 298.15) != (self.x > 298.15)] if self.warm else [(new > 293.15) != (self.x > 293.15)]
        within = (new <= self.extreme) & (new >= self.bound) if self.warm else (new >= self.extreme) & (new <= self.bound)
        return new, cost, self.free & (cost <= largest) & within & ~crossed[0] & ~crossed[1]


def spell_days(inside: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Days in long runs, (years, cells); lengths of the run that ends, and of the run that starts, on each day."""
    ending = run_lengths(inside, 1)
    starting = run_lengths(inside.flip(1), 1).flip(1)
    return (inside & (ending + starting - 1 >= LENGTH)).sum(1), ending, starting


def _counted(length: torch.Tensor) -> torch.Tensor:
    return torch.where(length >= LENGTH, length, torch.zeros_like(length))


def move_towards(series: Series, target: torch.Tensor, iterations: int, largest: float) -> None:
    """Change `series.x` in place, one day per year and cell at each iteration.

    The day chosen is the one whose move brings the index closest to its target, runs merged or split included, then the
    cheapest. Where no single day helps and at least 6 days are missing, the cheapest run of 6 days is created."""
    previous = None
    for _ in range(iterations):
        inside = series.inside()
        days, ending, starting = spell_days(inside)
        lacking = target - days
        total = int(lacking.abs().sum().item())
        if total == 0 or total == previous:
            return
        previous = total
        before = torch.cat([torch.zeros_like(ending[:, :1]), ending[:, :-1]], 1)
        after = torch.cat([starting[:, 1:], torch.zeros_like(starting[:, :1])], 1)
        gain = _counted(before + 1 + after) - _counted(before) - _counted(after)
        gain = torch.where(inside, -gain, gain)
        new, cost, allowed = series.proposal(inside, largest)
        remaining = (lacking[:, None, :] - gain).abs()
        helps = allowed & (remaining < lacking.abs()[:, None, :])
        key = torch.where(helps, remaining.to(cost.dtype) * 1e4 + cost, torch.full_like(cost, float("inf")))
        lowest, day = key.min(1)
        found = torch.isfinite(lowest) & (lacking != 0)
        moved = torch.zeros_like(inside).scatter(1, day[:, None, :], True) & found[:, None, :]
        create = ~found & (lacking >= LENGTH)
        if bool(create.any()):
            moved = moved | _cheapest_run(inside, allowed, cost, create)
        series.x = torch.where(moved, new, series.x)


def _cheapest_run(inside: torch.Tensor, allowed: torch.Tensor, cost: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    """Days to move to create one run of 6 days where `wanted`, (years, 365, cells)."""
    price = torch.where(inside, torch.zeros_like(cost), torch.where(allowed, cost, torch.full_like(cost, 1e6)))
    total = torch.cat([torch.zeros_like(price[:, :1]), torch.cumsum(price.to(torch.float64), 1)], 1)
    best, start = (total[:, LENGTH:] - total[:, :-LENGTH]).min(1)
    wanted = wanted & (best < 1e5)
    day = torch.arange(inside.shape[1], device=inside.device)[None, :, None]
    in_run = (day >= start[:, None, :]) & (day < start[:, None, :] + LENGTH)
    return in_run & wanted[:, None, :] & ~inside


def repair_spells(
    tasmax: torch.Tensor,
    tasmin: torch.Tensor,
    tas: torch.Tensor,
    year_index: torch.Tensor,
    doy: torch.Tensor,
    tx90: torch.Tensor,
    tn10: torch.Tensor,
    targets: torch.Tensor,
    member: Member,
    largest: float = 20.0,
    iterations: int = 80,
    more_iterations: int = 400,
) -> tuple[torch.Tensor, torch.Tensor]:
    """targets: (years, 8, cells). `more_iterations` are spent only on the years that are not exact after the first ones."""
    x, n, t = (I.by_year(v, year_index, doy, float("nan")) for v in (tasmax, tasmin, tas))
    valid = ~torch.isnan(x)
    n_days = valid.sum(1)

    def repaired(
        v: torch.Tensor, percentile: torch.Tensor, warm: bool, bound: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        filled = torch.nan_to_num(v, nan=-1e9 if warm else 1e9)
        extreme = filled.amax(1, keepdim=True) if warm else filled.amin(1, keepdim=True)
        day = filled.argmax(1, keepdim=True) if warm else filled.argmin(1, keepdim=True)
        free = valid & ~torch.zeros_like(valid).scatter(1, day, True)
        series = Series(v, percentile[None].expand_as(v), warm, bound, extreme, free)
        goal = torch.minimum(member.spell(target.clamp(min=0), LENGTH).to(torch.int64), n_days)
        move_towards(series, goal, iterations, largest)
        rows = (goal != spell_days(series.inside())[0]).any(1).nonzero().flatten()
        if more_iterations > 0 and len(rows) > 0:
            part = series.years(rows)
            move_towards(part, goal[rows], more_iterations, largest)
            series.x = series.x.index_copy(0, rows, part.x)
        return series.x

    x = repaired(x, tx90, True, torch.maximum(n, t), targets[:, WSDI])
    n = repaired(n, tn10, False, torch.minimum(x, t), targets[:, CSDI])
    return x[year_index, doy], n[year_index, doy]
