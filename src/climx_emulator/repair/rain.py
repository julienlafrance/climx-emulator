"""Rain: longest dry and wet spells (CDD, CWD), heavy-rain days (R10mm), then amounts (Rx5day, R95p, SDII)."""

from __future__ import annotations

import torch

from climx_emulator import indices as I
from climx_emulator.repair import NUDGE, Member, rank, run_lengths

HEAVY = 10.0  # mm/day
MARGIN = 1e-3  # mm/day, least distance kept from a threshold when amounts are scaled
LARGEST_LOG_FACTOR = 3.0  # amounts are scaled by a factor between exp(-3) and exp(3)
RX5DAY, CDD, CWD, R95P, SDII, R10MM = range(6)  # order PR_ORDER


def _set_longest_run(rain: torch.Tensor, length: torch.Tensor, dry: bool, wet_amount: torch.Tensor) -> torch.Tensor:
    """Stretch or cut the longest run in place to `length` days, then break the other runs that are longer."""
    n_years, n_days, n_cells = rain.shape
    nothing = torch.zeros_like(wet_amount)
    fill, other = (nothing, wet_amount) if dry else (wet_amount, nothing)
    fill, other = (v[:, None, :].expand(rain.shape) for v in (fill, other))

    def inside(p: torch.Tensor) -> torch.Tensor:
        return (p < I.WET) if dry else (p >= I.WET)

    run = run_lengths(inside(rain), 1)
    start = (run.argmax(1) - run.max(1).values + 1).clamp(min=0)
    length = length.round().clamp(0, n_days).to(torch.long)
    start = torch.minimum(start, (n_days - length).clamp(min=0))[
        :, None, :
    ]  # moved back when it would pass the end of the year
    length = length[:, None, :]
    day = torch.arange(n_days, device=rain.device)[None, :, None]
    rain = torch.where((day >= start) & (day < start + length) & ~inside(rain), fill, rain)
    next_to_it = (day == start - 1) | (day == start + length)
    rain = torch.where(next_to_it & inside(rain) & (length > 0), other, rain)
    for _ in range(2):
        too_long = (run_lengths(inside(rain), 1) == length + 1) & (length < n_days)
        rain = torch.where(too_long, other, rain)
    return rain


def set_spells(rain: torch.Tensor, dry: torch.Tensor, wet: torch.Tensor, rounds: int = 3) -> torch.Tensor:
    """Give the longest dry and wet runs of each year the lengths asked, (years, cells). rain: (years, 365, cells) in mm/day.

    Setting one can disturb the other: they are set in turn, a few times.
    """
    is_wet = rain >= I.WET
    mean = (rain * is_wet).sum(1) / is_wet.sum(1).clamp(min=1)
    wet_amount = torch.where(is_wet.sum(1) > 0, mean, torch.full_like(mean, 2.0)).clamp(min=1.5)
    for _ in range(rounds):
        rain = _set_longest_run(rain, dry, True, wet_amount)
        rain = _set_longest_run(rain, wet, False, wet_amount)
    return rain


def set_heavy_days(rain: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Give each year `count` days of at least 10 mm by moving the wet days closest to 10 mm. Dry days do not change."""
    wet = rain >= I.WET
    heavy = (rain >= HEAVY) & wet
    lacking = (torch.minimum(count, wet.sum(1).to(count.dtype)) - heavy.sum(1).to(count.dtype)).to(torch.int64)
    distance, never = (rain - HEAVY).abs(), torch.full_like(rain, float("inf"))
    can_enter, can_leave = torch.where(wet & ~heavy, distance, never), torch.where(heavy, distance, never)
    enter = (rank(can_enter) < lacking.clamp(min=0)[:, None, :]) & torch.isfinite(can_enter)
    leave = (rank(can_leave) < (-lacking).clamp(min=0)[:, None, :]) & torch.isfinite(can_leave)
    above, below = torch.full_like(rain, HEAVY + NUDGE), torch.full_like(rain, HEAVY - NUDGE)
    return torch.where(enter, above, torch.where(leave, below, rain))


def five_day_sums(rain: torch.Tensor) -> torch.Tensor:
    """Sum of the 5 days ending on each day. As in the official index, the window reaches back into the previous year."""
    flat = rain.reshape(-1, rain.shape[2])
    total = flat.clone()
    for lag in range(1, 5):
        total[lag:] += flat[:-lag]
    total[:4] = -1.0
    return total.reshape(rain.shape)


class Amounts:
    """Three scaling factors per year and cell, acting on separate sets of wet days.

    Each day keeps its side of 1 mm, 10 mm and the 95th percentile, so that CDD, CWD, R10mm and the days of R95p do not change.
    """

    def __init__(self, rain: torch.Tensor, pr95: torch.Tensor):
        self.rain = rain
        self.wet, heavy, self.extreme = rain >= I.WET, rain >= HEAVY, rain > pr95
        low = torch.where(heavy, torch.full_like(rain, HEAVY), torch.full_like(rain, I.WET))
        low = torch.where(self.extreme, torch.maximum(low, pr95 + MARGIN), low)
        high = torch.where(heavy, torch.full_like(rain, float("inf")), torch.full_like(rain, HEAVY - MARGIN))
        high = torch.where(self.extreme, high, torch.minimum(high, (pr95 - MARGIN).expand_as(rain)))
        self.fixed = ~self.wet | (low > high)
        self.low, self.high = torch.where(self.fixed, rain, low), torch.where(self.fixed, rain, high)
        self.n_wet = self.wet.sum(1).float()
        zero = torch.zeros(self.n_wet.shape, device=rain.device)
        self.log_factor = {"window": zero, "extreme": zero, "other": zero}
        self.choose_window(torch.zeros_like(self.wet))

    def choose_window(self, window: torch.Tensor) -> None:
        free = self.wet & ~self.fixed
        self.days = {
            "window": window & free,
            "extreme": self.extreme & free & ~window,
            "other": free & ~self.extreme & ~window,
        }

    def scaled(self, **trial: torch.Tensor) -> torch.Tensor:
        f, on = self.log_factor | trial, self.days
        log = (
            f["window"][:, None, :] * on["window"]
            + f["extreme"][:, None, :] * on["extreme"]
            + f["other"][:, None, :] * on["other"]
        )
        return torch.where(self.fixed, self.rain, torch.minimum(torch.maximum(self.rain * torch.exp(log), self.low), self.high))

    def rx5day(self, rain: torch.Tensor) -> torch.Tensor:
        return five_day_sums(rain).max(1).values

    def r95p(self, rain: torch.Tensor) -> torch.Tensor:
        return (rain * self.extreme).sum(1)

    def sdii(self, rain: torch.Tensor) -> torch.Tensor:
        return torch.where(self.n_wet > 0, (rain * self.wet).sum(1) / self.n_wet.clamp(min=1), torch.zeros_like(self.n_wet))

    def solve(self, days: str, index, target: torch.Tensor, bisections: int) -> None:
        """Factor of one set of days for which `index`, which grows with it, reaches its target."""
        low, high = (torch.full_like(target, sign * LARGEST_LOG_FACTOR) for sign in (-1, 1))
        for _ in range(bisections):
            middle = 0.5 * (low + high)
            short = index(self.scaled(**{days: middle})) < target
            low, high = torch.where(short, middle, low), torch.where(short, high, middle)
        self.log_factor[days] = 0.5 * (low + high)


def set_amounts(
    rain: torch.Tensor, pr95: torch.Tensor, targets: torch.Tensor, rounds: int, bisections: int, tolerance: float
) -> torch.Tensor:
    """Bring Rx5day, R95p and SDII to their targets by scaling wet days. rain: (years, 365, cells) in mm/day.

    A year where one of the three stays further than `tolerance`, relative to max(1, target), keeps its amounts: this
    happens in dry cells, where two or three free days cannot satisfy three targets."""
    amounts = Amounts(rain, pr95)
    goals = []
    for index, k in ((amounts.rx5day, RX5DAY), (amounts.r95p, R95P), (amounts.sdii, SDII)):
        t = targets[:, k].clamp(min=0).float()
        goals.append((index, torch.where(torch.isfinite(t), t, index(rain))))
    (rx5day, t_rx5day), (r95p, t_r95p), (sdii, t_sdii) = goals
    day = torch.arange(rain.shape[1], device=rain.device)[None, :, None]
    for _ in range(rounds):
        last = five_day_sums(amounts.scaled()).argmax(1, keepdim=True)
        amounts.choose_window((day <= last) & (day >= last - 4))
        amounts.solve("window", rx5day, t_rx5day, bisections)
        amounts.solve("extreme", r95p, t_r95p, bisections)
        amounts.solve("other", sdii, t_sdii, bisections)
    out = amounts.scaled()
    missed = torch.zeros(t_sdii.shape, dtype=torch.bool, device=rain.device)
    for index, t in goals:
        missed |= (index(out) - t).abs() / t.clamp(min=1.0) > tolerance
    return torch.where(missed[:, None, :], rain, out)


def repair_rain(
    pr: torch.Tensor,
    year_index: torch.Tensor,
    doy: torch.Tensor,
    pr95: torch.Tensor,
    targets: torch.Tensor,
    member: Member,
    rounds: int = 2,
    bisections: int = 18,
    tolerance: float = 0.03,
) -> torch.Tensor:
    """pr in kg m-2 s-1, (days, cells); pr95 in mm/day; targets: (years, 6, cells), order PR_ORDER."""
    t = targets.clamp(min=0)
    rain = I.by_year((pr * I.MM_DAY).clamp(min=0), year_index, doy, 0.0)
    rain = set_spells(rain, dry=member.whole(t[:, CDD]), wet=member.whole(t[:, CWD]))
    rain = set_heavy_days(rain, member.whole(t[:, R10MM]))
    pr = rain[year_index, doy] / I.MM_DAY  # same rounding as in a file: the amounts are set on what will be written
    rain = I.by_year((pr * I.MM_DAY).clamp(min=0).float(), year_index, doy, 0.0)
    rain = set_amounts(rain, pr95[None].float(), targets, rounds, bisections, tolerance)
    return (rain[year_index, doy] / I.MM_DAY).to(pr.dtype)
