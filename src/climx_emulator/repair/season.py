"""Growing season length (GSL): the only index computed from tas, so changing tas leaves the other indices alone.

The order tasmin <= tas <= tasmax is not enforced here: a changed day can leave it.

The season starts with the first run of 6 days above 5 degC that ends before 6 July and lasts until the first run of 6
days at or below 5 degC that starts from 1 July on, or until the end of the year."""

from __future__ import annotations

import torch

from climx_emulator import indices as I
from climx_emulator.repair import NUDGE, Member, run_lengths

THRESHOLD = 278.15  # K
WARM, COLD = THRESHOLD + NUDGE, THRESHOLD - NUDGE
MIDDLE = 181  # 1 July, 0-based
LENGTH = 6
NOT_POSSIBLE = 1e6


class Year:
    """One year of tas, (days, cells), with the cost of moving each day to either side of the threshold."""

    def __init__(self, tas: torch.Tensor, doy: torch.Tensor):
        self.tas, self.doy = tas, doy
        self.n_days = len(tas)
        self.day = torch.arange(self.n_days, device=tas.device)[:, None]
        self.warm = tas > THRESHOLD
        self.may_start = (doy <= MIDDLE + LENGTH - 2)[:, None]  # days that can belong to the run that opens the season
        self.may_end = (doy >= MIDDLE)[:, None]
        self.to_warm = (WARM - tas).clamp(min=0)
        self.to_cold = (tas - COLD).clamp(min=0)

    def season(self) -> torch.Tensor:
        return I.gsl(self.tas, self.doy).to(torch.long)

    def changed(self, warm: torch.Tensor, cold: torch.Tensor) -> torch.Tensor:
        out = torch.where(warm, self.tas.clamp(min=WARM), self.tas)
        return torch.where(cold, out.clamp(max=COLD), out)

    def keep_if_closer(self, tas: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        after = I.gsl(tas, self.doy).to(torch.long)
        return torch.where(((after - length).abs() < (self.season() - length).abs())[None, :], tas, self.tas)


def move_one_end(year: Year, length: torch.Tensor, largest: float) -> torch.Tensor:
    """Move the start or the end of the existing season, whichever costs least, if no day changes by more than `largest` K."""
    n, day = year.n_days, year.day
    start = I.first_run_start(year.warm & year.may_start, LENGTH)
    end = I.first_run_start(~year.warm & year.may_end, LENGTH)
    end = torch.where(end < 0, torch.full_like(end, n), end)
    missing = length - year.season()
    longer, shorter, exists = missing > 0, missing < 0, start >= 0
    new_end, new_start = end + missing, start - missing

    def span(first: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        return (day >= first) & (day < last)

    # each option: days made warm, days made cold, cells where it is possible
    cold_run, warm_run = span(new_end, new_end + LENGTH), span(new_start, new_start + LENGTH)
    options = [
        (span(end, new_end), cold_run, longer & exists & (end < n) & (new_end + LENGTH <= n)),
        (warm_run, (day == new_start - 1) & year.warm, longer & exists & (new_start >= 0) & (new_start + LENGTH <= n)),
        (
            (day == new_end - 1) & ~year.warm & (day >= MIDDLE),
            cold_run,
            shorter & exists & (new_end >= MIDDLE) & (new_end > start) & (new_end + LENGTH <= n),
        ),
        (warm_run, span(start, new_start), shorter & exists & (new_start <= MIDDLE - 1) & (new_start + LENGTH <= n)),
    ]
    lowest = torch.full(length.shape, float("inf"), device=length.device)
    out, zero = year.tas, torch.zeros_like(year.tas)
    for warm, cold, possible in options:
        cost_warm, cost_cold = torch.where(warm, year.to_warm, zero), torch.where(cold, year.to_cold, zero)
        cost = (cost_warm + cost_cold).sum(0)
        change = torch.maximum(cost_warm.max(0).values, cost_cold.max(0).values)
        better = possible & (change <= largest) & (cost < lowest)
        lowest = torch.where(better, cost, lowest)
        out = torch.where(better[None, :], year.changed(warm, cold), out)
    return year.keep_if_closer(out, length)


def _windows(cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum and maximum of the cost over the 6 days that start on each day."""
    total, largest = torch.full_like(cost, NOT_POSSIBLE), torch.full_like(cost, NOT_POSSIBLE)
    last = len(cost) - LENGTH + 1
    summed = _before(torch.cumsum(cost, 0))
    total[:last] = summed[LENGTH:] - summed[:-LENGTH]
    largest[:last] = cost.unfold(0, LENGTH, 1).max(-1).values
    return total, largest


def _before(cumulated: torch.Tensor) -> torch.Tensor:
    """Row k holds the value over the days before k."""
    return torch.cat([torch.zeros_like(cumulated[:1]), cumulated], 0)


def build(year: Year, length: torch.Tensor, largest: float) -> torch.Tensor:
    """Build a season of exactly `length` days by trying every start before 1 July and keeping the cheapest.

    For a start s and an end e = s + length, the days to change are: the 6 warm days from s and the 6 cold days from e;
    the days just before s (cold) and just before e (warm); and one day in six of any earlier warm run or any cold run
    between 1 July and e, which would otherwise start or end the season too soon."""
    n, day = year.n_days, year.day
    wrong = year.season() != length
    early_warm, late_cold = year.warm & year.may_start, ~year.warm & year.may_end
    break_warm = early_warm & (run_lengths(early_warm, 0) % LENGTH == 0)
    break_cold = late_cold & (run_lengths(late_cold, 0) % LENGTH == 0)
    zero = torch.zeros_like(year.tas)
    cost_break_warm = torch.where(break_warm, year.to_cold, zero)
    cost_break_cold = torch.where(break_cold, year.to_warm, zero)
    warm_total, warm_largest = _before(torch.cumsum(cost_break_warm, 0)), _before(torch.cummax(cost_break_warm, 0).values)
    cold_total, cold_largest = _before(torch.cumsum(cost_break_cold, 0)), _before(torch.cummax(cost_break_cold, 0).values)
    open_total, open_largest = _windows(year.to_warm)
    close_total, close_largest = _windows(year.to_cold)

    start = torch.arange(MIDDLE, device=year.tas.device)
    end = start[:, None] + length[None, :]
    to_year_end = end == n
    none = torch.zeros(end.shape, device=year.tas.device, dtype=torch.float32)
    previous, after_first = (start - 1).clamp(min=0), (start >= 1)[:, None]
    cost = open_total[start] + torch.where(after_first, warm_total[previous] + year.to_cold[previous], none)
    change = torch.maximum(warm_largest[previous], year.to_cold[previous])
    change = torch.maximum(open_largest[start], torch.where(after_first, change, none))

    def at(values: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        return torch.gather(values, 0, rows)

    close, eve = end.clamp(0, n - 1), (end - 1).clamp(0, n)
    warm_eve = torch.where(end - 1 >= MIDDLE, at(year.to_warm, eve.clamp(max=n - 1)), none)
    end_cost = at(close_total, close) + (at(cold_total, eve) - cold_total[MIDDLE][None]) + warm_eve
    end_change = torch.maximum(torch.maximum(at(close_largest, close), at(cold_largest, eve)), warm_eve)
    cost = cost + torch.where(to_year_end, (cold_total[n] - cold_total[MIDDLE])[None].expand_as(cost), end_cost)
    change = torch.maximum(change, torch.where(to_year_end, cold_largest[n][None].expand_as(cost), end_change))
    possible = (end >= MIDDLE) & ((end <= n - LENGTH) | to_year_end) & (change <= largest) & (cost < NOT_POSSIBLE / 2)
    cost = torch.where(possible & (length > 0)[None, :] & wrong[None, :], cost, torch.full_like(cost, float("inf")))
    best = cost.argmin(0)
    found = torch.isfinite(cost.gather(0, best[None])[0])

    s = torch.where(found, best, torch.full_like(best, -1))
    e = s + length
    ends = e < n
    last_break = torch.where(ends, e - 1, torch.full_like(e, n))
    warm = ((day >= s) & (day < s + LENGTH)) | (ends & (day == e - 1) & (e - 1 >= MIDDLE))
    warm = found & (warm | (break_cold & (day >= MIDDLE) & (day < last_break)))
    cold = ((day == s - 1) & (s >= 1)) | (break_warm & (day < s - 1)) | (ends & (day >= e) & (day < e + LENGTH))
    # no season at all: break every warm run that could open one
    last = MIDDLE + LENGTH - 1
    no_season = wrong & (length == 0) & (warm_largest[last] <= largest) & (warm_total[last] < NOT_POSSIBLE / 2)
    cold = (found & cold) | (no_season & break_warm & (day <= last - 1))
    return year.keep_if_closer(year.changed(warm, cold), length)


def repair_season(
    tas: torch.Tensor,
    year_index: torch.Tensor,
    doy: torch.Tensor,
    target: torch.Tensor,
    member: Member,
    full: torch.Tensor,
    largest_move: float = 5.0,
    largest_build: float = 8.0,
) -> torch.Tensor:
    """target: (years, cells). full: (cells,), True where the season lasts all year. First move one end, then build what
    is left."""
    out = tas.clone()
    target = target.clamp(min=0)
    for y in range(len(target)):
        days = year_index == y
        x, d = out[days], doy[days]
        n_days = len(x)
        all_year = full | (target[y] >= 364.5)

        def whole(length: torch.Tensor, all_year: torch.Tensor = all_year, n_days: int = n_days) -> torch.Tensor:
            return torch.where(all_year, torch.full_like(length, float(n_days)), length.clamp(max=n_days)).to(torch.long)

        x = move_one_end(Year(x, d), whole(member.whole(target[y])), largest_move)
        length = whole(member.spell(target[y], LENGTH))
        year = Year(x, d)
        if bool((year.season() != length).any()):
            x = build(year, length, largest_build)
        out[days] = x
    return out
