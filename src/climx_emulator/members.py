"""From targets to daily fields: one smooth adjustment shared by all members, then exact repairs member by member."""

from __future__ import annotations

import argparse
from collections.abc import Callable

import torch

from climx_emulator import indices as I
from climx_emulator.adjust import adjust_rain, adjust_temperature
from climx_emulator.data import Period
from climx_emulator.repair import Member
from climx_emulator.repair.counts import repair_counts
from climx_emulator.repair.rain import repair_rain
from climx_emulator.repair.season import repair_season
from climx_emulator.repair.spells import repair_spells
from climx_emulator.targets import Targets
from climx_emulator.training import Fields, Thresholds

COUNT_ROWS = [I.INDEX_ORDER.index(n) for n in ("FD", "SU", "ID", "TR")]


def adjust(fields: Fields, period: Period, targets: Targets, thresholds: Thresholds, opt: argparse.Namespace) -> Fields:
    days = (period.year_index, period.doy)
    tas, tasmax, tasmin = adjust_temperature(
        *(fields[v] for v in ("tas", "tasmax", "tasmin")),
        *days,
        thresholds.tx90,
        thresholds.tn10,
        targets.temperature,
        targets.sigma_temperature,
        steps=opt.temperature_steps,
        penalty=opt.temperature_penalty,
    )
    pr = adjust_rain(
        fields["pr"], *days, thresholds.pr95, targets.rain, targets.sigma_rain, steps=opt.rain_steps, penalty=opt.rain_penalty
    )
    return {"tas": tas, "tasmax": tasmax, "tasmin": tasmin, "pr": pr}


def repair(
    fields: Fields, period: Period, targets: Targets, thresholds: Thresholds, member: Member, opt: argparse.Namespace
) -> Fields:
    """Daily fields of one member. Each repair leaves alone the indices set by the previous ones."""
    days = (period.year_index, period.doy)
    all_year = targets.saturation >= opt.full_year_share
    tasmax, tasmin = repair_counts(
        fields["tasmax"],
        fields["tasmin"],
        *days,
        targets.temperature,
        member,
        full=all_year[COUNT_ROWS],
        typical=targets.positive_count,
        cool_nights=opt.cool_nights,
    )
    tasmax, tasmin = repair_spells(
        tasmax,
        tasmin,
        fields["tas"],
        *days,
        thresholds.tx90,
        thresholds.tn10,
        targets.temperature,
        member,
        largest=opt.spell_change,
        more_iterations=opt.spell_iterations,
    )
    tas = repair_season(fields["tas"], *days, targets.growing_season, member, all_year[I.GSL], largest_build=opt.season_change)
    pr = repair_rain(
        fields["pr"],
        *days,
        thresholds.pr95,
        targets.rain,
        member,
        rounds=opt.rain_rounds,
        bisections=opt.rain_bisections,
        tolerance=opt.rain_tolerance,
    )
    return leave_thresholds({"tas": tas, "tasmax": tasmax, "tasmin": tasmin, "pr": pr}, thresholds, period.doy)


def leave_thresholds(fields: Fields, thresholds: Thresholds, doy: torch.Tensor) -> Fields:
    """Move away the days that sit exactly on a threshold.

    Days copied from the 1961-1990 period can equal a percentile. The official code compares them with a float64
    threshold, this one with its float32 rounding, so the two could count such a day differently (see check_indices).
    """
    tx90, tn10, pr95 = thresholds.tx90[doy], thresholds.tn10[doy], thresholds.pr95[doy]
    tas, tasmax, tasmin, pr = (fields[v] for v in I.VARIABLES)
    growth = torch.tensor(278.15, dtype=tas.dtype, device=tas.device)  # 5 degC, threshold of the growing season
    on_rain_threshold = (pr * I.MM_DAY == pr95) & (pr95 > 0)
    return {
        "tas": torch.where(tas == growth, growth - 1e-3, tas),
        "tasmax": torch.where(tasmax == tx90, tx90 - 1e-3, tasmax),
        "tasmin": torch.where(tasmin == tn10, tn10 + 1e-3, tasmin),
        "pr": torch.where(on_rain_threshold, (pr95 - 1e-3).clamp(min=0.0) / I.MM_DAY, pr),
    }


def mean_indices(
    template: Fields,
    period: Period,
    targets: Targets,
    thresholds: Thresholds,
    opt: argparse.Namespace,
    save: Callable[[int, Fields], None] | None = None,
) -> torch.Tensor:
    """Indices of each member, computed on its own daily fields, then averaged over the members -> (years, 15, cells)."""
    shared = adjust(template, period, targets, thresholds, opt)
    total = None
    for number in range(opt.members):
        fields = repair(shared, period, targets, thresholds, Member(number, opt.members), opt)
        indices = thresholds.indices(fields, period.year, period.doy)
        if save is not None:
            save(number, fields)
        total = indices if total is None else total + indices
    return total / opt.members
