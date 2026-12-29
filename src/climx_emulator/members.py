"""From targets to daily fields: one smooth adjustment shared by all members, then exact repairs member by member.

An index such as a count of days is an integer in any daily series, while its target is a real number. Each member therefore aims at
an integer just below or just above the target, so that the mean over the members equals the target.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import torch

from climx_emulator import gpu_idx as GI
from climx_emulator import gpu_opt_c2 as GO
from climx_emulator.data import Period
from climx_emulator.targets import GSL, Targets
from climx_emulator.training import Fields, Thresholds

COUNT_ROWS = [GI.INDEX_ORDER.index(n) for n in ("FD", "SU", "ID", "TR")]


def adjust_smoothly(
    fields: Fields, period: Period, targets: Targets, thresholds: Thresholds, opt: argparse.Namespace, log: bool
) -> Fields:
    """Gradient steps that bring the temperature indices close to their targets, then wet and dry spells and wet-day amounts."""
    days = (period.year_index, period.doy)
    tas, tasmax, tasmin = GO.optimise_temp(
        *(fields[v] for v in ("tas", "tasmax", "tasmin")),
        *days,
        thresholds.tx90,
        thresholds.tn10,
        targets.temperature,
        targets.sigma_temperature,
        steps=opt.t_steps,
        lam=opt.t_lam,
        log=log,
    )
    pr = GO.optimise_pr(
        fields["pr"], *days, thresholds.pr95, targets.rain, targets.sigma_rain, lam=opt.opt_lam, refine=opt.pr_refine
    )
    return {"tas": tas, "tasmax": tasmax, "tasmin": tasmin, "pr": pr}


def repair(
    fields: Fields, period: Period, targets: Targets, thresholds: Thresholds, member: int, opt: argparse.Namespace, log: bool
) -> Fields:
    """Exact repairs of one member. Each step leaves untouched the indices that the previous ones have set."""
    days = (period.year_index, period.doy)
    draw = {"u": (member + 0.5) / opt.dither, "K": opt.dither}
    tasmax, tasmin = GO.repair_t_counts(
        fields["tasmax"],
        fields["tasmin"],
        *days,
        targets.temperature,
        sat_freq=targets.saturation[COUNT_ROWS],
        p_sat=opt.sat_freq,
        coh=targets.positive_count,
        coh2=opt.t_coh2,
        **draw,
    )
    tasmax, tasmin = GO.repair_spells(
        tasmax,
        tasmin,
        fields["tas"],
        *days,
        thresholds.tx90,
        thresholds.tn10,
        targets.temperature,
        dmax=opt.spell_dmax,
        iters2=opt.spell_iters2,
        log=log,
        **draw,
    )
    season = {"sat_freq": targets.saturation[GSL], "p_sat": opt.sat_freq}
    tas = GO.repair_gsl(fields["tas"], *days, targets.growing_season, u=draw["u"], **season)
    tas = GO.repair_gsl_build(tas, *days, targets.growing_season, dmax=opt.gsl_build_dmax, log=log, **season, **draw)
    pr = GO.repair_pr_disc(fields["pr"], *days, targets.rain, draw["u"])
    exact = {"rounds": opt.pr_exact, "iters": opt.pr_exact_iters, "revert_tol": opt.pr_exact_tol}
    pr = GO.exact_pr(pr, *days, thresholds.pr95, targets.rain, log=log, **exact)
    return leave_thresholds({"tas": tas, "tasmax": tasmax, "tasmin": tasmin, "pr": pr}, thresholds, period.doy)


def leave_thresholds(fields: Fields, thresholds: Thresholds, doy: torch.Tensor) -> Fields:
    """Move away the days that sit exactly on a threshold.

    Days copied from the 1961-1990 period can equal a percentile. The official code compares them with a float64 threshold, this one
    with its float32 rounding, so the two could count such a day differently (see check_indices).
    """
    tx90, tn10, pr95 = thresholds.tx90[doy], thresholds.tn10[doy], thresholds.pr95[doy]
    tas, tasmax, tasmin, pr = (fields[v] for v in GI.VARS)
    freezing = torch.tensor(278.15, dtype=tas.dtype, device=tas.device)  # 5 degC, threshold of the growing season
    on_rain_threshold = (pr * GI.MM_DAY == pr95) & (pr95 > 0)
    return {
        "tas": torch.where(tas == freezing, freezing - 1e-3, tas),
        "tasmax": torch.where(tasmax == tx90, tx90 - 1e-3, tasmax),
        "tasmin": torch.where(tasmin == tn10, tn10 + 1e-3, tasmin),
        "pr": torch.where(on_rain_threshold, (pr95 - 1e-3).clamp(min=0.0) / GI.MM_DAY, pr),
    }


def mean_indices(
    template: Fields,
    period: Period,
    targets: Targets,
    thresholds: Thresholds,
    opt: argparse.Namespace,
    log: bool = False,
    save: Callable[[int, Fields], None] | None = None,
) -> torch.Tensor:
    """Indices of each member, computed on its own daily fields, then averaged over the members -> (years, 15, cells)."""
    shared = adjust_smoothly(template, period, targets, thresholds, opt, log)
    total = None
    for member in range(opt.dither):
        fields = repair(shared, period, targets, thresholds, member, opt, log=log and (member + 0.5) / opt.dither < 0.1)
        indices = thresholds.indices(fields, period.year, period.doy)
        if save is not None:
            save(member, fields)
        total = indices if total is None else total + indices
    return total / opt.dither
