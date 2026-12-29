"""Exact repairs: they deliver the requested index, and leave alone the indices they promise to preserve."""

import pytest
import torch

from climx_emulator import indices as I
from climx_emulator.repair import Member
from climx_emulator.repair.counts import repair_counts
from climx_emulator.repair.rain import five_day_sums, repair_rain, set_heavy_days, set_spells
from climx_emulator.repair.season import repair_season
from climx_emulator.repair.spells import repair_spells

YEARS, CELLS = 3, 40
YEAR = torch.arange(YEARS).repeat_interleave(365)
DOY = torch.arange(365).repeat(YEARS)
NEVER = torch.full((365, CELLS), 1e9)
LAST = Member(7, 8)
NOT_FULL = torch.zeros((4, CELLS), dtype=torch.bool)
ONE_DAY = torch.ones((2, CELLS))


@pytest.fixture
def temperature():
    g = torch.Generator().manual_seed(0)
    season = 12 * torch.sin(2 * torch.pi * (DOY - 110) / 365)[:, None]
    tas = torch.linspace(265, 299, CELLS)[None] + season + 3 * torch.randn((365 * YEARS, CELLS), generator=g)
    spread = 2 + 4 * torch.rand((2, 365 * YEARS, CELLS), generator=g)
    return tas, tas + spread[0], tas - spread[1]


@pytest.fixture
def rain():
    g = torch.Generator().manual_seed(1)
    wet = torch.rand((365 * YEARS, CELLS), generator=g) < 0.45
    return torch.where(wet, 1 + 12 * torch.rand(wet.shape, generator=g) ** 3 * 4, torch.zeros(())) / I.MM_DAY


def by_year(pr):
    return I.by_year(pr * I.MM_DAY, YEAR, DOY, 0.0)


def indices(tas=None, tasmax=None, tasmin=None, pr=None, tx90=NEVER, tn10=-NEVER, pr95=NEVER):
    dummy = torch.zeros(365 * YEARS, CELLS)
    fields = [dummy if v is None else v for v in (tas, tasmax, tasmin, pr)]
    out = I.compute_indices(*fields, YEAR, DOY, tx90, tn10, pr95)
    return {k: out[:, i] for i, k in enumerate(I.INDEX_ORDER)}


def rows(values, order):
    return torch.stack([values[k] for k in order], 1)


def test_members_average_to_the_target():
    target = torch.tensor([0.0, 0.3, 17.42, 200.99])
    for size in (8, 64):
        mean = torch.stack([Member(m, size).whole(target) for m in range(size)]).mean(0)
        assert ((mean - target).abs() <= 1 / (2 * size) + 1e-5).all()


def test_small_spells_average_to_the_target():
    """A spell index is 0 or at least 6 days: a smaller target is reached on average only."""
    target = torch.tensor([0.0, 0.4, 3.3, 5.9, 8.2])
    draws = torch.stack([Member(m, 64).spell(target) for m in range(64)])
    assert ((draws == 0) | (draws >= 6)).all()
    assert ((draws.mean(0) - target).abs() <= 1 / 128 + 1e-5).all()


def test_counts_and_extremes_are_exact(temperature):
    _, tx, tn = temperature
    target = rows(indices(tasmax=tx, tasmin=tn), I.T_ORDER)
    target[:, :4] = (target[:, :4] * 0.8 + 6.3).clamp(0, 330)  # FD, SU, ID, TR
    target[:, 4] += 0.7  # TXx
    target[:, 5] -= 0.4  # TNn
    wanted = LAST.whole(target[:, :4])
    # cells where the request is possible: each extreme on the side of the thresholds that the counts imply
    fine = ((wanted[:, 1] > 0) == (target[:, 4] > 298.2)) & ((wanted[:, 0] > 0) == (target[:, 5] < 273.1))
    fine &= (wanted[:, 2] < 365) == (target[:, 4] > 273.2)
    fine &= (wanted[:, 0] + wanted[:, 3] <= 365) & (wanted[:, 1] + wanted[:, 2] <= 365)
    assert fine.sum() > 20
    after = indices(None, *repair_counts(tx, tn, YEAR, DOY, target, LAST, NOT_FULL, ONE_DAY))
    for j, name in enumerate(I.T_ORDER[:4]):
        assert torch.equal(after[name][fine], wanted[:, j][fine]), name
    assert torch.allclose(after["TXx"][fine], target[:, 4][fine]) and torch.allclose(after["TNn"][fine], target[:, 5][fine])


def test_an_index_full_in_training_lasts_all_year(temperature):
    _, tx, tn = temperature
    target = rows(indices(tasmax=tx, tasmin=tn), I.T_ORDER)
    full = NOT_FULL.clone()
    full[3, -1] = True  # TR of the warmest cell
    _, repaired = repair_counts(tx, tn, YEAR, DOY, target, LAST, full, ONE_DAY)
    nights = indices(tasmin=repaired)["TR"][:, -1]
    assert (nights >= 364).all()  # the coldest night is held by TNn


def test_contradictory_frost_targets_share_the_members(temperature):
    """TNn at 1 degC but 0.5 frost day: some members freeze, the others are warmer, both means stay on target."""
    _, tx, tn = temperature
    target = rows(indices(tasmax=tx, tasmin=tn), I.T_ORDER)
    target[:, 0], target[:, 5] = 0.5, 274.15
    typical = torch.full((2, CELLS), 2.0)
    size = 8
    members = [
        indices(None, *repair_counts(tx, tn, YEAR, DOY, target, Member(m, size), NOT_FULL, typical)) for m in range(size)
    ]
    frost = torch.stack([m["FD"] for m in members])[:, :, 20:]
    coldest = torch.stack([m["TNn"] for m in members])[:, :, 20:]
    assert torch.equal(frost > 0, coldest < 273.15)
    assert ((frost > 0).sum(0) == 2).all() and torch.allclose(frost.mean(0), torch.tensor(0.5))
    assert torch.allclose(coldest.mean(0), torch.tensor(274.15), atol=1e-3)


@pytest.mark.parametrize(("dry", "wet"), [(23.0, 9.0), (6.0, 4.0)])  # longer, then shorter than the runs of the field
def test_dry_and_wet_spells_are_exact(rain, dry, wet):
    repaired = set_spells(by_year(rain), torch.full((YEARS, CELLS), dry), torch.full((YEARS, CELLS), wet))
    after = indices(pr=repaired[YEAR, DOY] / I.MM_DAY)
    assert (after["CDD"] == dry).all() and (after["CWD"] == wet).all()


def test_heavy_rain_days_are_exact_and_keep_spells(rain):
    before = indices(pr=rain)
    after = indices(pr=set_heavy_days(by_year(rain), torch.full((YEARS, CELLS), 31.0))[YEAR, DOY] / I.MM_DAY)
    assert (after["R10mm"] == 31).all()
    assert torch.equal(after["CDD"], before["CDD"]) and torch.equal(after["CWD"], before["CWD"])


@pytest.mark.parametrize("factor", [1.04, 0.96])
def test_rain_reaches_its_six_targets(rain, factor):
    thr = torch.full((365, CELLS), 15.0)
    target = rows(indices(pr=rain, pr95=thr), I.PR_ORDER)
    for name in ("Rx5day", "R95p", "SDII"):
        target[:, I.PR_ORDER.index(name)] *= factor
    after = indices(pr=repair_rain(rain, YEAR, DOY, thr, target, LAST), pr95=thr)
    for name in ("CDD", "CWD", "R10mm"):
        assert torch.equal(after[name], target[:, I.PR_ORDER.index(name)]), name
    amounts = ("Rx5day", "R95p", "SDII")
    goal, got = (torch.stack([v[n] for n in amounts]) for v in (dict(zip(I.PR_ORDER, target.unbind(1), strict=True)), after))
    reached = ((got / goal - 1).abs() <= 0.0301).all(0)
    # where the three cannot be reached within 3 %, the year keeps the amounts it had
    counts = [target[:, I.PR_ORDER.index(n)] for n in ("CDD", "CWD", "R10mm")]
    before = indices(pr=set_heavy_days(set_spells(by_year(rain), *counts[:2]), counts[2])[YEAR, DOY] / I.MM_DAY, pr95=thr)
    kept = torch.stack([(before[n] - after[n]).abs() < 1e-3 for n in amounts]).all(0)
    assert (reached | kept).all() and reached.float().mean() > 0.7


def test_five_day_sums_reach_back_into_the_previous_year():
    rain = torch.zeros(2, 365, 1)
    rain[0, -2:] = 10.0
    rain[1, 0] = 5.0
    sums = five_day_sums(rain)
    assert sums[1, 0, 0] == 25 and sums[1, 2, 0] == 25 and sums[1, 3, 0] == 15


def test_growing_season_is_built_exactly(temperature):
    tas = temperature[0]
    target = (indices(tas=tas)["GSL"] + 11).clamp(max=300)
    full = torch.zeros(CELLS, dtype=torch.bool)
    after = indices(tas=repair_season(tas, YEAR, DOY, target, LAST, full, largest_build=60.0))["GSL"]
    exact = after == LAST.spell(target)
    assert exact.float().mean() > 0.95
    assert ((after - target).abs() <= 11).all()  # never further than at the start


def test_warm_spells_reach_target_and_keep_other_indices(temperature):
    tas, tx, tn = temperature
    tx90 = torch.stack([tx[d == DOY].amax(0) - 1.5 for d in range(365)])
    before = indices(tas, tx, tn, tx90=tx90)
    target = rows(before, I.T_ORDER)
    target[:, 6] = 24.0  # WSDI
    x, n = repair_spells(tx, tn, tas, YEAR, DOY, tx90, -NEVER, target, LAST)
    after = indices(tas, x, n, tx90=tx90)
    assert (after["WSDI"] == 24).float().mean() > 0.95
    for name in ("FD", "SU", "ID", "TR", "TXx", "TNn"):
        assert torch.equal(after[name], before[name]), name
    assert (n <= tas).all() and (tas <= x).all()
