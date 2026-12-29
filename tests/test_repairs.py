"""Discrete repairs: they must deliver the requested index exactly, without breaking the indices they promise to preserve."""

import pytest
import torch

from climx_emulator import gpu_idx as GI
from climx_emulator import gpu_opt_c2 as GO

YEARS, CELLS = 3, 40
YEAR = torch.arange(YEARS).repeat_interleave(365)
DOY = torch.arange(365).repeat(YEARS)
NEVER = torch.full((365, CELLS), 1e9)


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
    return torch.where(wet, 1 + 12 * torch.rand(wet.shape, generator=g) ** 3 * 4, torch.zeros(())) / GI.MM_DAY


def indices(tas=None, tasmax=None, tasmin=None, pr=None, tx90=NEVER, tn10=-NEVER, pr95=NEVER):
    dummy = torch.zeros(365 * YEARS, CELLS)
    fields = [dummy if v is None else v for v in (tas, tasmax, tasmin, pr)]
    out = GI.compute_indices(*fields, YEAR, DOY, tx90, tn10, pr95)
    return {k: out[:, i] for i, k in enumerate(GI.INDEX_ORDER)}


def test_counts_and_extremes_are_exact(temperature):
    _, tx, tn = temperature
    before = indices(tasmax=tx, tasmin=tn)
    target = torch.stack([before[k] for k in GO.T_ORDER], 1)
    target[:, :4] = (target[:, :4] * 0.8 + 6.3).clamp(0, 330)  # FD, SU, ID, TR
    target[:, 4] += 0.7  # TXx
    target[:, 5] -= 0.4  # TNn
    # keep only cells where the requested set is possible: an extreme on the right side of each counted threshold
    n = torch.round(target[:, :4])
    fine = ((n[:, 1] > 0) == (target[:, 4] > 298.2)) & ((n[:, 0] > 0) == (target[:, 5] < 273.1))
    fine &= (n[:, 2] < 365) == (target[:, 4] > 273.2)
    fine &= (n[:, 0] + n[:, 3] <= 365) & (n[:, 1] + n[:, 2] <= 365)
    assert fine.sum() > 20
    x, m = GO.repair_t_counts(tx, tn, YEAR, DOY, target)
    after = indices(tasmax=x, tasmin=m)
    for j, name in enumerate(GO.T_ORDER[:4]):
        assert torch.equal(after[name][fine], n[:, j][fine]), name
    assert torch.allclose(after["TXx"][fine], target[:, 4][fine]) and torch.allclose(after["TNn"][fine], target[:, 5][fine])


def test_members_average_to_the_target(temperature):
    """Dithering: K members with integer counts whose mean is the real-valued target, to 1/(2K)."""
    _, tx, tn = temperature
    before = indices(tasmax=tx, tasmin=tn)
    target = torch.stack([before[k] for k in GO.T_ORDER], 1)
    target[:, 0] = 40.37  # FD
    members = 8
    total = 0
    for m in range(members):
        _, low = GO.repair_t_counts(tx, tn, YEAR, DOY, target, u=(m + 0.5) / members)
        fd = indices(tasmin=low)["FD"]
        assert torch.equal(fd, fd.round())
        total = total + fd
    assert ((total / members - 40.37).abs() <= 1 / (2 * members) + 1e-4).all()


@pytest.mark.parametrize("target", [0.0, 0.4, 3.3, 5.9])
def test_small_spells_average_to_the_target(target):
    """A spell index is 0 or at least 6 days: smaller targets are reached on average only."""
    members, t = 64, torch.tensor([target])
    draws = torch.stack([GO.small_spell_member(t, (m + 0.5) / members, members, 6) for m in range(members)])
    assert ((draws == 0) | (draws >= 6)).all()
    assert abs(draws.mean().item() - target) <= 1 / (2 * members) + 1e-6


@pytest.mark.parametrize(("dry", "wet"), [(23.0, 9.0), (6.0, 4.0)])  # longer, then shorter than the runs of the field
def test_dry_and_wet_spells_are_exact(rain, dry, wet):
    p = GO.to_years(rain * GI.MM_DAY, YEAR, DOY, YEARS, 0.0)
    repaired = GO.repair_runs(p, torch.full((YEARS, CELLS), dry), torch.full((YEARS, CELLS), wet))
    after = indices(pr=repaired[YEAR, DOY] / GI.MM_DAY)
    assert (after["CDD"] == dry).all() and (after["CWD"] == wet).all()


def test_heavy_rain_days_are_exact_and_keep_spells(rain):
    before = indices(pr=rain)
    p = GO.to_years(rain * GI.MM_DAY, YEAR, DOY, YEARS, 0.0)
    after = indices(pr=GO.repair_r10(p, torch.full((YEARS, CELLS), 31.0))[YEAR, DOY] / GI.MM_DAY)
    assert (after["R10mm"] == 31).all()
    assert torch.equal(after["CDD"], before["CDD"]) and torch.equal(after["CWD"], before["CWD"])


@pytest.mark.parametrize("factor", [1.04, 0.96])
def test_rain_amounts_reach_targets_and_keep_counts(rain, factor):
    thr = torch.full((365, CELLS), 15.0)
    before = indices(pr=rain, pr95=thr)
    target = torch.stack([before[k] for k in GO.PR_ORDER], 1)
    for name in ("Rx5day", "R95p", "SDII"):
        target[:, GO.PR_ORDER.index(name)] *= factor
    after = indices(pr=GO.exact_pr(rain, YEAR, DOY, thr, target), pr95=thr)
    for name in ("CDD", "CWD", "R10mm"):
        assert torch.equal(after[name], before[name]), name
    for name in ("Rx5day", "R95p", "SDII"):
        goal, start = target[:, GO.PR_ORDER.index(name)], before[name]
        gap = (after[name] - goal).abs() / goal.clamp(min=1)
        untouched = (after[name] / start - 1).abs() < 1e-5
        # contract of exact_pr: within revert_tol = 3 % of every target, or the original field is returned
        assert ((gap <= 0.0301) | untouched).all(), name
        assert (gap < 1e-3).float().mean() > 0.5, name


def test_growing_season_is_built_exactly(temperature):
    tas = temperature[0]
    target = (indices(tas=tas)["GSL"] + 11).clamp(max=300)
    repaired = GO.repair_gsl(tas, YEAR, DOY, target)
    after = indices(tas=GO.repair_gsl_build(repaired, YEAR, DOY, target, dmax=60.0))["GSL"]
    exact = after == target
    assert exact.float().mean() > 0.95
    assert ((after - target).abs() <= 11).all()  # never further than at the start


def test_warm_spells_reach_target_and_keep_other_indices(temperature):
    tas, tx, tn = temperature
    tx90 = torch.stack([tx[d == DOY].amax(0) - 1.5 for d in range(365)])
    before = indices(tas, tx, tn, tx90=tx90)
    target = torch.stack([before[k] for k in GO.T_ORDER], 1)
    target[:, 6] = 24.0  # WSDI
    x, m = GO.repair_spells(tx, tn, tas, YEAR, DOY, tx90, -NEVER, target, dmax=20.0, iters=400)
    after = indices(tas, x, m, tx90=tx90)
    assert (after["WSDI"] == 24).float().mean() > 0.95
    for name in ("FD", "SU", "ID", "TR", "TXx", "TNn"):
        assert torch.equal(after[name], before[name]), name
    assert (m <= tas).all() and (tas <= x).all()
