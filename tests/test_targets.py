"""Regressions, transport of distributions and correction for the score, on cases whose answer is known."""

import pytest
import torch

from climx_emulator import transport as T
from climx_emulator.indices import cell_nnse
from climx_emulator.quantile_mapping import LEVELS, map_days, monthly_quantiles
from climx_emulator.targets import SeasonalFit, correct_for_score, residual_moments

G = torch.linspace(287, 291, 60)


def test_local_regression_is_exact_on_a_line():
    weights = T.local_linear_weights(G, torch.tensor([286.5, 288.2, 291.5]), 0.65)
    line = (3 * G.double() - 5)[:, None]
    assert torch.allclose((weights @ line)[:, 0], torch.tensor([286.5, 288.2, 291.5]).double() * 3 - 5)


def test_bandwidth_ramp():
    h = T.ramp(0.65, 1.5, 288.0, 289.0)
    assert torch.allclose(h(torch.tensor([287.0, 288.5, 290.0])), torch.tensor([0.65, 1.075, 1.5]).double())


def test_seasonal_fit_recovers_a_quadratic_of_the_seasons():
    warming = G.double()
    weather = 0.05 * torch.randn(60, 12, 2, generator=torch.Generator().manual_seed(0))
    monthly = warming[:, None, None] + weather
    index = 2 * monthly[:, [5, 6, 7]].mean(1) + 1  # depends on summer only
    assert torch.allclose(SeasonalFit(warming, monthly, index)(G), (2 * G + 1)[:, None].expand(60, 2), atol=0.15)


def test_seasonal_fit_adds_the_variance_of_the_weather_to_a_square():
    """For an index equal to the square of summer, the expected value is the square of the mean plus the variance."""
    warming = torch.linspace(-2, 2, 2000).double()
    weather = torch.randn(2000, 12, 1, generator=torch.Generator().manual_seed(0)).double()
    monthly = warming[:, None, None] + weather  # variance of a seasonal mean: 1/3
    fit = SeasonalFit(warming, monthly, monthly[:, [5, 6, 7]].mean(1) ** 2)
    query = torch.tensor([-1.0, 0.0, 1.0])
    assert torch.allclose(fit(query)[:, 0], query**2 + 1 / 3, atol=0.06)


def test_interpolation_on_the_grid_is_constant_outside():
    f = T.OnGrid(torch.tensor([287.0, 288.0, 290.0]), torch.tensor([0.0, 10.0, 30.0])[:, None, None])
    assert torch.allclose(f(torch.tensor([286.0, 287.5, 289.0, 295.0]))[:, 0, 0], torch.tensor([0.0, 5.0, 20.0, 30.0]))


def test_day_keeps_its_rank_when_the_distribution_moves():
    own = torch.linspace(-10, 10, len(LEVELS))[None, :, None]
    x = torch.tensor([[-12.0], [0.3], [11.0]])
    assert torch.allclose(map_days(x, own.expand(3, -1, 1), own.expand(3, -1, 1)), x)  # same distribution: nothing changes
    wider = 2 * own + 1
    moved = map_days(x, own.expand(3, -1, 1), wider.expand(3, -1, 1))
    assert torch.allclose(moved[1], torch.tensor([1.6]))
    assert torch.allclose(moved[[0, 2]], x[[0, 2]] + torch.tensor([[-9.0], [11.0]]))  # beyond the outer levels: shifted


def test_monthly_quantiles_of_a_known_month():
    doy = torch.arange(365)
    month = torch.repeat_interleave(torch.arange(12), torch.tensor([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))
    q = monthly_quantiles(doy[:, None].float(), torch.zeros(365, dtype=torch.long), month, doy, 1)
    assert q[0, 0, 8, 0] == 15 and q[0, 1, 8, 0] == 31 + 13.5  # medians of January and February


@pytest.fixture
def month_of_rain():
    x = torch.zeros(31, 1).double()
    x[10:14, 0] = torch.tensor([3.0, 8.0, 1.0, 5.0])
    return x, torch.zeros(31, dtype=torch.long), torch.zeros(31, dtype=torch.long)


def test_dry_days_next_to_rain_have_the_highest_rank(month_of_rain):
    x, year_index, month = month_of_rain
    rank = T.dry_day_rank(x, year_index, month, 1)[:, 0]
    dry = x[:, 0] == 0
    assert set(rank[dry].argsort(descending=True)[:2].tolist()) == {9, 10}  # positions of days 9 and 14 among the dry days
    assert (rank[dry] > 0).all() and (rank[dry] < 1).all()


def test_more_wet_days_appear_beside_existing_ones(month_of_rain):
    x, year_index, month = month_of_rain
    levels = torch.tensor(T.RAIN_LEVELS).double()
    own = torch.quantile(x[:, 0], levels)[None, :, None].expand(31, -1, 1)
    rank = T.dry_day_rank(x, year_index, month, 1)
    assert torch.allclose(T.move_rain(x, own, own, levels, rank)[x > 0], x[x > 0], atol=0.6)
    wetter = torch.quantile(torch.cat([x[:, 0], torch.tensor([2.0, 4.0]).double()]), levels)[None, :, None].expand(31, -1, 1)
    moved = T.move_rain(x, own, wetter, levels, rank)[:, 0]
    new = [d for d in range(31) if moved[d] > 0.05 and x[d, 0] == 0]
    assert new and all(d in (8, 9, 14, 15) for d in new)


def test_score_correction_beats_the_expected_value():
    """Skewed noise around a weak trend: the corrected target scores better on average than the true expectation."""
    g = torch.Generator().manual_seed(0)
    expected = torch.linspace(0, 1, 86)[:, None, None].double()
    noise = torch.empty(4000, 86, 1, 1).exponential_(generator=g).double() - 1  # variance 1, third moment 2
    ones = torch.ones_like(expected)
    far = torch.tensor(1e9).double()
    corrected = correct_for_score(expected, ones, 2 * ones, strength=1.0, shrink=1.0, low=-far, high=far)
    gain = [cell_nnse(expected + n, corrected) - cell_nnse(expected + n, expected) for n in noise]
    gain = torch.stack(gain)
    assert gain.mean() > 5 * gain.std() / len(gain) ** 0.5


def test_residual_moments():
    residuals = torch.tensor([-1.0, -1.0, 2.0]).double().repeat(20)[:, None, None]
    variance, third = residual_moments(torch.tensor([289.0]).double(), G.double(), residuals, bandwidth=100.0)
    assert torch.allclose(variance, torch.tensor(2.0).double(), atol=1e-2)
    assert torch.allclose(third, torch.tensor(2.0).double(), atol=2e-2)
