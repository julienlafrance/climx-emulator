"""The 15 indices on hand-written years, whose values can be checked by reading them."""

import torch

from climx_emulator import gpu_idx as GI


def one_year(tas=283.15, tasmax=288.15, tasmin=278.15, pr=0.0, tx90=400.0, tn10=0.0, pr95=1e9):
    """Indices of a single 365-day year in one cell. Each field is a constant or a function of the 0-based day."""

    def series(f):
        return torch.tensor([float(f(d)) if callable(f) else f for d in range(365)], dtype=torch.float32)[:, None]

    doy = torch.arange(365)
    thr = [torch.full((365, 1), v) for v in (tx90, tn10, pr95)]
    fields = [series(tas), series(tasmax), series(tasmin), series(pr) / GI.MM_DAY]
    out = GI.compute_indices(*fields, torch.full((365,), 2020), doy, *thr)[0, :, 0]
    return dict(zip(GI.INDEX_ORDER, out.tolist(), strict=True))


def test_threshold_counts_are_strict():
    r = one_year(tasmin=lambda d: 273.14 if d < 10 else (293.16 if d < 30 else 273.15))
    assert (r["FD"], r["TR"]) == (10, 20)  # 273.15 itself is not a frost day
    r = one_year(tasmax=lambda d: 298.16 if d < 7 else (273.14 if d < 12 else 298.15))
    assert (r["SU"], r["ID"]) == (7, 5)


def test_extremes():
    r = one_year(tasmax=lambda d: 310.5 if d == 200 else 290.0, tasmin=lambda d: 240.25 if d == 3 else 280.0)
    assert (r["TXx"], r["TNn"]) == (310.5, 240.25)


def test_growing_season():
    # warm from day 100 (0-based) to day 299: starts at the first 6-day warm run, ends at the first 6-day cold run after 1 July
    assert one_year(tas=lambda d: 290.0 if 100 <= d < 300 else 270.0)["GSL"] == 200
    # a 5-day cold interruption after 1 July does not end the season, a 6-day one does
    assert one_year(tas=lambda d: 270.0 if d < 100 or d >= 300 or 200 <= d < 205 else 290.0)["GSL"] == 200
    assert one_year(tas=lambda d: 270.0 if d < 100 or d >= 300 or 200 <= d < 206 else 290.0)["GSL"] == 100
    assert one_year(tas=270.0)["GSL"] == 0
    assert one_year(tas=290.0)["GSL"] == 365


def test_spells_need_six_days():
    hot = one_year(tasmax=lambda d: 301.0 if d < 5 or 50 <= d < 56 or 100 <= d < 110 else 290.0, tx90=300.0)
    assert hot["WSDI"] == 16  # the 5-day run does not count
    cold = one_year(tasmin=lambda d: 249.0 if 20 <= d < 27 else 260.0, tn10=250.0)
    assert cold["CSDI"] == 7


def test_rain():
    def rain(d):
        return {10: 1.0, 11: 20.0, 12: 9.0, 13: 10.0, 14: 0.99}.get(d, 0.0)

    r = one_year(pr=rain, pr95=9.5)
    assert r["CWD"] == 4  # days 10 to 13; 0.99 mm is dry
    assert r["CDD"] == 365 - 14
    assert abs(r["Rx5day"] - 40.99) < 1e-4
    assert abs(r["R95p"] - 30.0) < 1e-4
    assert abs(r["SDII"] - 10.0) < 1e-5
    assert r["R10mm"] == 2
    assert one_year()["SDII"] == 0 and one_year()["CDD"] == 365


def test_five_day_rain_crosses_new_year():
    """Like xclim, the 5-day window ending on 1 January reaches back into the previous year."""
    pr = torch.zeros(730, 1)
    pr[363:366] = 10.0 / GI.MM_DAY
    t = torch.full((730, 1), 280.0)
    year = torch.arange(730) // 365 + 2000
    thr = [torch.full((365, 1), v) for v in (400.0, 0.0, 1e9)]
    out = GI.compute_indices(t, t, t, pr, year, torch.arange(730) % 365, *thr)
    assert torch.allclose(out[:, GI.INDEX_ORDER.index("Rx5day"), 0], torch.tensor([20.0, 30.0]))


def test_cell_score():
    truth = torch.tensor([1.0, 2.0, 3.0])[:, None, None]
    assert GI.cell_nnse(truth, truth).item() == 1
    assert abs(GI.cell_nnse(truth, torch.full_like(truth, 2.0)).item()) < 1e-6  # the true mean scores 0
    assert torch.isnan(GI.cell_nnse(torch.ones(3, 1, 1), truth)).item()  # constant truth: not scored


def test_least_squares_use_the_repeatable_driver(monkeypatch):
    """The CPU default driver (gelsy) gives different last bits from call to call, so two runs of the chain would differ.

    The driver is checked, not the bits: gelsy sometimes falls on the same bits as gels.
    """
    solve, drivers = torch.linalg.lstsq, []

    def spy(a, b, **options):
        drivers.append(options.get("driver"))
        return solve(a, b, **options)

    monkeypatch.setattr(torch.linalg, "lstsq", spy)
    GI.fit_quadratic(torch.linspace(287, 291, 50), torch.ones(50, 2))
    assert drivers == ["gels"]
