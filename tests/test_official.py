"""Equality with the organisers' code (`make official`) on synthetic fields, and proof that the comparison can fail."""

import numpy as np
import pytest
import torch
import xarray as xr

from climx_emulator import check_indices as C
from climx_emulator import gpu_idx as GI
from climx_emulator import official


@pytest.fixture(scope="module")
def fields():
    """1961-1995, 3 x 4 cells from tropical to polar: seasonal cycle + red noise, intermittent rain."""
    rng = np.random.default_rng(0)
    days = 35 * 365
    t = np.arange(days)
    noise = rng.normal(size=(days, 3, 4))
    for i in range(1, days):
        noise[i] = 0.8 * noise[i - 1] + 0.6 * noise[i]
    mean = np.array([299.0, 283.0, 262.0])[:, None] + np.arange(4)
    season = np.array([2.0, 12.0, 18.0])[:, None]
    tas = mean + season * np.sin(2 * np.pi * (t[:, None, None] - 110) / 365) + 3 * noise
    spread = rng.uniform(2, 7, size=(2, *tas.shape))
    rain = np.where(rng.random(tas.shape) < 0.4, rng.gamma(0.7, 12.0, size=tas.shape), 0.0) / 86400
    data = {"tas": tas, "tasmax": tas + spread[0], "tasmin": tas - spread[1], "pr": rain}
    coords = {"time": xr.date_range("1961-01-01", periods=days, freq="D", calendar="noleap", use_cftime=True)}
    coords |= {"lat": [0.0, 45.0, 80.0], "lon": np.arange(4.0)}
    ds = xr.Dataset({k: (("time", "lat", "lon"), v.astype(np.float32)) for k, v in data.items()}, coords=coords)
    for v in ("tas", "tasmax", "tasmin"):
        ds[v].attrs["units"] = "K"
    ds["pr"].attrs["units"] = "kg m-2 s-1"
    return ds


@pytest.fixture(scope="module")
def results(fields):
    x = C.tensors(fields)
    thr = C.thresholds(x)
    return C.torch_indices(x, thr), official.indices(fields, fields), C.tie_years(x, thr)


def test_same_as_official(results):
    rows, passed = C.compare(*results)
    assert passed, rows
    assert all(r["varying cells"] > 0 for r in rows), "an index that never varies tests nothing"


@pytest.mark.parametrize("name", GI.INDEX_ORDER)
def test_comparison_detects_one_wrong_value(results, name):
    ours, reference, ties = results
    k = GI.INDEX_ORDER.index(name)
    wrong = ours.copy()
    year, cell = np.argwhere(~ties.get(name, np.zeros(ours[:, k].shape, bool)))[0]
    wrong[year, k, cell] += 1e-3 * max(1.0, abs(wrong[year, k, cell]))
    assert not C.compare(wrong, reference, ties)[1]


def test_percentile_thresholds(fields):
    """Percentile thresholds alone: same numbers as xclim up to float32 rounding."""
    official.add_to_path()
    from src.indices_xclim import DEFAULT_BASE_PERIOD, _percentile_threshold

    thr = C.thresholds(C.tensors(fields))
    for key, var, q, unit in (
        ("tx90", "tasmax", 90.0, 1),
        ("tn10", "tasmin", 10.0, 1),
        ("pr95", "pr", 95.0, 86400),
    ):
        ref = _percentile_threshold(var, q, fields, DEFAULT_BASE_PERIOD, 5).transpose("dayofyear", "lat", "lon").values
        ref = torch.from_numpy(ref.reshape(365, -1) * unit).double()
        assert torch.allclose(thr[key].double(), ref, rtol=1e-6, atol=1e-6)


def test_cell_score_is_the_official_formula():
    """With one region-free table, rnNSE falls back to the plain per-column formula: compare it with ours."""
    official.add_to_path()
    import pandas as pd
    import rnNSE

    rng = np.random.default_rng(1)
    truth, pred = rng.normal(size=(50, 1, 3)), rng.normal(size=(50, 1, 3))
    ours = official.cell_nnse(truth, pred)[0]
    for c in range(3):
        table = [pd.DataFrame({"x": a[:, 0, c]}) for a in (truth, pred)]
        assert np.isclose(rnNSE.score(*table, "row_id"), ours[c], rtol=1e-12)
