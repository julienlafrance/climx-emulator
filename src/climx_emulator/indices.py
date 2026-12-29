"""The 15 annual climate indices in torch, for all cells at once, and small tools on daily series.

Daily series are (days, cells) in float32, on a 365-day calendar: K for temperature, kg m-2 s-1 for precipitation. The
indices follow the organisers' xclim code (see check_indices); they come out as (years, 15, cells) in INDEX_ORDER."""

from __future__ import annotations

import torch

INDEX_ORDER = ["FD", "SU", "ID", "TR", "GSL", "TXx", "TNn", "WSDI", "CSDI", "Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]
T_ORDER = ["FD", "SU", "ID", "TR", "TXx", "TNn", "WSDI", "CSDI"]  # indices of tasmax and tasmin; GSL is the only one of tas
PR_ORDER = ["Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]
T_ROWS = [INDEX_ORDER.index(n) for n in T_ORDER]
PR_ROWS = [INDEX_ORDER.index(n) for n in PR_ORDER]
GSL = INDEX_ORDER.index("GSL")
VARIABLES = ["tas", "tasmax", "tasmin", "pr"]

MM_DAY = 86400.0  # kg m-2 s-1 to mm/day
WET = 1.0  # mm/day
MONTH_LENGTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


# --- runs of days -------------------------------------------------------------------------------------------------------------


def longest_run(mask: torch.Tensor) -> torch.Tensor:
    count = torch.cumsum(mask.to(torch.int32), 0)
    restart = torch.cummax(torch.where(mask, torch.zeros_like(count), count), 0).values
    return (count - restart).max(0).values


def _full_windows(mask: torch.Tensor, length: int) -> torch.Tensor:
    """True on each day that starts `length` consecutive True days."""
    zero = torch.zeros((1, mask.shape[1]), dtype=torch.int32, device=mask.device)
    count = torch.cat([zero, torch.cumsum(mask.to(torch.int32), 0)], 0)
    return (count[length:] - count[:-length]) == length


def days_in_runs(mask: torch.Tensor, length: int) -> torch.Tensor:
    """Number of days that belong to a run of at least `length` days."""
    starts = _full_windows(mask, length)
    zero = torch.zeros((1, mask.shape[1]), dtype=torch.int32, device=mask.device)
    count = torch.cat([zero, torch.cumsum(starts.to(torch.int32), 0)], 0)
    day = torch.arange(len(mask), device=mask.device)
    first = (day - length + 1).clamp(min=0)
    last = torch.minimum(day, torch.tensor(len(mask) - length, device=mask.device)) + 1
    return ((count[last] - count[first]) > 0).sum(0)


def first_run_start(mask: torch.Tensor, length: int) -> torch.Tensor:
    """First day of the first run of at least `length` days, -1 if there is none."""
    starts = _full_windows(mask, length)
    first = starts.to(torch.int8).argmax(0)
    return torch.where(starts.any(0), first, torch.full_like(first, -1))


def gsl(tas: torch.Tensor, doy: torch.Tensor, middle: int = 181, threshold: float = 278.15, length: int = 6) -> torch.Tensor:
    """Growing season length of one year: from the first warm run that ends before `middle` + 5 to the first cold run
    after it."""
    warm = tas > threshold
    start = first_run_start(warm & (doy <= middle + length - 2)[:, None], length)
    end = first_run_start(~warm & (doy >= middle)[:, None], length)
    end = torch.where(end < 0, torch.full_like(end, len(tas)), end)
    return torch.where(start < 0, torch.zeros_like(end), end - start).clamp(min=0)


# --- thresholds and indices ---------------------------------------------------------------------------------------------------


def percentile_doy(x: torch.Tensor, doy: torch.Tensor, percent: float, window: int = 5) -> torch.Tensor:
    """Percentile of each calendar day over a centred window, (365, cells): same definition as xclim (type 8 quantile)."""
    n_days, n_cells = x.shape
    half = window // 2
    edge = torch.full((half, n_cells), float("nan"), device=x.device, dtype=x.dtype)
    padded = torch.cat([edge, x, edge], 0)
    windows = torch.stack([padded[k : k + n_days] for k in range(window)], 0)
    out = torch.empty((365, n_cells), device=x.device, dtype=torch.float64)
    cell = torch.arange(n_cells, device=x.device)
    for d in range(365):
        values = windows[:, doy == d, :].reshape(-1, n_cells).to(torch.float64)
        ordered, _ = torch.sort(values, 0)  # missing values come last
        n = (~torch.isnan(values)).sum(0)
        position = ((n.to(torch.float64) + 1.0 / 3.0) * (percent / 100.0) + 1.0 / 3.0 - 1.0).clamp(min=0)
        low = torch.floor(position).to(torch.long).clamp(max=len(ordered) - 1)
        high = torch.minimum(low + 1, n - 1).clamp(min=0)
        low = torch.minimum(low, n - 1).clamp(min=0)
        part = (position - low.to(torch.float64)).clamp(0, 1)
        out[d] = ordered[low, cell] + part * (ordered[high, cell] - ordered[low, cell])
    return out.to(x.dtype)


def compute_indices(
    tas: torch.Tensor,
    tasmax: torch.Tensor,
    tasmin: torch.Tensor,
    pr: torch.Tensor,
    year: torch.Tensor,
    doy: torch.Tensor,
    tx90: torch.Tensor,
    tn10: torch.Tensor,
    pr95: torch.Tensor,
) -> torch.Tensor:
    """year: any value that changes with the year. Thresholds: (365, cells), in K and mm/day."""
    rain = pr * MM_DAY
    years = torch.unique(year)
    n_cells = tas.shape[1]
    total = torch.cumsum(rain.to(torch.float64), 0)
    total = torch.cat([torch.zeros((1, n_cells), device=tas.device, dtype=torch.float64), total], 0)
    five_days = torch.full_like(rain, float("nan"))
    five_days[4:] = (total[5:] - total[:-5]).to(rain.dtype)
    upper_x, lower_n, upper_p = tx90[doy], tn10[doy], pr95[doy]
    out = torch.full((len(years), 15, n_cells), float("nan"), device=tas.device, dtype=torch.float32)
    for i, y in enumerate(years.tolist()):
        m = year == y
        x, n, p = tasmax[m], tasmin[m], rain[m]
        wet = p >= WET
        n_wet = wet.sum(0)
        wet_total = torch.where(wet, p, torch.zeros_like(p)).sum(0)
        values = {
            "FD": (n < 273.15).sum(0),
            "SU": (x > 298.15).sum(0),
            "ID": (x < 273.15).sum(0),
            "TR": (n > 293.15).sum(0),
            "GSL": gsl(tas[m], doy[m]),
            "TXx": x.max(0).values,
            "TNn": n.min(0).values,
            "WSDI": days_in_runs(x > upper_x[m], 6),
            "CSDI": days_in_runs(n < lower_n[m], 6),
            "Rx5day": torch.nan_to_num(five_days[m], nan=-1.0).max(0).values,
            "CDD": longest_run(p < WET),
            "CWD": longest_run(wet),
            "R95p": torch.where(p > upper_p[m], p, torch.zeros_like(p)).sum(0),
            "SDII": torch.where(n_wet > 0, wet_total / n_wet.clamp(min=1), torch.zeros_like(n_wet, dtype=p.dtype)),
            "R10mm": (p >= 10.0).sum(0),
        }
        for k, name in enumerate(INDEX_ORDER):
            out[i, k] = values[name]
    return out


def cell_nnse(truth: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """Score of the competition in each cell, (years, k, cells) -> (k, cells); NaN where the truth hardly varies."""
    variance = truth.var(0, unbiased=False)
    error = ((truth - pred) ** 2).mean(0)
    r2 = torch.where(variance > 1e-6, 1 - error / variance.clamp(min=1e-6), torch.full_like(variance, float("nan")))
    return r2 / (2 - r2)


# --- calendar -----------------------------------------------------------------------------------------------------------------


def by_year(x: torch.Tensor, year_index: torch.Tensor, doy: torch.Tensor, missing: float) -> torch.Tensor:
    """(days, cells) -> (years, 365, cells); 31 December 2100 does not exist and gets the value `missing`."""
    out = torch.full((int(year_index.max().item()) + 1, 365, x.shape[1]), missing, device=x.device, dtype=x.dtype)
    out[year_index, doy] = x
    return out


def monthly_means(x: torch.Tensor, year_index: torch.Tensor, month: torch.Tensor, n_years: int) -> torch.Tensor:
    """(days, cells) -> (years, 12, cells)"""
    key = year_index * 12 + month
    total = torch.zeros((n_years * 12, x.shape[1]), device=x.device, dtype=torch.float64).index_add_(
        0, key, x.to(torch.float64)
    )
    count = torch.zeros(n_years * 12, device=x.device, dtype=torch.float64)
    count = count.index_add_(0, key, torch.ones_like(key, dtype=torch.float64))
    return (total / count.clamp(min=1)[:, None]).reshape(n_years, 12, x.shape[1]).to(x.dtype)


def daily_base(monthly: torch.Tensor, year_index: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
    """Monthly means (years, 12, cells) interpolated between the middles of the months. Early January leans on the
    December of the same year, and late December on its January."""
    length = torch.tensor(MONTH_LENGTH, dtype=torch.float32)
    middle = (torch.cumsum(length, 0) - length / 2 - 0.5).to(monthly.device)  # 0-based day of the year
    day = doy.to(torch.float32)
    before = (torch.searchsorted(middle, day, right=True) - 1) % 12
    after = (before + 1) % 12
    a, b = middle[before], middle[after]
    span = torch.where(b > a, b - a, b - a + 365.0)
    elapsed = torch.where(day >= a, day - a, day - a + 365.0)
    w = (elapsed / span).clamp(0, 1)[:, None]
    return (1 - w) * monthly[year_index, before] + w * monthly[year_index, after]


# --- regressions on the warming level -----------------------------------------------------------------------------------------


def _powers(g: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.ones_like(g), g, g**2], 1).to(torch.float64)


def fit_quadratic(g: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Least-squares fit of y, (years, k), on 1, G, G^2 -> (3, k) in float64.

    "gels" is the only driver on CUDA; the CPU default ("gelsy") returns slightly different solutions from call to call.
    """
    return torch.linalg.lstsq(_powers(g), y.to(torch.float64), driver="gels").solution


def predict_quadratic(coef: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return _powers(g) @ coef
