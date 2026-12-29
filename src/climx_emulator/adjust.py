"""Smooth changes of the daily fields, shared by all members, that bring the indices close to their targets.

Counts and spells are not differentiable, so gradient steps act on softened versions of the indices: a sigmoid in place of each
threshold, a soft maximum in place of each extreme. The exact repairs (climx_emulator.repair) finish the work.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from climx_emulator import indices as I
from climx_emulator.repair.rain import set_spells

COUNTS = [i for i, n in enumerate(I.T_ORDER) if n not in ("TXx", "TNn")]
# least standard deviation used to weigh each index: 1 day, 0.25 K for extremes, 2 days for spells
SIGMA_FLOOR = [1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 2.0, 2.0]
SOFTNESS_K = [0.6, 0.4, 0.25, 0.15]  # width of the thresholds, in K, over the four quarters of the descent


def _soft_spell_days(inside: torch.Tensor, length: int = 6) -> torch.Tensor:
    """Soft number of days that belong to a run of at least `length` days. inside: (years, 365, cells) in (0, 1)."""
    n_years, n_days, n_cells = inside.shape
    zero = torch.zeros((n_years, 1, n_cells), device=inside.device, dtype=inside.dtype)
    log_inside = torch.cat([zero, torch.cumsum(torch.log(inside.clamp(min=1e-6)), 1)], 1)
    log_full = log_inside[:, length:] - log_inside[:, :-length]  # window starting on each day entirely inside
    log_not_full = torch.cat([zero, torch.cumsum(torch.log((1 - torch.exp(log_full)).clamp(min=1e-6)), 1)], 1)
    day = torch.arange(n_days, device=inside.device)
    last = torch.minimum(day, torch.tensor(log_full.shape[1] - 1, device=inside.device)) + 1
    first = torch.minimum((day - length + 1).clamp(min=0), last)
    return (1 - torch.exp(log_not_full[:, last] - log_not_full[:, first])).sum(1)


def soft_temperature_indices(
    tasmax: torch.Tensor, tasmin: torch.Tensor, tx90: torch.Tensor, tn10: torch.Tensor, softness: float
) -> torch.Tensor:
    """(years, 365, cells) in K -> (years, 8, cells), order T_ORDER."""
    return torch.stack(
        [
            torch.sigmoid((273.15 - tasmin) / softness).sum(1),
            torch.sigmoid((tasmax - 298.15) / softness).sum(1),
            torch.sigmoid((273.15 - tasmax) / softness).sum(1),
            torch.sigmoid((tasmin - 293.15) / softness).sum(1),
            softness * torch.logsumexp(tasmax / softness, dim=1),
            -softness * torch.logsumexp(-tasmin / softness, dim=1),
            _soft_spell_days(torch.sigmoid((tasmax - tx90) / softness)),
            _soft_spell_days(torch.sigmoid((tn10 - tasmin) / softness)),
        ],
        1,
    )


def adjust_temperature(
    tas: torch.Tensor,
    tasmax: torch.Tensor,
    tasmin: torch.Tensor,
    year_index: torch.Tensor,
    doy: torch.Tensor,
    tx90: torch.Tensor,
    tn10: torch.Tensor,
    targets: torch.Tensor,
    sigma: torch.Tensor,
    steps: int,
    penalty: float,
    rate: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shift tasmax and tasmin day by day towards the 8 temperature targets; tas follows their mean shift.

    A cell keeps the change only if its exact indices come closer to the targets.
    """
    x0, n0 = (I.by_year(v, year_index, doy, float("nan")) for v in (tasmax, tasmin))
    missing = torch.isnan(x0)  # 31 December 2100
    x0, n0 = (torch.where(missing, torch.full_like(v, 273.15), v) for v in (x0, n0))
    upper, lower = tx90[None].expand_as(x0), tn10[None].expand_as(n0)
    targets = targets.clone()
    targets[:, COUNTS] = targets[:, COUNTS].clamp(min=0.0)
    # an index that is almost always 0 would otherwise take over: ignore it
    rare = torch.zeros(sigma.shape, dtype=torch.bool, device=sigma.device)
    rare[COUNTS] = targets[:, COUNTS].mean(0) < 1.0
    sigma = torch.maximum(sigma, torch.tensor(SIGMA_FLOOR, device=sigma.device)[:, None])
    weight = torch.where(rare, torch.zeros_like(sigma), 1.0 / sigma)[None]

    dx, dn = torch.zeros_like(x0, requires_grad=True), torch.zeros_like(n0, requires_grad=True)
    optimiser = torch.optim.Adam([dx, dn], lr=rate)
    for i in range(steps):
        softness = SOFTNESS_K[min(i * len(SOFTNESS_K) // steps, len(SOFTNESS_K) - 1)]
        reached = soft_temperature_indices(x0 + dx, n0 + dn, upper, lower, softness)
        loss = (((reached - targets) * weight) ** 2).mean() + penalty * (dx**2 + dn**2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

    with torch.no_grad():
        new_x, new_n = (x0 + dx)[year_index, doy], (n0 + dn)[year_index, doy]
        new_x = torch.maximum(new_x, new_n)
        new_t = tas + ((dx + dn) / 2)[year_index, doy]
        new_t = torch.minimum(torch.maximum(new_t, new_n), new_x)

        def distance(t: torch.Tensor, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            no_rain, no_limit = torch.zeros_like(t), torch.full_like(tx90, 1e9)
            exact = I.compute_indices(t, x, n, no_rain, year_index, doy, tx90, tn10, no_limit)[:, I.T_ROWS]
            return (((exact - targets) * weight) ** 2).mean((0, 1))

        closer = (distance(new_t, new_x, new_n) < distance(tas, tasmax, tasmin))[None, :]
        return torch.where(closer, new_t, tas), torch.where(closer, new_x, tasmax), torch.where(closer, new_n, tasmin)


def soft_rain_indices(rain: torch.Tensor, pr95: torch.Tensor, softness: float, softness_max: float) -> torch.Tensor:
    """(years, 365, cells) in mm/day -> (years, 6, cells), order PR_ORDER. CDD and CWD are left at 0: they are already exact."""
    wet = torch.sigmoid((rain - I.WET) / softness)
    r10mm = torch.sigmoid((rain - 10.0) / softness).sum(1)
    sdii = (rain * wet).sum(1) / (wet.sum(1) + 1e-3)
    r95p = (rain * torch.sigmoid((rain - pr95) / softness)).sum(1)
    five_days = F.avg_pool1d(rain.permute(0, 2, 1), kernel_size=5, stride=1) * 5.0
    rx5day = softness_max * torch.logsumexp(five_days / softness_max, dim=2)
    exact = torch.zeros_like(rx5day)
    return torch.stack([rx5day, exact, exact, r95p, sdii, r10mm], 1)


def adjust_rain(
    pr: torch.Tensor,
    year_index: torch.Tensor,
    doy: torch.Tensor,
    pr95: torch.Tensor,
    targets: torch.Tensor,
    sigma: torch.Tensor,
    steps: int,
    penalty: float,
    rate: float = 0.03,
) -> torch.Tensor:
    """Set the longest dry and wet spells, then scale the amounts of the wet days; dry days do not change any more."""
    rain = I.by_year((pr * I.MM_DAY).clamp(min=0), year_index, doy, 0.0)
    rain = set_spells(rain, dry=targets[:, 1], wet=targets[:, 2])
    weight = (1.0 / sigma.clamp(min=1e-3))[None].clone()
    weight[:, [I.PR_ORDER.index("CDD"), I.PR_ORDER.index("CWD")]] = 0.0
    upper, wet = pr95[None].expand_as(rain), rain >= I.WET
    log_factor = torch.zeros_like(rain, requires_grad=True)

    def scaled() -> torch.Tensor:
        return torch.where(wet, (I.WET + (rain - I.WET) * torch.exp(log_factor)).clamp(min=I.WET), rain)

    optimiser = torch.optim.Adam([log_factor], lr=rate)
    for i in range(steps):
        softness = (0.1, 1.0) if i < steps // 2 else (0.05, 0.5)
        gap = (soft_rain_indices(scaled(), upper, *softness) - targets) * weight
        loss = (gap**2).mean() + penalty * (log_factor**2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        return scaled()[year_index, doy] / I.MM_DAY
