"""Pattern scaling by quantiles and quantile-delta mapping.

For each variable, month, level and cell, the empirical quantiles of the daily values are taken year by year; elsewhere
they are regressed on the warming level G. A day x is then located at its level in the quantiles expected at the G of
its own year, and moved by the difference between the quantiles expected at the new G and those ones at this level.
Beyond the outer levels, the difference at the outer level applies."""

from __future__ import annotations

import torch

from climx_emulator.indices import MONTH_LENGTH

LEVELS = torch.tensor([0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995])


def monthly_quantiles(
    x: torch.Tensor, year_index: torch.Tensor, month: torch.Tensor, doy: torch.Tensor, n_years: int
) -> torch.Tensor:
    """(days, cells) -> (years, 12, levels, cells): empirical quantiles of each month, linear between two days."""
    n_cells = x.shape[1]
    levels = LEVELS.to(x.device)
    out = torch.empty((n_years, 12, len(LEVELS), n_cells), device=x.device, dtype=torch.float32)
    first_day = 0
    for m, n_days in enumerate(MONTH_LENGTH):
        in_month = month == m
        position = (doy[in_month] - first_day).clamp(0, n_days - 1)
        days = torch.full((n_years, n_days, n_cells), float("nan"), device=x.device, dtype=torch.float32)
        days[year_index[in_month], position] = x[in_month].float()
        ordered, _ = torch.sort(days, 1)  # missing days come last
        last = (~torch.isnan(days)).sum(1)[:, None, :] - 1
        rank = levels[None, :, None] * last.float()
        low = torch.floor(rank).long().clamp(min=0)
        high = torch.minimum(low + 1, last.clamp(min=0))
        low = torch.minimum(low, high)
        part = (rank - low.float()).clamp(0, 1)
        below = torch.gather(ordered, 1, low)
        out[:, m] = below + part * (torch.gather(ordered, 1, high) - below)
        first_day += n_days
    return out


def map_days(x: torch.Tensor, own: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """x: (days, cells); own, new: quantiles expected for the month of each day, (days, levels, cells)."""
    x = x.float()
    outer = own.shape[1] - 2
    k = (x[:, None, :] >= own).sum(1) - 1  # level just below each day, -1 under the lowest one
    kc = k.clamp(0, outer)

    def at(q: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return torch.gather(q, 1, i[:, None, :])[:, 0]

    low, high = at(own, kc), at(own, kc + 1)
    move_low, move_high = at(new, kc) - low, at(new, kc + 1) - high
    part = ((x - low) / (high - low).clamp(min=1e-9)).clamp(0, 1)
    inside = (k >= 0) & (k <= outer)
    beyond = torch.where(k < 0, move_low, move_high)
    return x + torch.where(inside, (1 - part) * move_low + part * move_high, beyond)
