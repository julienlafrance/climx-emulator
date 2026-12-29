"""Exact repairs of one member: each index reaches the value drawn for this member, at the smallest cost found.

An index such as a count of days is an integer in any daily series, while its target is a real number. Member m of K aims at
floor(target + (m + 1/2) / K), so that the mean over the members is the target, to 1 / (2K).

Order of the repairs: counts and extremes, spells, growing season, rain. Each one leaves alone the indices set before it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

NUDGE = 0.05  # K or mm/day: a day moved across a threshold is placed this far on the other side


@dataclass(frozen=True)
class Member:
    number: int  # 0 to size - 1
    size: int  # members in the ensemble

    @property
    def offset(self) -> float:
        return (self.number + 0.5) / self.size

    def whole(self, target: torch.Tensor) -> torch.Tensor:
        return torch.floor(target + self.offset)

    def spell(self, target: torch.Tensor, length: int = 6) -> torch.Tensor:
        """Whole target of an index that is either 0 or at least `length` days (WSDI, CSDI, GSL).

        Below `length`, only some members get a spell. Its lengths add up to round(K x target); when even one spell is
        too much, the first member gets it if the target is at least length / (2K)."""
        small = target < length
        total = torch.round(self.size * target)
        carriers = torch.floor(self.size * target / length)
        base = torch.floor(total / carriers.clamp(min=1))
        number = torch.full_like(target, float(self.number))
        days = torch.where(number < total - base * carriers, base + 1, base).clamp(min=float(length))
        zero, shortest = torch.zeros_like(target), torch.full_like(target, float(length))
        alone = torch.where((target >= length / (2 * self.size)) & (self.number == 0), shortest, zero)
        shared = torch.where(carriers >= 1, torch.where(number < carriers, days, zero), alone)
        return torch.where(small, shared, self.whole(target))


def run_lengths(mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Length of the run of True that ends on each day, 0 on False."""
    count = torch.cumsum(mask.to(torch.int32), dim)
    return count - torch.cummax(torch.where(mask, torch.zeros_like(count), count), dim).values


def rank(key: torch.Tensor) -> torch.Tensor:
    """Rank of each day within its year, smallest key first. key: (years, 365, cells)."""
    day = torch.arange(key.shape[1], device=key.device)[None, :, None].expand(key.shape).contiguous()
    return torch.empty_like(day).scatter_(1, key.argsort(1), day)
