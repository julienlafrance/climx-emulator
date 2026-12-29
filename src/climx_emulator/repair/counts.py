"""Days beyond a fixed threshold (FD, SU, ID, TR) and annual extremes (TXx, TNn)."""

from __future__ import annotations

import torch

from climx_emulator import indices as I
from climx_emulator.repair import NUDGE, Member, rank

FREEZING, HOT_DAY, WARM_NIGHT = 273.15, 298.15, 293.15  # K
LARGEST_COMPENSATION = 3.0  # K

FD, SU, ID, TR, TXX, TNN = (I.T_ORDER.index(n) for n in ("FD", "SU", "ID", "TR", "TXx", "TNn"))


def gather_small_counts(target: torch.Tensor, typical: torch.Tensor, n_days: torch.Tensor, members: int) -> torch.Tensor:
    """Counts of all members, (members, years, cells), when few days are concentrated in few members.

    typical: mean count of the training years where it is not zero, (cells,). A target of 0.5 day where such years have
    5 days gives 5 days to one member in ten rather than 1 day to one member in two."""
    share = (target / typical.clamp(min=1.0)[None, :]).clamp(max=1.0)
    active = torch.floor(members * share + 0.5).clamp(max=members)
    active = torch.where((target * members >= 0.5) & (active < 1), torch.ones_like(active), active)
    number = torch.arange(members, device=target.device, dtype=target.dtype)[:, None, None]
    place = number - (members - active)[None]  # the last `active` members carry the days
    shared = active.clamp(min=1)[None]
    counts = torch.where(
        place >= 0, torch.floor(target[None] * members / shared + (place + 0.5) / shared), torch.zeros_like(place)
    )
    return torch.minimum(counts, n_days[None])


def compensate(target: torch.Tensor, share: torch.Tensor, value: float) -> torch.Tensor:
    """Extreme of the other members when a `share` of them is held at `value`, so that the mean stays on target."""
    other = (target - share * value) / (1 - share).clamp(min=1e-6)
    return torch.minimum(torch.maximum(other, target - LARGEST_COMPENSATION), target + LARGEST_COMPENSATION)


def move_closest(
    x: torch.Tensor, threshold: float, below: bool, count: torch.Tensor, valid: torch.Tensor, fixed: torch.Tensor
) -> torch.Tensor:
    """Move the days closest to the threshold across it until `count` days are beyond. x: (years, 365, cells)."""
    beyond = ((x < threshold) if below else (x > threshold)) & valid
    lacking = (count - beyond.sum(1).to(count.dtype)).to(torch.int64)
    distance, never = (x - threshold).abs(), torch.full_like(x, float("inf"))
    can_enter = torch.where(valid & ~beyond & ~fixed, distance, never)
    can_leave = torch.where(beyond & ~fixed, distance, never)
    enter = (rank(can_enter) < lacking.clamp(min=0)[:, None, :]) & torch.isfinite(can_enter)
    leave = (rank(can_leave) < (-lacking).clamp(min=0)[:, None, :]) & torch.isfinite(can_leave)
    side = -NUDGE if below else NUDGE
    return torch.where(enter, torch.full_like(x, threshold + side), torch.where(leave, torch.full_like(x, threshold - side), x))


def set_maximum(x: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cap each year at its target and raise its warmest day to it. Also returns the mask of that day."""
    capped = torch.where(valid, torch.minimum(x, target[:, None, :]), x)
    warmest = torch.nan_to_num(capped, nan=-1e9).argmax(1, keepdim=True)
    x = capped.scatter(1, warmest, target[:, None, :])
    first = torch.nan_to_num(x, nan=-1e9).argmax(1, keepdim=True)
    return x, torch.zeros_like(valid).scatter(1, first, True)


def set_minimum(x: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    raised = torch.where(valid, torch.maximum(x, target[:, None, :]), x)
    coldest = torch.nan_to_num(raised, nan=1e9).argmin(1, keepdim=True)
    x = raised.scatter(1, coldest, target[:, None, :])
    first = torch.nan_to_num(x, nan=1e9).argmin(1, keepdim=True)
    return x, torch.zeros_like(valid).scatter(1, first, True)


def repair_counts(
    tasmax: torch.Tensor,
    tasmin: torch.Tensor,
    year_index: torch.Tensor,
    doy: torch.Tensor,
    targets: torch.Tensor,
    member: Member,
    full: torch.Tensor,
    typical: torch.Tensor,
    cool_nights: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """targets: (years, 8, cells). full: (4, cells), True where FD, SU, ID, TR last all year. typical: (2, cells), for
    FD and SU.

    Some targets contradict each other: a target of 0.4 frost day with a TNn of 2 degC. The members with frost then have
    a TNn just below 0 degC and the others a higher one. cool_nights does the same for TNn above 20 degC with a TR below
    365 days."""
    x, n = (I.by_year(v, year_index, doy, float("nan")) for v in (tasmax, tasmin))
    valid = ~torch.isnan(x)
    n_days = valid.sum(1).to(targets.dtype)
    full = {k: full[k][None, :] | (targets[:, k] >= 364.5) for k in (FD, SU, ID, TR)}
    count = {k: torch.where(full[k], n_days, torch.minimum(member.whole(targets[:, k].clamp(min=0)), n_days)) for k in full}
    extreme = {TXX: targets[:, TXX], TNN: targets[:, TNN]}

    for k, row, j, beyond in ((FD, 0, TNN, FREEZING - NUDGE), (SU, 1, TXX, HOT_DAY + NUDGE)):
        t = targets[:, j]
        wanted = torch.nan_to_num(targets[:, k]).clamp(min=0)
        counts = gather_small_counts(wanted, typical[row], n_days, member.size)
        share = (counts >= 1).to(targets.dtype).mean(0)
        conflict = torch.isfinite(t) & (wanted > 0) & ((t > FREEZING) if k == FD else (t < HOT_DAY)) & ~full[k]
        reaches = counts[member.number] >= 1
        value = torch.where(reaches, torch.full_like(t, beyond), compensate(t, share, beyond))
        value = torch.minimum(torch.maximum(value, t - LARGEST_COMPENSATION), t + LARGEST_COMPENSATION)
        extreme[j] = torch.where(conflict & (share > 0) & (share < 1), value, t)
        count[k] = torch.where(conflict, counts[member.number], count[k])

    if cool_nights:
        t = targets[:, TNN]
        number = torch.arange(member.size, device=x.device, dtype=targets.dtype)[:, None, None]
        nights = torch.minimum(torch.floor(targets[:, TR].clamp(min=0)[None] + (number + 0.5) / member.size), n_days[None])
        cool = torch.where(full[TR][None], torch.zeros_like(nights, dtype=torch.bool), nights < n_days[None])
        share = cool.to(targets.dtype).mean(0)
        conflict = torch.isfinite(t) & (t > WARM_NIGHT) & (share > 0) & (share < 1) & ~cool[member.number] & (extreme[TNN] == t)
        extreme[TNN] = torch.where(conflict, compensate(t, share, WARM_NIGHT - NUDGE), extreme[TNN])

    x, warmest = set_maximum(x, extreme[TXX].to(x.dtype), valid)
    n, coldest = set_minimum(n, extreme[TNN].to(n.dtype), valid)
    n = move_closest(n, FREEZING, True, count[FD], valid, coldest)
    x = move_closest(x, HOT_DAY, False, count[SU], valid, warmest)
    x = move_closest(x, FREEZING, True, count[ID], valid, warmest)
    n = move_closest(n, WARM_NIGHT, False, count[TR], valid, coldest)
    return x[year_index, doy], n[year_index, doy]
