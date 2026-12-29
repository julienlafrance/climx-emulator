"""What one block learns from the training scenarios: thresholds, indices, and the template year of each cell.

A template is a real training year. Its daily departures from the monthly means are kept, and the monthly means are
replaced by those expected at another warming level: this gives daily fields with realistic weather for any G."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from climx_emulator import indices as I
from climx_emulator.data import Scenario

EVALUATION_STRIDE = 6  # candidates are compared on one training year in six
GROUP_VARIABLES = {"T": ["tas", "tasmax", "tasmin"], "P": ["pr"]}
GROUP_INDICES = {"T": [n for n in I.INDEX_ORDER if n not in I.PR_ORDER], "P": I.PR_ORDER}

Fields = dict[str, torch.Tensor]


@dataclass
class Thresholds:
    """1961-1990 percentiles per calendar day, (365, cells): tasmax 90 and tasmin 10 in K, precipitation 95 in mm/day."""

    tx90: torch.Tensor
    tn10: torch.Tensor
    pr95: torch.Tensor

    @classmethod
    def of(cls, historical: Scenario) -> Thresholds:
        base = (historical.year >= 1961) & (historical.year <= 1990)
        doy = historical.doy[base]
        tasmax, tasmin, pr = (historical.fields[v][base] for v in ("tasmax", "tasmin", "pr"))
        return cls(
            tx90=I.percentile_doy(tasmax, doy, 90.0).float(),
            tn10=I.percentile_doy(tasmin, doy, 10.0).float(),
            pr95=(I.percentile_doy(pr, doy, 95.0) * I.MM_DAY).float(),
        )

    def indices(self, fields: Fields, year: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
        """The 15 annual indices of daily fields -> (years, 15, cells)."""
        return I.compute_indices(*(fields[v] for v in I.VARIABLES), year, doy, self.tx90, self.tn10, self.pr95)


@dataclass
class Training:
    """The training years of all scenarios, one after the other along the first axis."""

    scenarios: dict[str, Scenario]
    thresholds: Thresholds
    indices: torch.Tensor  # (years, 15, cells)
    warming: torch.Tensor  # (years,)
    monthly: Fields  # variable -> monthly means (years, 12, cells)
    offsets: np.ndarray  # first row of each scenario, then the total

    @classmethod
    def of(cls, scenarios: dict[str, Scenario]) -> Training:
        thresholds = Thresholds.of(scenarios["historical"])
        runs = list(scenarios.values())
        monthly = {
            v: torch.cat([I.monthly_means(s.fields[v], s.year_index, s.month, len(s.years)) for s in runs], 0)
            for v in I.VARIABLES
        }
        return cls(
            scenarios=scenarios,
            thresholds=thresholds,
            indices=torch.cat([thresholds.indices(s.fields, s.year, s.doy) for s in runs], 0),
            warming=torch.cat([s.warming for s in runs]),
            monthly=monthly,
            offsets=np.cumsum([0] + [len(s.years) for s in runs]),
        )

    def rows(self, name: str) -> slice:
        i = list(self.scenarios).index(name)
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))

    @property
    def projections(self) -> dict[str, Scenario]:
        """The training scenarios of the 21st century."""
        return {name: s for name, s in self.scenarios.items() if name != "historical"}

    def projection_rows(self, skip_last: int = 0) -> torch.Tensor:
        """Mask of the 21st-century years. skip_last=1 leaves out 2100, which has 364 days."""
        mask = torch.zeros(len(self.warming), dtype=torch.bool, device=self.warming.device)
        for name in self.projections:
            r = self.rows(name)
            mask[r.start : r.stop - skip_last] = True
        return mask


class Templates:
    """Daily departures of every training year, and the fits that move them to another warming level."""

    def __init__(self, training: Training):
        self.monthly_fit = {v: I.fit_quadratic(training.warming, training.monthly[v].flatten(1)) for v in I.VARIABLES}
        self.departures = {}
        for v in I.VARIABLES:
            parts = [self._departures(s, v, training.monthly[v][training.rows(name)]) for name, s in training.scenarios.items()]
            self.departures[v] = torch.cat(parts, 0)

    @staticmethod
    def _departures(s: Scenario, v: str, monthly: torch.Tensor) -> torch.Tensor:
        """(years, 365, cells): difference from the monthly means for temperature, ratio for rain."""
        base, x = I.daily_base(monthly, s.year_index, s.doy), s.fields[v]
        departure = torch.where(base > 0, x / base.clamp(min=1e-30), torch.zeros_like(x)) if v == "pr" else x - base
        out = I.by_year(departure, s.year_index, s.doy, float("nan"))
        short = torch.isnan(out[:, 364, 0])  # 2100 stops on 30 December: repeat that day
        out[short, 364] = out[short, 363]
        return out

    def at(self, warming: torch.Tensor, chosen: Fields, year_index: torch.Tensor, doy: torch.Tensor) -> Fields:
        """Daily fields at the given warming levels, from the training year `chosen` for each variable and cell."""
        n_cells = self.departures["pr"].shape[2]
        cell = torch.arange(n_cells, device=warming.device)
        out = {}
        for v in I.VARIABLES:
            monthly = I.predict_quadratic(self.monthly_fit[v], warming).reshape(len(warming), 12, n_cells).to(torch.float32)
            base = I.daily_base(monthly, year_index, doy)
            departure = self.departures[v][chosen[v], :, cell].T[doy]
            out[v] = base.clamp(min=0) * departure if v == "pr" else base + departure
        return out


@dataclass
class Choice:
    """Template retained in each cell, for temperature (T) and rain (P)."""

    years: Fields  # variable -> row of the training year, (cells,)
    rank: Fields  # group -> rank of the retained candidate, (cells,)
    score: Fields  # group -> score of each candidate, (candidates, cells)


def _every_nth_year(s: Scenario, truth: torch.Tensor) -> dict:
    keep = np.zeros(len(s.years), bool)
    keep[::EVALUATION_STRIDE] = True
    keep = torch.as_tensor(keep, device=s.year.device)
    days = keep[s.year_index]
    position = torch.cumsum(keep, 0) - 1  # row of each kept year among the kept years
    calendar = {"year_index": position[s.year_index[days]], "doy": s.doy[days]}
    return {"warming": s.warming[keep], "calendar": calendar, "year": s.year[days], "truth": truth[keep]}


def choose_templates(training: Training, templates: Templates, residual_share: torch.Tensor, candidates: int) -> Choice:
    """Keep, per cell, the training year whose moved copy reproduces the indices of the other training years best.

    residual_share: squared standardised residual of each training year, (years, 15, cells). The `candidates` years
    closest to the forced response are tried; the score is the competition metric per cell, summed over the indices of
    the group."""
    n_cells = training.indices.shape[2]
    device = training.indices.device
    index_rows = {g: [I.INDEX_ORDER.index(name) for name in names] for g, names in GROUP_INDICES.items()}
    closest = {g: torch.argsort(residual_share[:, k].sum(1), 0)[:candidates] for g, k in index_rows.items()}
    score = {g: torch.zeros((candidates, n_cells), device=device, dtype=torch.float64) for g in index_rows}
    samples = [_every_nth_year(s, training.indices[training.rows(name)]) for name, s in training.scenarios.items()]

    def per_variable(by_group: Fields) -> Fields:
        return {v: by_group[g] for g, variables in GROUP_VARIABLES.items() for v in variables}

    for r in range(candidates):
        chosen = per_variable({g: closest[g][r] for g in index_rows})
        total = torch.zeros((15, n_cells), device=device, dtype=torch.float64)
        count = torch.zeros_like(total)
        for sample in samples:
            fields = templates.at(sample["warming"], chosen, **sample["calendar"])
            value = I.cell_nnse(sample["truth"], training.thresholds.indices(fields, sample["year"], sample["calendar"]["doy"]))
            scored = torch.isfinite(value)  # a constant truth is not scored
            total[scored] += value[scored].to(torch.float64)
            count[scored] += 1
        mean = torch.where(count > 0, total / count.clamp(min=1), torch.zeros_like(total))
        for g, k in index_rows.items():
            score[g][r] = mean[k].sum(0)
    rank = {g: score[g].argmax(0) for g in index_rows}
    cells = torch.arange(n_cells, device=device)
    return Choice(years=per_variable({g: closest[g][rank[g], cells] for g in index_rows}), rank=rank, score=score)
