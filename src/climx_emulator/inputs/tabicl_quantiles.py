"""Monthly quantiles of daily values given the warming level G, predicted by a fine-tuned TabICL model.

For each month and land cell the model reads the days of half of the donor years, with their G, and predicts quantiles
at the G of the other years (they never see themselves) and on the grid of G used by the chain, where the two halves are
averaged. Sea cells are NaN: the chain keeps its own quantiles there. One file per block. Needs a GPU and `uv sync
--extra tabicl`.

Usage: python -m climx_emulator.inputs.tabicl_quantiles temperature|rain BLOCK,BLOCK,... --ckpt FILE --out DIR
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from climx_emulator import data
from climx_emulator.config import ROOT
from climx_emulator.official import region_mask
from climx_emulator.quantile_mapping import LEVELS
from climx_emulator.transport import RAIN_LEVELS

VARIABLES = {"temperature": ["tasmax", "tasmin"], "rain": ["pr"]}
ALL_VARIABLES = {"temperature": ["tas", "tasmax", "tasmin"], "rain": ["pr"]}
ROWS = 4  # latitude rows per block, as in the chain
BATCH = 32  # cells


def load_model(checkpoint: str, device: str) -> torch.nn.Module:
    from tabicl import TabICLRegressor

    loader = TabICLRegressor(n_estimators=1, norm_methods="none", device=device, verbose=False)
    loader._resolve_device()
    loader._load_model()
    model = loader.model_.to(device)
    model.load_state_dict(torch.load(ROOT / checkpoint, map_location=device))
    return model.eval()


class Predictor:
    """Quantiles at chosen levels from the 999 evenly spaced quantiles given by the model."""

    def __init__(self, model: torch.nn.Module, levels: torch.Tensor):
        self.model = model
        given = torch.linspace(0, 1, 1001, device=levels.device, dtype=torch.float64)[1:-1]
        self.above = torch.searchsorted(given, levels).clamp(1, 998)
        self.part = (levels - given[self.above - 1]) / (given[self.above] - given[self.above - 1])

    def __call__(self, g: torch.Tensor, x: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """g: (days,), x: (days, cells), query: (q,) -> (cells, q, levels)."""
        centre, spread = g.mean(), g.std().clamp(min=1e-8)
        mean, sd = x.mean(0), x.std(0).clamp(min=1e-6)
        features = torch.cat([(g - centre) / spread, (query - centre) / spread]).float()[None, :, None]
        out = []
        for first in range(0, x.shape[1], BATCH):
            cells = slice(first, first + BATCH)
            values = ((x[:, cells] - mean[cells]) / sd[cells]).T.float().contiguous()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                q = self.model(features.expand(len(values), -1, -1).contiguous(), values).float()
            q = torch.sort(q.double(), -1).values
            q = q[..., self.above - 1] * (1 - self.part) + q[..., self.above] * self.part
            out.append(q * sd[cells][:, None, None] + mean[cells][:, None, None])
        return torch.cat(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("kind", choices=list(VARIABLES))
    p.add_argument("blocks")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--grid", type=int, default=25)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--G_shift", type=float, default=0.0)
    p.add_argument("--G_corr", default="")
    a = p.parse_args()

    device = torch.device(a.device)
    rain = a.kind == "rain"
    levels = torch.tensor(RAIN_LEVELS, device=device, dtype=torch.float64) if rain else LEVELS.to(device).double()
    predict = Predictor(load_model(a.ckpt, a.device), levels)
    table = data.warming_levels(a.G_corr)
    scenarios = ["ssp126", "ssp370", "ssp585"]
    periods = [data.make_period(data.time_axis(s), table, s, False, device) for s in scenarios]
    years = np.arange(2015, 2101)
    target = torch.as_tensor(table["ssp245"].reindex(years).to_numpy(copy=True), device=device, dtype=torch.float32) + a.G_shift
    if a.G_corr:
        target = target + torch.as_tensor(
            table["correction"].reindex(years).to_numpy(copy=True), device=device, dtype=torch.float32
        )
    offsets = np.cumsum([0] + [len(q.years) for q in periods])
    year_index = torch.cat([q.year_index + int(o) for q, o in zip(periods, offsets[:-1], strict=True)])
    month = torch.cat([q.month for q in periods])
    donors = torch.cat([q.warming for q in periods])
    reached = torch.cat([donors, target])
    grid = torch.linspace(float(reached.min()), float(reached.max()), a.grid, device=device)
    n = len(donors)
    even = torch.arange(n, device=device) % 2 == 0
    mask = region_mask()[0]

    for block in (int(b) for b in a.blocks.split(",")):
        start = time.time()
        rows = slice(block * ROWS, (block + 1) * ROWS)
        n_cells = ROWS * 288
        land = np.where(mask[rows.start * 288 : rows.stop * 288] >= 0)[0]
        arrays = {"g_d": donors.cpu().numpy(), "g_grid": grid.cpu().numpy(), "land": land}
        for v in ALL_VARIABLES[a.kind]:
            shapes = {"Qd": (n, 12, len(levels), n_cells), "Qg": (a.grid, 12, len(levels), n_cells)}
            arrays |= {f"{k}_{v}": np.full(shape, np.nan, np.float32) for k, shape in shapes.items()}
            if v not in VARIABLES[a.kind]:
                continue  # left missing: the chain keeps its own quantiles
            x = torch.cat([torch.as_tensor(data.read_rows(s, v, rows)[:, land], device=device) for s in scenarios]).double()
            if rain:
                x = torch.pow((x * 86400.0).clamp(min=0), 1.0 / 3.0)  # cube root of mm/day, as in the fine-tuning
            own = torch.zeros((n, 12, len(levels), len(land)), device=device, dtype=torch.float64)
            on_grid = torch.zeros((a.grid, 12, len(levels), len(land)), device=device, dtype=torch.float64)
            for m in range(12):
                days = (month == m).nonzero(as_tuple=True)[0]
                for half in (True, False):
                    context = days[even[year_index[days]] == half]
                    others = torch.nonzero(even != half).flatten()
                    query = torch.cat([donors.double()[others], grid.double()])
                    q = predict(donors.double()[year_index[context]], x[context], query).permute(1, 2, 0)
                    own[others, m] = q[: len(others)]
                    on_grid[:, m] += 0.5 * q[len(others) :]
            if rain:
                own, on_grid = (q.clamp(min=0) ** 3 / 86400.0 for q in (own, on_grid))
            arrays[f"Qd_{v}"][..., land], arrays[f"Qg_{v}"][..., land] = (
                own.float().cpu().numpy(),
                on_grid.float().cpu().numpy(),
            )
        data.save_npz(ROOT / a.out / f"blk_{block:02d}.npz", **arrays)
        print(f"block {block}: {len(land)} land cells, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
