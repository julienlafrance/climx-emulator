"""Fine-tune TabICL to predict the distribution of daily values given the warming level G.

One task is a land cell, a variable and a month. The model reads days of half of the years, with their G, and is asked
for 999 quantiles at the G of days of the other years; the loss is the pinball loss on the values of these days. Used as
it is, the model follows the year it has just read instead of the effect of G: asking for years that are not in the
context corrects this.

Cells are split 80 / 20 between training and validation. The checkpoint kept is the one with the lowest mean pinball loss on
validation cells (context: even years, query: odd years); a kernel mixture of the same days gives the reference. Rain is
learnt as the cube root of mm/day and scored in mm/day. Needs a GPU and `uv sync --extra tabicl`.

Usage: python -m climx_emulator.inputs.finetune_tabicl temperature|rain --out DIR [--held SCENARIO]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from climx_emulator.config import ROOT
from climx_emulator.data import ARRAYS
from climx_emulator.official import region_mask

SCENARIOS = ["ssp126", "ssp370", "ssp585"]
VARIABLES = {"temperature": ["tas", "tasmax", "tasmin"], "rain": ["pr"]}
BANK = {"temperature": "results/v144_bank_e{}.npz", "rain": "results/v183_bank_pr_e{}.npz"}
UNIT = {"temperature": "K", "rain": "mm/day"}
QUANTILES = np.linspace(0, 1, 1001)[1:-1]
YEAR_LEVELS = np.linspace(0.01, 0.99, 99)
KERNEL = 0.65  # K


def build_bank(path: Path, variables: list[str], every: int) -> None:
    """Daily series of one land cell out of `every`, read once and for all."""
    cells = np.where(region_mask()[0] >= 0)[0][::every]
    arrays = {}
    for s in SCENARIOS:
        with np.load(ARRAYS / s / "time.npz") as f:
            arrays[f"{s}_year"], arrays[f"{s}_month"] = f["year"], f["month"]
        for v in variables:
            x = np.load(ARRAYS / s / f"{v}.npy", mmap_mode="r")
            out = np.empty((len(x), len(cells)), np.float32)
            for first in range(0, 192, 4):
                here = (cells >= first * 288) & (cells < (first + 4) * 288)
                if here.any():
                    rows = np.ascontiguousarray(x[:, first : first + 4, :]).reshape(len(x), -1)
                    out[:, here] = rows[:, cells[here] - first * 288]
            arrays[f"{s}_{v}"] = out
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, cells=cells, **arrays)


class Days:
    """Days of each (variable, month) over the scenarios used for training: values, G, and the year they belong to."""

    def __init__(self, bank: Path, variables: list[str], scenarios: list[str], rain: bool):
        z = np.load(bank)
        self.n_cells = len(z["cells"])
        table = pd.read_csv(ROOT / "data/derived/G_forced.csv")
        warming = {s: table[table.scenario == s].set_index("year")["G"] for s in scenarios}
        self.of = {}
        for v in variables:
            series = {s: z[f"{s}_{v}"] for s in scenarios}
            if rain:
                series = {s: np.cbrt(x.astype(np.float64) * 86400.0).astype(np.float32) for s, x in series.items()}
            for m in range(12):
                x, g, year = [], [], []
                for s in scenarios:
                    keep = z[f"{s}_month"] == m
                    years = z[f"{s}_year"][keep]
                    x.append(series[s][keep])
                    g.append(warming[s].reindex(years).values)
                    year.append(np.array([f"{s}{y}" for y in years]))
                self.of[(v, m)] = (np.concatenate(x), np.concatenate(g).astype(np.float64), np.concatenate(year))
        self.years = np.unique(self.of[(variables[0], 0)][2])


def standardised(x: np.ndarray, least: float) -> tuple[float, float]:
    return x.mean(), max(x.std(), least)


def draw_task(days: Days, cell: int, variable: str, month: int, context_years, query_years, a, rng) -> tuple:
    x, g, year = days.of[(variable, month)]
    x = x[:, cell].astype(np.float64)
    context, query = np.where(np.isin(year, context_years))[0], np.where(np.isin(year, query_years))[0]
    if len(context) > a.context_days:
        context = rng.choice(context, a.context_days, replace=False)
    if len(query) > a.query_days:
        query = rng.choice(query, a.query_days, replace=False)
    (mean, sd), (centre, spread) = standardised(x[context], 1e-6), standardised(g[context], 1e-8)
    features = np.concatenate([(g[context] - centre) / spread, (g[query] - centre) / spread])[:, None]
    return features, (x[context] - mean) / sd, (x[query] - mean) / sd


def draw_batch(days: Days, cells: np.ndarray, variables: list[str], a, rng, device) -> list[torch.Tensor]:
    tasks = []
    half = len(days.years) // 2
    for _ in range(a.batch):
        years = rng.permutation(days.years)
        cell, variable, month = int(rng.choice(cells)), variables[int(rng.integers(len(variables)))], int(rng.integers(12))
        tasks.append(draw_task(days, cell, variable, month, years[:half], years[half:], a, rng))
    return [torch.tensor(np.stack(x), dtype=torch.float32, device=device) for x in zip(*tasks, strict=True)]


def pinball(q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    level = torch.linspace(0, 1, q.shape[-1] + 2, device=q.device)[1:-1]
    gap = y.unsqueeze(-1) - q
    return torch.maximum(level * gap, (level - 1) * gap).mean()


def mean_pinball(quantiles: np.ndarray, days: np.ndarray) -> float:
    gap = days[:, None] - quantiles[None, :]
    return float(np.maximum(QUANTILES * gap, (QUANTILES - 1) * gap).mean())


def weighted_quantiles(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    x, w = x[order], w[order]
    return np.interp(QUANTILES, (np.cumsum(w) - 0.5 * w) / w.sum(), x)


def local_linear(g: np.ndarray, query: np.ndarray) -> np.ndarray:
    distance = g[None, :] - query[:, None]
    w = np.exp(-0.5 * (distance / KERNEL) ** 2)
    s0, s1, s2 = w.sum(1, keepdims=True), (w * distance).sum(1, keepdims=True), (w * distance**2).sum(1, keepdims=True)
    return w * (s2 - distance * s1) / np.maximum(s0 * s2 - s1**2, 1e-12)


@torch.no_grad()
def evaluate(model: torch.nn.Module, days: Days, tasks: list[tuple], rain: bool, device) -> dict[str, float]:
    """Mean pinball loss (half the CRPS) on the days of the odd years (model, kernel mixture), and rms gap to their quantiles
    (model, local regression)."""
    model.eval()
    even, odd = days.years[0::2], days.years[1::2]
    scores = {"loss_tabicl": [], "loss_kernel": [], "w2_tabicl": [], "w2_ll": []}
    for cell, variable, month in tasks:
        x, g, year = days.of[(variable, month)]
        x = x[:, cell].astype(np.float64)
        context = np.where(np.isin(year, even))[0]
        (mean, sd), (centre, spread) = standardised(x[context], 1e-6), standardised(g[context], 1e-8)
        g_of = {y: g[year == y][0] for y in days.years}
        query = np.array([g_of[y] for y in odd])
        features = np.concatenate([(g[context] - centre) / spread, (query - centre) / spread])[None, :, None]
        inputs = [torch.tensor(v, dtype=torch.float32, device=device) for v in (features, ((x[context] - mean) / sd)[None])]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            q = model(*inputs).float()[0].cpu().numpy()
        q = np.sort(q, 1) * sd + mean
        if rain:  # back to mm/day
            q, x = np.clip(q, 0, None) ** 3, np.clip(x, 0, None) ** 3
        of_year = {y: np.quantile(x[year == y], YEAR_LEVELS) for y in days.years}
        ours, kernel = [], []
        for j, y in enumerate(odd):
            truth = x[year == y]
            ours.append(mean_pinball(q[j], truth))
            kernel.append(
                mean_pinball(weighted_quantiles(x[context], np.exp(-0.5 * ((g[context] - query[j]) / KERNEL) ** 2)), truth)
            )
        observed = np.stack([of_year[y] for y in odd])
        model_levels = np.stack([np.interp(YEAR_LEVELS, QUANTILES, row) for row in q])
        weights = local_linear(np.array([g_of[y] for y in even]), query)
        regression = np.maximum.accumulate(weights @ np.stack([of_year[y] for y in even]), axis=1)
        values = np.mean(ours), np.mean(kernel), *(np.sqrt(((z - observed) ** 2).mean()) for z in (model_levels, regression))
        for key, value in zip(scores, values, strict=True):
            scores[key].append(value)
    model.train()
    out = {k: float(np.mean(v)) for k, v in scores.items()}
    out["share_won"] = float(np.mean(np.array(scores["loss_tabicl"]) < np.array(scores["loss_kernel"])))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("kind", choices=list(VARIABLES))
    p.add_argument("--out", required=True)
    p.add_argument("--held", default="final", help="scenario left out of the training; final: none")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16, help="tasks per step")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--context_days", type=int, default=2048)
    p.add_argument("--query_days", type=int, default=256)
    p.add_argument("--every", type=int, default=8, help="one land cell out of this many")
    p.add_argument("--val_every", type=int, default=250)
    p.add_argument("--n_val", type=int, default=480, help="validation tasks")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from tabicl import TabICLRegressor

    out, rain, variables = ROOT / a.out, a.kind == "rain", VARIABLES[a.kind]
    out.mkdir(parents=True, exist_ok=True)
    bank = ROOT / BANK[a.kind].format(a.every)
    if not bank.exists():
        build_bank(bank, variables, a.every)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    days = Days(bank, variables, [s for s in SCENARIOS if s != a.held], rain)
    cells = np.random.default_rng(a.seed).permutation(days.n_cells)
    train, validation = cells[: int(0.8 * len(cells))], cells[int(0.8 * len(cells)) :]
    rng = np.random.default_rng(a.seed + 1)
    tasks = [
        (int(rng.choice(validation)), variables[int(rng.integers(len(variables)))], int(rng.integers(12)))
        for _ in range(a.n_val)
    ]

    loader = TabICLRegressor(n_estimators=1, norm_methods="none", device=a.device, verbose=False)
    loader._resolve_device()
    loader._load_model()
    model = loader.model_.to(device)
    parameters = [q for q in model.parameters() if q.requires_grad]
    optimiser = torch.optim.AdamW(parameters, lr=a.lr)
    # 100 steps of warm-up, then a cosine down to 0
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, a.steps))))
    )

    def report(step: int) -> dict:
        r = evaluate(model, days, tasks, rain, device)
        print(
            f"step {step}: pinball loss {r['loss_tabicl']:.4f} {UNIT[a.kind]}, kernel mixture {r['loss_kernel']:.4f}",
            flush=True,
        )
        return dict(step=step, **r)

    history = [report(0)]
    best = history[0]["loss_tabicl"]
    torch.save(model.state_dict(), out / "best.pt")
    rng = np.random.default_rng(a.seed + 2)
    start = time.time()
    for step in range(1, a.steps + 1):
        features, context, query = draw_batch(days, train, variables, a, rng, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = pinball(model(features, context).float(), query)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimiser.step()
        schedule.step()
        if step % a.val_every == 0 or step == a.steps:
            history.append(report(step))
            if history[-1]["loss_tabicl"] < best:
                best = history[-1]["loss_tabicl"]
                torch.save(model.state_dict(), out / "best.pt")
            (out / "hist.json").write_text(json.dumps({"args": vars(a), "hist": history}, indent=1))
    print(f"best pinball loss {best:.4f} {UNIT[a.kind]}, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
