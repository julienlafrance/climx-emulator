"""Emulate the annual climate-extreme indices of one scenario, block of latitude rows by block.

For each block: read the daily fields of the training scenarios, choose a template year per cell, set the target of
every index, then build daily fields that reach these targets and compute the indices on them. One file per block:
results/full_gpu/<tag>/blk_XX.npz.

Options: see recipes/final.toml, run by climx_emulator.run_recipe.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from climx_emulator import data
from climx_emulator import indices as I
from climx_emulator.config import ROOT
from climx_emulator.indices import PR_ORDER, T_ORDER
from climx_emulator.members import mean_indices
from climx_emulator.targets import Maps, Targets, build_targets
from climx_emulator.training import Choice, Fields, Templates, Training, choose_templates


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """The defaults are the settings of the submission; the files it reads are given by the recipe."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    run = p.add_argument_group("run")
    run.add_argument("--tag", default="run", help="name of the output folder")
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--blocks", default="0:48:1", help="start:stop:step")
    run.add_argument("--rows", type=int, default=4, help="latitude rows per block")
    run.add_argument("--scenarios", default="historical,ssp126,ssp370,ssp585", help="training scenarios")
    run.add_argument("--holdout", default="", help="predict this scenario, trained on the others, instead of ssp245")
    run.add_argument("--indices_only", action="store_true", help="write the indices of the training years and stop there")
    run.add_argument("--save_daily", action="store_true", help="write the daily fields of every member")

    files = p.add_argument_group("optional files, relative to CLIMX_ROOT")
    files.add_argument(
        "--warming_correction", default="", help="CSV (year, dG) added to the warming level of the predicted years"
    )
    files.add_argument("--rain_analogues", default="", help="rain targets of analogue cells")
    files.add_argument("--target_changes", default="", help="corrections added to the rain and temperature targets")
    files.add_argument("--regime_map", default="", help="weight, per cell, of the constant quantile bandwidth")
    files.add_argument("--tabicl_temperature", default="", help="TabICL quantiles of temperature, one file per block")
    files.add_argument("--tabicl_rain", default="", help="TabICL quantiles of rain, one file per block")

    template = p.add_argument_group("template year")
    template.add_argument("--candidates", type=int, default=12, help="candidate years tried in each cell")

    target = p.add_argument_group("targets: forced response")
    target.add_argument("--bandwidth", type=float, default=0.65, help="bandwidth in K of the local regression on G")
    target.add_argument("--averaged", default="FD,ID,GSL,TXx,TNn,CSDI", help="indices averaged with two other regressions")
    target.add_argument("--rain_analogues_weight", type=float, default=0.25, help="weight of the analogue cells")
    target.add_argument("--memory", type=float, default=0.5, help="memory of the initial state in 2015")
    target.add_argument("--memory_indices", default="FD,SU,TR,GSL,TXx,TNn,WSDI", help="indices that receive this memory")
    target.add_argument("--score_correction", type=float, default=2.0, help="strength of the correction for the score")
    target.add_argument("--score_shrinkage", type=float, default=0.5, help="its part that shrinks noisy trends")

    moved = p.add_argument_group("targets: training years moved to the same G")
    moved.add_argument(
        "--transport_weights", default="SU:1,TR:1,WSDI:1,TXx:0.5,TNn:0.75,GSL:0.5,CSDI:0.5", help="weight per index"
    )
    moved.add_argument(
        "--transport_weights_regime", default="GSL:0.667,TXx:0.667", help="weight where the map of regimes is not zero"
    )
    moved.add_argument("--transport_weight_rain", type=float, default=0.5, help="weight for the rain indices")
    moved.add_argument("--grid", type=int, default=25, help="number of values of G computed, then interpolated")
    moved.add_argument(
        "--quantile_bandwidth", type=float, default=0.65, help="bandwidth in K of the quantiles, at the lowest G"
    )
    moved.add_argument("--quantile_bandwidth_high", type=float, default=1.5, help="the same at higher G")
    moved.add_argument("--quantile_ramp", default="0.45,0.75", help="where it changes, in K above the lowest G")
    moved.add_argument(
        "--quantile_bandwidth_regime", type=float, default=1.0, help="constant bandwidth in K used with the map of regimes"
    )
    moved.add_argument("--history_from", type=int, default=1980, help="first historical donor year")
    moved.add_argument("--history_indices", default="TXx,GSL", help="indices computed with historical donors")
    moved.add_argument("--history_indices_partial", default="TNn", help="the same, for the part that does not come from TabICL")
    moved.add_argument("--tabicl_weight", type=float, default=0.5, help="weight of the TabICL quantiles, temperature")
    moved.add_argument("--tabicl_indices", default="SU,TR,TNn,CSDI", help="indices that use them")
    moved.add_argument("--tabicl_weight_rain", type=float, default=0.5, help="weight of the TabICL quantiles, rain")

    fields = p.add_argument_group("daily fields")
    fields.add_argument("--members", type=int, default=64, help="number of members")
    fields.add_argument("--temperature_steps", type=int, default=150, help="gradient steps, temperature")
    fields.add_argument(
        "--temperature_penalty", type=float, default=0.3, help="penalty on the size of the changes, temperature"
    )
    fields.add_argument("--rain_steps", type=int, default=120, help="gradient steps, wet-day amounts")
    fields.add_argument("--rain_penalty", type=float, default=0.3, help="penalty on the size of the changes, wet-day amounts")
    fields.add_argument(
        "--full_year_share", type=float, default=0.9, help="share of full years above which an index is set to 365 days"
    )
    fields.add_argument(
        "--cool_nights", action="store_true", help="give TNn a target per member where some have a night below 20 degC"
    )
    fields.add_argument(
        "--spell_iterations", type=int, default=400, help="extra iterations for the years whose spells are not exact"
    )
    fields.add_argument("--spell_change", type=float, default=20.0, help="largest change of a day, in K, to repair spells")
    fields.add_argument("--season_change", type=float, default=8.0, help="the same for the growing season")
    fields.add_argument("--rain_rounds", type=int, default=2, help="rounds of the exact adjustment of rain amounts")
    fields.add_argument("--rain_bisections", type=int, default=18, help="bisections per factor in each round")
    fields.add_argument("--rain_tolerance", type=float, default=0.03, help="relative miss above which a year keeps its field")
    return p.parse_args(argv)


class MapFiles:
    """Optional full-grid maps, read once and cut to each block."""

    def __init__(self, opt: argparse.Namespace, n_cells: int):
        self.analogue = self.rain_change = self.temperature_change = self.regime = None
        if opt.rain_analogues:
            if opt.holdout:
                raise ValueError("--rain_analogues was computed for ssp245: not with --holdout")
            with np.load(ROOT / opt.rain_analogues) as f:
                if list(f["pr_order"]) != PR_ORDER:
                    raise ValueError(f"{opt.rain_analogues}: unexpected order of the indices")
                self.analogue = f["ZANA"]
        if opt.target_changes:
            with np.load(ROOT / opt.target_changes) as f:
                if str(f["holdout"]) != (opt.holdout or "final"):
                    raise ValueError(f"{opt.target_changes} was made for {f['holdout']}")
                self.rain_change = f["D"]
                self.temperature_change = f["DT"] if "DT" in f.files else None
        if opt.regime_map:
            with np.load(ROOT / opt.regime_map) as f:
                self.regime = f["w"]
        for name, order in (("analogue", PR_ORDER), ("rain_change", PR_ORDER), ("temperature_change", T_ORDER)):
            x = getattr(self, name)
            if x is not None and x.shape != (86, len(order), n_cells):
                raise ValueError(f"{name}: shape {x.shape}, expected {(86, len(order), n_cells)}")

    def block(self, cells: slice, device: torch.device) -> Maps:
        def cut(x: np.ndarray | None) -> torch.Tensor | None:
            if x is None:
                return None
            return torch.as_tensor(np.ascontiguousarray(x[..., cells]), device=device, dtype=torch.float32)

        def change(x: np.ndarray | None) -> torch.Tensor | None:
            return None if x is None else torch.nan_to_num(cut(x), nan=0.0)

        return Maps(cut(self.analogue), change(self.rain_change), change(self.temperature_change), cut(self.regime))


def save_indices(path: Path, training: Training, heldout: data.Scenario, rows: slice) -> None:
    """Indices of every training year and of the scenario held out: input of the scripts that prepare the maps."""
    runs = training.scenarios
    data.save_npz(
        path,
        train_idx=training.indices.cpu().numpy(),
        train_G=training.warming.cpu().numpy(),
        train_scn=np.concatenate([[name] * len(s.years) for name, s in runs.items()]),
        train_year=np.concatenate([s.years for s in runs.values()]),
        gt_holdout=training.thresholds.indices(heldout.fields, heldout.year, heldout.doy).cpu().numpy(),
        holdout_G=heldout.warming.cpu().numpy(),
        holdout_years=heldout.years,
        rows=np.array([rows.start, rows.stop]),
    )


def save_prediction(
    path: Path,
    pred: torch.Tensor,
    targets: Targets,
    choice: Choice,
    training: Training,
    rows: slice,
    truth: torch.Tensor | None,
    years: np.ndarray,
) -> None:
    suffix = "" if truth is None else "_holdout"
    arrays = {"pred": pred, "tgt_T": targets.temperature, "tgt_P": targets.rain, "tgt_G": targets.growing_season}
    arrays = {f"{k}{suffix}": v.cpu().numpy() for k, v in arrays.items()}
    if truth is not None:
        arrays |= {"gt_holdout": truth.cpu().numpy(), "holdout_years": years}
    data.save_npz(
        path,
        **arrays,
        selT=choice.years["tasmax"].cpu().numpy(),
        selP=choice.years["pr"].cpu().numpy(),
        scoreT=choice.score["T"].cpu().numpy(),
        scoreP=choice.score["P"].cpu().numpy(),
        rows=np.array([rows.start, rows.stop]),
        train_years=np.concatenate([s.years for s in training.scenarios.values()]),
    )


def run_block(block: int, path: Path, opt: argparse.Namespace, levels: dict, map_files: MapFiles, n_lon: int) -> None:
    device = torch.device(opt.device)
    start = time.time()
    rows = slice(block * opt.rows, (block + 1) * opt.rows)
    names = opt.scenarios.split(",")
    runs = {s: data.read_scenario(s, rows, levels, s == opt.holdout, device) for s in names}
    heldout = runs.pop(opt.holdout) if opt.holdout else None
    training = Training.of(runs)
    if opt.indices_only:
        save_indices(path, training, heldout, rows)
        print(f"block {block:2d}: indices written ({time.time() - start:.0f} s)", flush=True)
        return

    n_years = len(training.warming)
    values = training.indices.to(torch.float64)
    forced = I.predict_quadratic(I.fit_quadratic(training.warming, training.indices.reshape(n_years, -1)), training.warming)
    residuals = values - forced.reshape(values.shape)
    variance = (residuals**2).sum(0) / (n_years - 3)
    templates = Templates(training)
    choice = choose_templates(training, templates, residuals**2 / variance.clamp(min=1e-12)[None], opt.candidates)

    target = heldout if opt.holdout else data.ssp245_period(levels, device)
    maps = map_files.block(slice(rows.start * n_lon, rows.stop * n_lon), device)
    targets = build_targets(training, target, torch.sqrt(variance), block, opt, maps)
    template = templates.at(target.warming, choice.years, target.year_index, target.doy)

    def save_daily(member: int, fields: Fields) -> None:
        folder = ROOT / "results/daily" / opt.tag
        arrays = {v: fields[v].cpu().numpy().astype(np.float32) for v in I.VARIABLES}
        data.save_npz(folder / f"blk_{block:02d}_m{member:02d}.npz", rows=np.array([rows.start, rows.stop]), **arrays)

    pred = mean_indices(template, target, targets, training.thresholds, opt, save_daily if opt.save_daily else None)
    if not torch.isfinite(pred).all():
        raise FloatingPointError(f"block {block}: a predicted index is not finite")
    truth = training.thresholds.indices(heldout.fields, heldout.year, heldout.doy) if opt.holdout else None
    save_prediction(path, pred, targets, choice, training, rows, truth, target.years)
    memory = f", {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB of GPU memory" if device.type == "cuda" else ""
    print(
        f"block {block:2d}, rows {rows.start}:{rows.stop}, {pred.shape[2]} cells: {time.time() - start:.0f} s{memory}",
        flush=True,
    )


def main() -> None:
    opt = parse()
    n_lat, n_lon = data.grid_shape()
    first, stop, step = (int(x) for x in opt.blocks.split(":"))
    levels = data.warming_levels(opt.warming_correction)
    map_files = MapFiles(opt, n_lat * n_lon)
    for block in range(first, min(stop, n_lat // opt.rows), step):
        path = ROOT / "results/full_gpu" / opt.tag / f"blk_{block:02d}.npz"
        if path.exists():
            print(f"block {block}: already done", flush=True)
            continue
        run_block(block, path, opt, levels, map_files, n_lon)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
