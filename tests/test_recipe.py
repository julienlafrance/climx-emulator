"""recipes/final.toml must give the chain exactly the options of the original launch scripts."""

import shlex
import sys
from pathlib import Path

import pytest

from climx_emulator import gpu_full_c2, run_recipe
from climx_emulator.config import raw_file

RECIPES = Path(__file__).parent.parent / "recipes"

# Options as they were launched (some are repeated: the last value wins), without the output tag.
ORIGINAL = """--base_interp --pr_repair --pr_refine 120 --t_opt --t_trust --tgt_fit ssp --t_force FD,SU,ID,TR,TXx,TNn,WSDI,CSDI
--t_repair --t_rep_ext --gsl_repair --tgt_local 0.65 --sat_freq 0.9 --spell_repair --ic_mem 0.5
--tgt_stack FD,ID,GSL,TXx,TNn,CSDI --gsl_build
--dither 16 --spell_K --pr_dither --tgt_shift 0.25 --tgt_shift_idx SU,TR,GSL,TXx,TNn,WSDI,CSDI
--tgt_shift_w SU:1,TR:1,WSDI:1 --pr_exact 2 --pr_exact_tol 0.03 --dither 64
--G_corr results/G_corr_dep1945_final.csv
--shift_qdm_idx SU,TR,GSL,TXx,TNn,WSDI,CSDI --shift_qdm_fit ll --shift_pr 0.5 --shift_pr_kant
--pr_shrink results/pr_shrink_o6c12_ana50.npz --pr_shrink_lam 0.25 --ns_skew 2 --ns_shrink_lam 0.5 --shift_qh2 1.0
--shift_qmix_file results/v168_qmix_final.npz --tgt_shift_w_reg GSL:0.667,TXx:0.667
--shift_tab_dir results/v150_tab_final --shift_tab_w 0.5 --shift_tab_idx SU,TR,TNn,CSDI
--shift_tab_pr_dir results/v183_tab_final --shift_tab_pr_w 0.5
--shift_hist 1980 --shift_hist_idx TXx,GSL --shift_hist_tab_idx TNn --shift_qh_hi 1.5 --shift_qh_ramp 0.45,0.75
--tgt_shift_w SU:1,TR:1,WSDI:1,TXx:0.5,TNn:0.75,GSL:0.5,CSDI:0.5 --device cuda:0 --blocks 7:8:1"""
# Switches of the original scripts for steps that the chain now always runs.
NOW_ALWAYS_ON = """--shift_qdm_fit ll --t_trust --t_force FD,SU,ID,TR,TXx,TNn,WSDI,CSDI --base_interp --pr_repair --t_opt
--t_repair --t_rep_ext --gsl_repair --gsl_build --pr_dither --spell_K --spell_repair --t_coh --shift_pr_kant""".split()
PASSES = {
    "pass1": (gpu_full_c2, "--t_coh --spell_iters2 400 --tgt_delta_file results/v245_delta_final.npz"),
    "pass2": (
        gpu_full_c2,
        "--t_coh --t_coh2 --spell_iters2 400 --tgt_delta_file results/v310_delta_final_J14.npz",
    ),
}


def parsed(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["chain", *argv])
    return vars(module.parse()) | {"tag": None}


@pytest.mark.parametrize("step", PASSES)
def test_same_options_as_the_submission(step, monkeypatch):
    module, own = PASSES[step]
    recipe = run_recipe.load(RECIPES / "final.toml")
    assert recipe["step"][step]["module"] == module.__name__
    ours = parsed(module, run_recipe.arguments(recipe, step, "7:8:1", "cuda:0"), monkeypatch)
    assert ours == parsed(module, [x for x in shlex.split(f"{own} {ORIGINAL}") if x not in NOW_ALWAYS_ON], monkeypatch)


def test_lite_recipe_only_drops_full_resolution_options(monkeypatch):
    lite = run_recipe.arguments(run_recipe.load(RECIPES / "lite_holdout.toml"), "emulate", device="cpu")
    full = run_recipe.arguments(run_recipe.load(RECIPES / "final.toml"), "pass2", device="cpu")
    a, b = (parsed(gpu_full_c2, x, monkeypatch) for x in (lite, full))
    assert {k for k in a if a[k] != b[k]} == {
        *("holdout", "rows", "blocks", "G_corr", "pr_shrink", "shift_qmix_file", "tgt_delta_file"),
        *("shift_tab_dir", "shift_tab_pr_dir", "shift_tab_idx"),
    }


def test_raw_file_finds_both_resolutions(tmp_path):
    (tmp_path / "data/full").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        raw_file("train_ssp126", tmp_path)
    path = tmp_path / "data/full/X_subsampled_16_train_ssp126.nc"
    path.touch()
    assert raw_file("train_ssp126", tmp_path) == path
