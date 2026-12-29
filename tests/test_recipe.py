"""The recipes, the defaults of the chain and the files on disk must agree."""

from pathlib import Path

import pytest

from climx_emulator import chain, run_recipe
from climx_emulator.config import raw_file

RECIPES = Path(__file__).parent.parent / "recipes"
RUN = {"tag", "device", "blocks"}
FILES = {"G_corr", "pr_shrink", "tgt_delta_file", "shift_qmix_file", "shift_tab_dir", "shift_tab_pr_dir"}


def options(recipe: str, step: str) -> dict:
    return vars(chain.parse(run_recipe.arguments(run_recipe.load(RECIPES / recipe), step, "7:8:1", "cpu")))


def differences(a: dict, b: dict) -> set[str]:
    return {k for k in a if a[k] != b[k]}


def test_defaults_are_the_settings_of_the_submission():
    submission = options("final.toml", "pass2")
    assert differences(submission, vars(chain.parse([]))) == RUN | FILES | {"t_coh2"}
    assert submission["blocks"] == "7:8:1" and submission["dither"] == 64


def test_the_two_passes_differ_by_one_option_and_one_file():
    assert differences(options("final.toml", "pass1"), options("final.toml", "pass2")) == {"tag", "t_coh2", "tgt_delta_file"}


def test_lite_recipe_only_drops_full_resolution_files():
    changed = differences(options("final.toml", "pass2"), options("lite_holdout.toml", "emulate"))
    assert changed == {"tag", "blocks", "rows", "holdout"} | FILES


@pytest.mark.parametrize("recipe", ["final.toml", "lite_holdout.toml"])
def test_every_step_names_an_existing_module(recipe):
    package = Path(chain.__file__).parent
    for name, step in run_recipe.load(RECIPES / recipe)["step"].items():
        module = package.joinpath(*step["module"].split(".")[1:]).with_suffix(".py")
        assert module.exists(), name


def test_raw_file_finds_both_resolutions(tmp_path):
    (tmp_path / "data/full").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        raw_file("train_ssp126", tmp_path)
    path = tmp_path / "data/full/X_subsampled_16_train_ssp126.nc"
    path.touch()
    assert raw_file("train_ssp126", tmp_path) == path
