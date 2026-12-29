"""Run one step of a recipe. Usage: python -m climx_emulator.run_recipe RECIPE.toml STEP [--blocks 0:48:1] [--device cuda:0]

`--dry-run` prints the command. Extra options after `--` are appended to the step (the last value of an option wins).
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from climx_emulator.config import ROOT


def load(path: Path) -> dict:
    recipe = tomllib.loads(path.read_text())
    if "base" in recipe:  # same shared options, without those that need full-resolution files
        common = tomllib.loads((path.parent / recipe["base"]).read_text())["common"]
        recipe["common"] = {"options": common["options"]}
    return recipe


def arguments(recipe: dict, step: str, blocks: str = "0:48:1", device: str = "cuda:0") -> list[str]:
    s = recipe["step"][step]
    block_list = ",".join(str(b) for b in range(*(int(x) for x in blocks.split(":"))))
    text = s["args"].format(blocks=blocks, block_list=block_list, device=device)
    if s.get("chain"):
        common = recipe["common"]
        text = f"{common['options']} {common.get('full_resolution_options', '')} {text}"
    return shlex.split(text)


def main() -> None:
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        argv, extra = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recipe", type=Path)
    p.add_argument("step")
    p.add_argument("--blocks", default="0:48:1", help="start:stop:step")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    recipe = load(a.recipe)
    if a.step not in recipe["step"]:
        p.error(f"unknown step {a.step!r}; steps: {', '.join(recipe['step'])}")
    step = recipe["step"][a.step]
    command = [
        sys.executable,
        "-u",
        "-m",
        step["module"],
        *arguments(recipe, a.step, a.blocks, a.device),
        *extra,
    ]
    env = step.get("env", {})
    print(" ".join([*(f"{k}={v}" for k, v in env.items()), shlex.join(command)]), flush=True)
    if a.dry_run:
        return
    for f in recipe.get("file", []):
        target = ROOT / f["path"]
        if f.get("bundled") and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(a.recipe.parent / "inputs" / target.name, target)
    raise SystemExit(subprocess.run(command, env=os.environ | env).returncode)


if __name__ == "__main__":
    main()
