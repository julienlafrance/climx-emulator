"""Where the data live. Everything is relative to one working directory, set by the environment variable CLIMX_ROOT.

    <root>/data/full      raw NetCDF files (full resolution, or the reduced `lite` grid for the demos)
    <root>/data/lite      raw NetCDF files of the `lite` grid (global-mean temperature, forcings)
    <root>/data/full_np   the same daily fields as memory-mapped arrays, written by etl_full
    <root>/data/derived   G_forced.csv, the forced warming level of each scenario and year
    <root>/results        blocks, tables, weights
    <root>/ClimX          clone of the organisers repository (official indices and score)
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("CLIMX_ROOT", ".")).resolve()


def raw_file(name: str, root: Path = ROOT) -> Path:
    """Return the one raw file of <root>/data/full that ends with `_<name>.nc`.

    The full-resolution and `lite` files differ only by an infix (`subsampled_16_`), so both are found.
    """
    found = sorted((root / "data/full").glob(f"*_{name}.nc"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one *_{name}.nc in {root / 'data/full'}, found {len(found)}")
    return found[0]
