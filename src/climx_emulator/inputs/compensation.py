"""Between the two passes: subtract from the targets what the repaired fields missed in the first pass.

For a few indices the repairs cannot deliver exactly what they are asked. The gap between the output and the target of pass 1 is
subtracted from the target changes, so that pass 2 aims a little off and lands closer.
Usage: python -m climx_emulator.inputs.compensation TAG CHANGES.npz OUT.npz INDEX,INDEX,...
"""

import sys

import numpy as np

from climx_emulator.config import ROOT
from climx_emulator.indices import INDEX_ORDER, PR_ORDER, T_ORDER


def main(tag: str, changes: str, out: str, names: list[str]) -> None:
    with np.load(ROOT / changes) as f:
        rain, temperature, holdout = f["D"].astype(np.float32), f["DT"].astype(np.float32), f["holdout"]
    files = sorted((ROOT / "results/full_gpu" / tag).glob("blk_[0-9][0-9].npz"))
    missed = {n: [] for n in names}
    for path in files:
        with np.load(path) as block:
            cells = slice(block["rows"][0] * 288, block["rows"][1] * 288)
            pred, targets = block["pred"].astype(np.float64), {"T": block["tgt_T"], "P": block["tgt_P"]}
        for name in names:
            change, group, order = (temperature, "T", T_ORDER) if name in T_ORDER else (rain, "P", PR_ORDER)
            j = order.index(name)
            gap = np.nan_to_num(pred[:, INDEX_ORDER.index(name)] - targets[group][:, j].astype(np.float64))
            change[:, j, cells] -= gap.astype(np.float32)
            missed[name].append(np.sqrt((gap**2).mean()))
    if not (np.isfinite(rain).all() and np.isfinite(temperature).all()):
        raise FloatingPointError("a corrected change is not finite")
    np.savez(ROOT / out, D=rain, DT=temperature, holdout=holdout)
    print(f"{len(files)} blocks of {tag}, rms gap: " + ", ".join(f"{n} {np.mean(v):.3f}" for n, v in missed.items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","))
