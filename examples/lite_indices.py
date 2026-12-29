"""Demo 1: the 15 annual indices on CPU, compared with the organisers' xclim code. Exit status 1 if they disagree.

Usage: python examples/lite_indices.py ROOT        (ROOT prepared by `python -m climx_emulator.lite`)
"""

import sys
import time
from pathlib import Path

from climx_emulator import check_indices as C
from climx_emulator import official
from climx_emulator.lite import PREFIX


def main(root: Path) -> int:
    folder = root / "data/lite"
    hist = official.open_daily(folder / f"{PREFIX}hist_train_1932_2014.nc")  # holds the 1961-1990 reference period
    ssp370 = official.open_daily(folder / f"{PREFIX}train_ssp370.nc")
    t0 = time.time()
    thr = C.thresholds(C.tensors(hist))
    x = C.tensors(ssp370)
    ours = C.torch_indices(x, thr)
    t1 = time.time()
    reference = official.indices(ssp370, hist)
    t2 = time.time()
    rows, passed = C.compare(ours, reference, C.tie_years(x, thr))

    print(f"\nssp370, {ours.shape[0]} years x {ours.shape[2]} cells; torch {t1 - t0:.1f} s, xclim {t2 - t1:.1f} s")
    print(f"{'index':8}{'values':>8}{'varying cells':>15}{'max gap':>12}{'ties':>6}{'unexplained':>13}")
    for r in rows:
        line = f"{r['index']:8}{r['values']:8d}{r['varying cells']:15d}{r['max gap']:12.2e}{r['ties']:6d}"
        print(f"{line}{r['unexplained']:13d}{'' if r['ok'] else '   FAIL'}")
    table = ["| Index | Values compared | Largest gap | Differ because of a tie | Unexplained |", "|---|---|---|---|---|"]
    table += [f"| {r['index']} | {r['values']} | {r['max gap']:.2g} | {r['ties']} | {r['unexplained']} |" for r in rows]
    (root / "results").mkdir(exist_ok=True)
    (root / "results/lite_indices.md").write_text("\n".join(table) + "\n")

    print(f"\ntolerance {C.TOLERANCE:.1e} relative to max(1, |value|)")
    print("ties: values that differ because a day is exactly on a threshold (see climx_emulator/check_indices.py)")
    print("RESULT:", "same indices as the official code" if passed else "DIFFERENT from the official code")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
