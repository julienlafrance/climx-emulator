"""Forced warming level G of every scenario: regression of the global mean temperature on the forcings of the same year.

The regression is fitted on the historical years and the three training scenarios, then evaluated on the five scenarios;
ssp245 only enters through its forcings.
The columns keep their raw units, so that lstsq drops the smallest ones as numerically null (rank 4 of 7): CH4, N2O and the
halocarbons have no effect on the result. Usage: python -m climx_emulator.inputs.forced_warming OUT.csv
[EXCLUDED_SCENARIO ...]"""

import sys

import numpy as np
import pandas as pd

from climx_emulator.inputs.forcings import PROJECTIONS, forcings, global_temperature


def design(f: dict[str, np.ndarray]) -> np.ndarray:
    halocarbons, sulphur = f["CFC11eq_LBC"] + f["CF2CL2_LBC"], f["SO2"] + f["SO4_PR"]
    carbon = f["BC_AX"] + f["BC_N"] + f["OM_NI"]
    log_co2 = np.log(f["CO2_LBC"])
    return np.column_stack([np.ones(len(log_co2)), log_co2, f["CH4_LBC"], f["N2O_LBC"], halocarbons, sulphur, carbon])


def main(out: str, excluded: list[str]) -> None:
    """excluded: scenarios held out, treated like ssp245."""
    scenarios = ["historical", "ssp126", "ssp370", "ssp245", "ssp585"]
    inputs = {s: forcings(s) for s in scenarios}
    rows, temperature = [], []
    for s in ["historical", *PROJECTIONS]:
        if s in excluded:
            continue
        years, t = global_temperature(s)
        if not np.array_equal(years, inputs[s][0]):
            raise ValueError(f"{s}: forcings and temperature do not cover the same years")
        rows.append(design(inputs[s][1]))
        temperature.append(t)
    x, y = np.vstack(rows), np.concatenate(temperature)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    print(f"{len(y)} training years, R2 {1 - np.var(y - x @ coef) / np.var(y):.4f}")
    tables = [pd.DataFrame({"scenario": s, "year": years, "G": design(f) @ coef}) for s, (years, f) in inputs.items()]
    pd.concat(tables).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
