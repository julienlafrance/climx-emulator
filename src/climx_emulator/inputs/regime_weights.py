"""Weight, per cell, of temperature quantiles smoothed with a constant 1 K bandwidth: 0.5 in temperate, mountain
and boreal cells, 0 elsewhere.

Regimes come from latitude and from the mean indices of the training scenarios. Writes results/v168_qmix_final.npz.
"""

import numpy as np

from climx_emulator.config import ROOT
from climx_emulator.indices import INDEX_ORDER
from climx_emulator.inputs import cache
from climx_emulator.official import region_mask


def scenario_means(held: str) -> dict[str, np.ndarray]:
    data = cache.load(held, with_heldout=False).projections()
    return {s: data.indices[data.scenario == s].mean(0) for s in np.unique(data.scenario)}


def weights(mean: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """mean: (15, cells). The last rule that applies wins."""
    latitude, dry_spell, frost = np.abs(lat), mean[INDEX_ORDER.index("CDD")], mean[INDEX_ORDER.index("FD")]
    wide = latitude >= 20  # temperate by default, not in the tropics
    wide[(latitude <= 40) & (dry_spell > 60)] = False  # arid
    wide[(latitude <= 50) & (frost > 120)] = True  # mountains
    wide[(latitude > 50) & (latitude <= 60)] = True  # boreal
    wide[latitude > 60] = False  # polar
    return np.where(wide, 0.5, 0.0).astype(np.float32)


def main() -> None:
    without_370, without_126 = scenario_means("ssp370"), scenario_means("ssp126")
    mean = np.mean([without_370["ssp126"], without_370["ssp585"], without_126["ssp370"]], 0)
    mask, lat = region_mask()
    w = weights(mean, lat)
    np.savez(ROOT / "results/v168_qmix_final.npz", w=w)
    print(f"constant bandwidth in {np.mean(w[mask >= 0] > 0):.0%} of the land cells")


if __name__ == "__main__":
    main()
