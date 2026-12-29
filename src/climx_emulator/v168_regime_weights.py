"""v168 (06/11) — carte de poids par case pour la cible décalée PAR RÉGIME (--shift_qmix_file) : w = 0,5 en tempéré/subtropical, montagne et
boréal (régimes où ⅓(ll + qll + h1) gagne hors échantillon sur les deux échantillons de validation, v167), 0 ailleurs (Arctique, Antarctique,
aride, tropiques). Régimes d'après les années d'ENTRAÎNEMENT : par échantillon de validation (cv), ou les 3 SSP pour la finale."""

import glob, os, sys, numpy as np
from climx_emulator.config import ROOT

ROOT = str(ROOT)
sys.path.insert(0, f"{ROOT}/ClimX")
import rnNSE

_, lats = rnNSE._decode_mask()
IDX = ["FD", "SU", "ID", "TR", "GSL", "TXx", "TNn", "WSDI", "CSDI", "Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]


def train_means(held):  # {scénario: (15, 55296) moyenne des années SSP d'entraînement}
    fs = sorted(glob.glob(f"{ROOT}/results/full_gpu/cv_{held}_idx/blk_[0-9][0-9].npz"))
    z0 = np.load(fs[0])
    scn = z0["train_scn"]
    n = len(scn)
    out = {}
    Y = np.zeros((n, 15, 192 * 288), np.float32)
    for f in fs:
        z = np.load(f)
        r0, r1 = z["rows"]
        Y[:, :, r0 * 288 : r1 * 288] = z["train_idx"].reshape(n, 15, -1)
    for s in np.unique(scn):
        if s != "historical":
            out[s] = Y[scn == s].mean(0)
    return out


def weights(mean):
    lat = np.repeat(lats, 288)
    R = np.full(192 * 288, "tempéré", dtype=object)
    R[np.abs(lat) < 20] = "tropiques"
    R[(np.abs(lat) <= 40) & (mean[IDX.index("CDD")] > 60)] = "aride"
    R[(np.abs(lat) <= 50) & (mean[IDX.index("FD")] > 120)] = "montagne"
    R[(np.abs(lat) > 50) & (np.abs(lat) <= 60)] = "boréal"
    R[lat > 60] = "Arctique"
    R[lat < -60] = "Antarctique"
    return np.where(np.isin(R, ["tempéré", "montagne", "boréal"]), 0.5, 0.0).astype(np.float32), R


mask = rnNSE._decode_mask()[0].reshape(-1) >= 0
M370, M126 = train_means("ssp370"), train_means("ssp126")  # 370 : 126 + 585 ; 126 : 370 + 585
for held, Ms in (("ssp370", M370), ("ssp126", M126)):
    w, R = weights(np.mean(list(Ms.values()), 0))
    np.savez(f"{ROOT}/results/v168_qmix_{held}.npz", w=w)
    print(held, f"part des cases terre à w > 0 : {np.mean(w[mask] > 0):.0%}")
allm = np.mean([M370["ssp126"], M370["ssp585"], M126["ssp370"]], 0)
w, R = weights(allm)
np.savez(f"{ROOT}/results/v168_qmix_final.npz", w=w)
print(
    "finale",
    f"part des cases terre à w > 0 : {np.mean(w[mask] > 0):.0%}",
    {r: int(np.sum((R == r) & mask)) for r in np.unique(R)},
)
