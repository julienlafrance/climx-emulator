"""Chargement commun d'un pli CV en espace des indices (cv_<tenu>_idx) : LL h=0,65 sur les années SSP, résidus, moments conditionnels, score exact."""

import glob, os, sys, numpy as np
from climx_emulator.config import ROOT

ROOT = str(ROOT)
sys.path.insert(0, f"{ROOT}/ClimX")
import rnNSE
from climx_emulator import gpu_idx as GI

IDX = list(GI.INDEX_ORDER)
H = 0.65
LO = np.array([0.0 if i not in ("TXx", "TNn") else -np.inf for i in IDX])
HI = np.array([365.0 if i in ("FD", "SU", "ID", "TR", "GSL", "WSDI", "CSDI", "CDD", "CWD", "R10mm") else np.inf for i in IDX])


def ll_matrix(Gf, Gq):
    dG = Gf[None, :] - Gq[:, None]
    w = np.exp(-0.5 * (dG / H) ** 2)
    S0, S1, S2 = w.sum(1, keepdims=True), (w * dG).sum(1, keepdims=True), (w * dG**2).sum(1, keepdims=True)
    return w * (S2 - dG * S1) / np.maximum(S0 * S2 - S1**2, 1e-12)


def load(held):
    mask, lats = rnNSE._decode_mask()
    maskf = mask.reshape(-1)
    land = np.where(maskf >= 0)[0]
    cosf = (np.cos(np.deg2rad(lats))[:, None] * np.ones((1, 288))).reshape(-1)[land]
    regl = maskf[land]
    files = sorted(glob.glob(f"{ROOT}/results/full_gpu/cv_{held}_idx/blk_[0-9][0-9].npz"))
    z0 = np.load(files[0])
    scn, G = z0["train_scn"], z0["train_G"].astype(np.float64)
    n = len(scn)
    Gh = z0["holdout_G"].astype(np.float64)
    T = len(Gh)
    yh = z0["holdout_years"]
    Y = np.zeros((n, 15, 192 * 288), np.float32)
    GT = np.zeros((T, 15, 192 * 288), np.float32)
    for f in files:
        z = np.load(f)
        r0, r1 = z["rows"]
        cols = slice(r0 * 288, r1 * 288)
        Y[:, :, cols] = z["train_idx"].reshape(n, 15, -1)
        GT[:, :, cols] = z["gt_holdout"].reshape(T, 15, -1)
    Y = Y[:, :, land].astype(np.float64)
    GT = GT[:, :, land].astype(np.float64)
    ssp = scn != "historical"
    Gf, Yf = G[ssp], Y[ssp]
    M = np.einsum("tn,nkc->tkc", ll_matrix(Gf, Gh), Yf)
    R = Yf - np.einsum("tn,nkc->tkc", ll_matrix(Gf, Gf), Yf)
    Kw = np.exp(-0.5 * ((Gf[None, :] - Gh[:, None]) / H) ** 2)
    Kw /= Kw.sum(1, keepdims=True)
    m1 = np.einsum("tn,nkc->tkc", Kw, R)
    m2 = np.einsum("tn,nkc->tkc", Kw, R**2)
    m3 = np.einsum("tn,nkc->tkc", Kw, R**3)
    S2 = np.maximum(m2 - m1**2, 0.0)
    K3 = m3 - 3 * m1 * m2 + 2 * m1**3
    return dict(
        M=M, GT=GT, S2=S2, K3=K3, m1=m1, yh=yh, cosf=cosf, regl=regl, R=R, land=land, scf=scn[ssp], yrf=z0["train_year"][ssp]
    )


def score(d, P):
    GT, cosf, regl = d["GT"], d["cosf"], d["regl"]
    regions = np.unique(regl)
    out = []
    for k in range(15):
        g, p = GT[:, k], P[:, k]
        var = g.var(0)
        mse = ((g - p) ** 2).mean(0)
        valid = var > rnNSE._VAR_EPS_SQ
        r2 = np.where(valid, 1 - mse / np.maximum(var, rnNSE._VAR_EPS_SQ), np.nan)
        nn = r2 / (2 - r2)
        reg = []
        for rc in regions:
            mm = (regl == rc) & valid
            ww = cosf[mm]
            if ww.sum() >= 1e-12:
                reg.append(np.sum(nn[mm] * ww) / ww.sum())
        out.append(np.mean(reg))
    return np.array(out)


def first_order(d, K3=None, lam1=1.0, lam2=0.0, M=None):
    M = d["M"] if M is None else M
    S2 = d["S2"]
    K3 = d["K3"] if K3 is None else K3
    Mb = M.mean(0, keepdims=True)
    Dt = ((M - Mb) ** 2).sum(0, keepdims=True) + S2.sum(0, keepdims=True)
    OK = (Dt > 1e-6).astype(float)
    Dt = np.where(OK > 0, Dt, 1.0)
    return np.clip(M - OK * (lam2 * 2 * (M - Mb) * S2 + lam1 * K3) / Dt, LO[None, :, None], HI[None, :, None])
