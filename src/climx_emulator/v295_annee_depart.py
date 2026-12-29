"""v271 (02/12) — MONTE CARLO EN « MODÈLE PARFAIT » pour choisir une CLASSE d'estimateur de G (aucune donnée de test, aucun score du classement).
CRITÈRE FIXÉ AVANT DE LANCER : erreur quadratique moyenne, sur les tirages, de l'erreur de G de ssp245 RELATIVE aux donneurs après la correction de forme
commune dosée à 0,75 (décalage² + forme²) ; à moins de 10 % d'écart on garde le plus simple ; si toute la famille plafonne, repli = moyenne de modèles.
Principe : on fabrique des températures globales synthétiques sur les VRAIS forçages des 4 scénarios (ssp245 compris : ses forçages sont connus, sa vérité est
simulée). Générateur = bilan d'énergie à deux temps de réponse, forçage = gaz regroupés par les formules usuelles + ρ·g(SO2) (g linéaire, racine ou log) ;
paramètres tirés au hasard puis CALÉS sur les températures d'entraînement réelles (constante et échelle par moindres carrés) ; on garde le quart des tirages
les plus fidèles aux données d'entraînement. Bruit = blocs de 20 ans tirés dans les résidus réels. Chaque estimateur est ajusté sur historique + 3 SSP
synthétiques et jugé sur ssp245 synthétique (GMST lissée 10 ans). Contrôle de réalisme : la même épreuve avec ssp370 laissé de côté, à comparer au réel."""

import os, sys, warnings, numpy as np, xarray as xr

warnings.filterwarnings("ignore")
from climx_emulator import cvfold_common as cf
from climx_emulator.config import ROOT

ROOT = str(ROOT)
D_ = f"{ROOT}/data/lite/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
rng = np.random.default_rng(0)
GHG = ["CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AER = ["SO2", "BC_AX", "BC_N", "SO4_PR", "OM_NI"]
SS = ("ssp126", "ssp370", "ssp585")
ALL = SS + ("ssp245",)


def op(n):
    ds = xr.open_dataset(D_ + n + ".nc", decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    return ds.isel(forcing_scenario=0) if "forcing_scenario" in ds.dims and ds.sizes["forcing_scenario"] == 1 else ds


def raw(ds):
    yrs = np.array([t.year for t in ds.time_year.values])
    o = {g: ds[g].values.astype(float) for g in GHG}
    w = np.cos(np.deg2rad(ds.lat))
    my = np.array([t.year for t in ds.time_month.values])
    for a in AER:
        gm = ds[a].weighted(w).mean(("lat", "lon")).values
        o[a] = np.array([gm[my == y].mean() for y in yrs])
    co2 = 5.35 * np.log(o["CO2_LBC"] / 2.78e-4)
    rf = (
        co2
        + 0.036 * (np.sqrt(o["CH4_LBC"] * 1e9) - np.sqrt(722.0))
        + 0.12 * (np.sqrt(o["N2O_LBC"] * 1e9) - np.sqrt(270.0))
        + 0.25e-3 * o["CFC11eq_LBC"] * 1e12
        + 0.32e-3 * o["CF2CL2_LBC"] * 1e12
    )
    return dict(lnco2=np.log(o["CO2_LBC"]), rf=rf, so=o["SO2"] + o["SO4_PR"], bc=o["BC_AX"] + o["BC_N"] + o["OM_NI"])


def gmst(names):
    gg = []
    for n in names:
        ds = op(n)
        w = np.cos(np.deg2rad(ds.lat))
        g = ds.tas.weighted(w).mean(("lat", "lon")).values
        y = np.array([t.year for t in ds.time.values])
        gg.append(np.array([g[y == k].mean() for k in np.unique(y)]))
    return np.concatenate(gg)


fa = op("forcings_all")
Rh = raw(op("hist_train_1932_2014"))
Rs = {s: raw(fa.sel(forcing_scenario=s)) for s in ALL}
NH = len(Rh["rf"])
assert NH == 165
FULL = {s: {k: np.concatenate([Rh[k], Rs[s][k]]) for k in Rh} for s in ALL}
SOMAX = Rh["so"].max()
BCMAX = Rh["bc"].max()
Th = gmst(["hist_train_1850_1931", "hist_train_1932_2014"])
Tr = {s: gmst([f"train_{s}"]) for s in SS}


def filt(x, d):
    a = 1 - np.exp(-1.0 / d)
    o = np.zeros_like(x)
    s = 0.0
    for i in range(len(x)):
        s = s + a * (x[i] - x[0] - s)
        o[i] = s
    return o


t_ = np.arange(86, dtype=float)
SM = np.zeros((86, 86))
for i in range(86):
    k = np.exp(-0.5 * ((t_ - i) / 10.0) ** 2)
    Xd = np.stack([np.ones(86), t_ - i], 1)
    SM[i] = (np.linalg.solve(Xd.T @ (k[:, None] * Xd), Xd.T * k))[0]
GF = {
    "lin": lambda x: x / SOMAX,
    "racine": lambda x: np.sqrt(x / SOMAX),
    "log": lambda x: np.log(x / SOMAX + 0.05) - np.log(0.05),
}


# ---------- estimateurs (ajustés sur historique + SSP d'entraînement synthétiques)
def design(kind, s, par=None):
    f = FULL[s]
    if kind == "A":
        return np.c_[f["lnco2"], f["so"] / SOMAX, f["bc"] / BCMAX]
    if kind == "B":
        return np.c_[f["lnco2"], f["so"] / SOMAX]
    if kind == "C":
        return np.c_[f["rf"], f["so"] / SOMAX]
    if kind == "D":
        return np.c_[f["rf"], np.sqrt(f["so"] / SOMAX)]
    if kind == "E":
        return np.c_[filt(f["rf"], par), filt(f["so"] / SOMAX, par)]
    if kind == "F":
        return np.c_[filt(f["rf"], 4.0), filt(f["rf"], par), filt(f["so"] / SOMAX, 4.0)]


PARS = {"E": (1.0, 2.0, 3.0, 5.0, 8.0, 12.0), "F": (60.0, 150.0, 400.0)}
DES = {(k, p, s): design(k, s, p) for k in "ABCDEF" for p in PARS.get(k, (None,)) for s in ALL}


def estime(kind, obs_h, obs, train, cible):
    best = None
    for p in PARS.get(kind, (None,)):
        A = np.vstack([DES[(kind, p, train[0])][:NH]] + [DES[(kind, p, s)][NH:] for s in train])
        y = np.concatenate([obs_h] + [obs[s] for s in train])
        Z = np.c_[np.ones(len(A)), A]
        b = np.linalg.lstsq(Z, y, rcond=None)[0]
        sse = float(((y - Z @ b) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, {s: np.c_[np.ones(86), DES[(kind, p, s)][NH:]] @ b for s in train + [cible]})
    return best[1]


# v295 (10/12) : année de DÉPART de l'historique dans la régression de G (le réchauffement s'accélère après 1945, chercher le point de bascule).
# CRITÈRE FIXÉ AVANT CALCUL : RMS de l'erreur de G du scénario laissé de côté contre sa GMST lissée 10 ans, moyenne des 3 scénarios (régression A : ln CO2,
# sulfates, carbonés, ajustée sur historique ≥ Y0 + les 2 autres SSP). Balayage : 1850 (actuel), puis tous les 10 ans de 1945 à 2005. Aucune donnée de test.
def fitA(train, y0, cible):
    h0 = y0 - 1850
    A = np.vstack([DES[("A", None, train[0])][h0:NH]] + [DES[("A", None, s)][NH:] for s in train])
    y = np.concatenate([Th[h0:]] + [Tr[s] for s in train])
    Z = np.c_[np.ones(len(A)), A]
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    return {s: np.c_[np.ones(86), DES[("A", None, s)][NH:]] @ b for s in train + [cible]}, int(np.linalg.matrix_rank(Z)), len(y)


ref245 = fitA(list(SS), 1850, "ssp245")[0]["ssp245"]
print(
    "départ | années hist | RMS hors échantillon 126 370 585 | MOYENNE (critère) | erreur de niveau 126 370 585 | RMS après forme commune (moy.) | G moyen de ssp245 relatif à l'actuel (K) ; par quart"
)
res = []
for y0 in (1850, 1945, 1955, 1965, 1975, 1985, 1995, 2005):
    r, lv, rf = [], [], []
    for s in SS:
        tr = [x for x in SS if x != s]
        o, rk, nn = fitA(tr, y0, s)
        e = SM @ Tr[s] - o[s]
        m = np.mean([SM @ Tr[x] - o[x] for x in tr], 0)
        r.append(np.sqrt((e**2).mean()))
        lv.append(e.mean())
        rf.append(np.sqrt(((e - m) ** 2).mean()))
    d = fitA(list(SS), y0, "ssp245")[0]["ssp245"] - ref245
    res.append((y0, np.mean(r)))
    print(
        f"  {y0} | {2015 - y0:3d} | "
        + " ".join(f"{x:.3f}" for x in r)
        + f" | {np.mean(r):.4f} | "
        + " ".join(f"{x:+.3f}" for x in lv)
        + f" | {np.mean(rf):.4f} | {d.mean():+.4f} ; "
        + " ".join(f"{v.mean():+.3f}" for v in np.array_split(d, 4))
    )
b = min(res, key=lambda z: z[1])
print(f"MEILLEUR SELON LE CRITÈRE : départ {b[0]} (RMS moyen {b[1]:.4f}) ; actuel 1850 : {res[0][1]:.4f}")
# écriture de la correction finale : G(ssp245, départ retenu par le critère) − G_forced.csv
import pandas as pd

gf = pd.read_csv(f"{ROOT}/data/derived/G_forced.csv")
g0 = gf[gf.scenario == "ssp245"].set_index("year")["G"].reindex(np.arange(2015, 2101)).values
print(f"contrôle : régression départ 1850 vs G_forced.csv (ssp245) : écart max {np.abs(ref245 - g0).max():.2e} K")
dG = fitA(list(SS), b[0], "ssp245")[0]["ssp245"] - g0
pd.DataFrame({"year": np.arange(2015, 2101), "dG": dG}).to_csv(f"{ROOT}/results/G_corr_dep{b[0]}_final.csv", index=False)
print(f"écrit results/G_corr_dep{b[0]}_final.csv : dG moyen {dG.mean():+.4f} K, min {dG.min():+.3f}, max {dG.max():+.3f}")
