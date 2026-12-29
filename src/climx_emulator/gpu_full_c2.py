"""Pipeline pleine résolution sur GPU : recette v3b (moyennes mensuelles forcées + gabarit sélectionné sur la métrique),
par blocs de latitudes, toutes les années en mémoire GPU.

Pour chaque bloc [a:b) de lignes de latitude (C = (b−a)·288 cellules) :
  1. charge les memmaps des scénarios d'entraînement (data/full_np) → tenseurs (T, C) ;
  2. seuils TX90p/TN10p/PR95p sur l'historique 1961-1990 du bloc (type 8, comme xclim) ;
  3. indices d'entraînement, moyennes mensuelles, ajustement quadratique en G, gabarits ;
  4. candidats (proxy z²) puis 12 rangs évalués sur 1 année sur 6 avec la perte métrique → gabarit par cellule et groupe ;
  5. reconstruction ssp245 sur l'axe temps des forçages test → indices (86, 15, C) → results/full_gpu/<tag>/blk_XX.npz.
Usage : gpu_full.py --tag v3b_full --device cuda:0 --blocks 0:48:2 [--rows 4] [--scenarios historical,ssp126,ssp370,ssp585]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from climx_emulator.config import ROOT
from climx_emulator import gpu_idx as GI
from climx_emulator import gpu_opt_c2 as GO  # v312 : copie d'essai avec tramage cohérent (option --t_coh)
from climx_emulator import gpu_qdm as QD

NP = ROOT / "data/full_np"
K_RANK, EVAL_STRIDE = 12, 6
HIST_PARTS = ["historical_1850_1931", "historical_1932_2014"]


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v3b_full")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--G_shift", type=float, default=0.0, help="décalage constant (K) ajouté au G des années CIBLES (ssp245, ou tenu en CV) ; sonde du G forcé")
    p.add_argument("--G_corr", default="", help="CSV year,dG : correction additive (K) par année du G des années CIBLES (test ou tenu), en plus de --G_shift")
    p.add_argument("--G_idx_shift", default="", help="décalage de G (K) PAR INDICE appliqué aux seules CIBLES des années cibles (test, ou tenu en CV), ex. CSDI:0.1,GSL:0.05 ; G d'entraînement, reconstruction journalière, mémoire 2015-17 et confiance restent sans décalage")
    p.add_argument("--save_daily", action="store_true", help="écrit les champs journaliers ssp245 de chaque membre (tas, tasmax, tasmin en K, pr en kg m-2 s-1 ; "
                   "float32 (T, C)) dans results/daily/<tag>/blk_XX_mYY.npz + time.npz : contrôle de reproductibilité (src/indices_xclim)")
    p.add_argument("--blocks", default="0:48:1", help="start:stop:step sur les blocs")
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--scenarios", default="historical,ssp126,ssp370,ssp585")
    p.add_argument("--k", type=int, default=K_RANK)
    p.add_argument("--holdout", default="", help="scénario tenu (CV pleine résolution) : entraînement sur les autres, "
                                                  "prédiction de ses années, nNSE par cellule sauvegardé")
    p.add_argument("--pr_opt", action="store_true",
                   help="optimise la série de pluie prédite pour viser l'espérance des 6 indices (gpu_opt.optimise_pr)")
    p.add_argument("--opt_steps", type=int, default=200)
    p.add_argument("--opt_lam", type=float, default=0.3)
    p.add_argument("--pr_repair", action="store_true", help="réparation discrète CDD/CWD (gpu_opt.repair_runs) après --pr_opt")
    p.add_argument("--pr_refine", type=int, default=0, help="pas de la passe finale d'intensités des jours humides après réparation")
    p.add_argument("--pr_exact", type=int, default=0, help="tours de la passe EXACTE finale par membre (Rx5day, R95p, SDII sur les cibles ; v91) ; 0 = inactif")
    p.add_argument("--t_ext_final", action="store_true", help="v181 (09/11) : TXx/TNn exacts en fin de membre, après les réparations de séries (v178d)")
    p.add_argument("--phys_fix", action="store_true", help="v181 (09/11) : en fin de membre, tasmin ≤ tasmax (échange) puis tasmin ≤ tas ≤ tasmax (écrêtage) (v180)")
    p.add_argument("--pr_exact_iters", type=int, default=18, help="itérations de bissection par facteur de la passe exacte")
    p.add_argument("--pr_exact_tol", type=float, default=0.03, help="passe exacte : repli au champ d'origine si une cible reste à plus de cette fraction (v93) ; 0 = jamais")
    p.add_argument("--morph", action="store_true",
                   help="morphing de distribution : σ̂, κ̂ (température) et m̂₂→θ (pluie) ajustés en G, appliqués au gabarit standardisé")
    p.add_argument("--base_interp", action="store_true", help="base journalière interpolée entre milieux de mois (pas de marche)")
    p.add_argument("--t_opt", action="store_true",
                   help="optimise tasmax/tasmin prédits pour viser l'espérance de FD,SU,ID,TR,TXx,TNn,WSDI,CSDI (gpu_opt.optimise_temp)")
    p.add_argument("--t_trust", action="store_true",
                   help="temp_opt : n'optimise un indice dans une cellule que si sa cible bat le gabarit sur les années "
                        "d'évaluation d'entraînement (carte de confiance, données d'entraînement seules)")
    p.add_argument("--save_monthly", action="store_true",
                   help="sauvegarde les moyennes mensuelles par année (entraînement et tenu) dans le bloc — données du modèle spatial")
    p.add_argument("--save_train_idx", action="store_true",
                   help="sauvegarde les indices d'entraînement (n, 15, C), G et étiquettes scénario/année dans le bloc")
    p.add_argument("--t_force", default="",
                   help="indices température toujours optimisés (confiance forcée à 1), ex. WSDI,CSDI,TXx,TNn")
    p.add_argument("--tgt_fit", default="global", choices=["global", "ssp"],
                   help="années utilisées pour ajuster les cibles d'indices (quadratique en G) : toutes ou SSP seuls")
    p.add_argument("--qdm", action="store_true",
                   help="reconstruction par pattern scaling de quantiles + quantile-delta mapping du gabarit (gpu_qdm), "
                        "à la place du décalage de moyenne mensuelle")
    p.add_argument("--ens", type=int, default=1,
                   help="ensemble : K meilleurs gabarits par cellule (classement métrique), chacun passé par les options "
                        "d'optimisation, indices MOYENNÉS sur les K membres (sous réserve des règles ; 1 = série unique)")
    p.add_argument("--trust_offset", type=int, default=-1,
                   help="carte de confiance évaluée sur des années d'entraînement DIFFÉRENTES de celles de la sélection du gabarit "
                        "(phase 0..5 du pas 6 ; −1 = mêmes années, biais de sélection en faveur du gabarit)")
    p.add_argument("--tgt_ens", type=int, default=0,
                   help="cibles = espérance Monte-Carlo : moyenne des indices des K meilleurs gabarits (sans optimisation), "
                        "mélangée aux cibles quadratiques par --tgt_mix ; série unique inchangée (légal)")
    p.add_argument("--tgt_mix", type=float, default=1.0, help="poids de la cible ensemble dans le mélange (1 = ensemble seul)")
    p.add_argument("--tgt_ens_tonly", action="store_true", help="cibles ensemble pour les 8 indices température seulement (pluie : quadratique)")
    p.add_argument("--t_repair", action="store_true", help="réparation discrète exacte FD/SU/ID/TR après temp_opt (gpu_opt.repair_t_counts)")
    p.add_argument("--t_rep_ext", action="store_true", help="avec --t_repair : TXx/TNn exacts aussi")
    p.add_argument("--gsl_repair", action="store_true", help="réparation discrète exacte de GSL sur tas (cible quadratique SSP)")
    p.add_argument("--gsl_build", action="store_true", help="après --gsl_repair : construction exacte de GSL (début/fin de coût minimal) sur les cas non exacts")
    p.add_argument("--gsl_build_dmax", type=float, default=8.0)
    p.add_argument("--gsl_bounds", action="store_true", help="construction GSL sous contrainte tasmin ≤ tas ≤ tasmax")
    p.add_argument("--gsl_local", action="store_true", help="cible GSL par régression locale linéaire (--tgt_local) au lieu de la quadratique")
    p.add_argument("--pr_dither", action="store_true", help="avec --dither : passe discrète tramée de la pluie par membre (CDD/CWD, R10mm exacts vers ⌊cible+u⌋)")
    p.add_argument("--pr_dither_no_r10", action="store_true")
    p.add_argument("--spell_K", action="store_true", help="tramage fin des petites cibles WSDI/CSDI (longueurs de vague réparties sur les membres)")
    p.add_argument("--tgt_shift", type=float, default=0.0, help="poids de la cible « ensemble décalé » (gpu_shift) mélangée aux cibles T et GSL")
    p.add_argument("--shift_grid", type=int, default=25)
    p.add_argument("--shift_grid_tab", action="store_true", help="v262 : la grille de G de la cible décalée est celle du fichier de quantiles TabICL (--shift_tab_dir), même si le G cible corrigé (--G_corr) sort un peu de sa plage (évaluation bornée à la grille)")
    p.add_argument("--tgt_shift_idx", default="", help="indices T/GSL recevant la cible décalée (vide = tous)")
    p.add_argument("--tgt_shift_w", default="", help="poids par indice, ex. SU:1,TR:1,WSDI:1 (défaut : --tgt_shift)")
    p.add_argument("--shift_qdm_idx", default="", help="indices dont la cible décalée est calculée par quantiles mensuels (ex. SU,TR,TXx,WSDI,GSL)")
    p.add_argument("--shift_hist", type=int, default=0, help="ajoute les années historiques ≥ cette année comme donneurs de la cible décalée (0 = non)")
    p.add_argument("--shift_hist_idx", default="", help="v210 : avec --shift_hist, les donneurs historiques ne servent que pour ces indices (2e cible décalée, sans TabICL) ; les autres gardent les donneurs SSP")
    p.add_argument("--shift_hist_tab_idx", default="", help="v214 : indices mélangés à TabICL pour lesquels la MOITIÉ LL de la cible décalée passe aux donneurs historiques : cible = mélange + shift_tab_w·(LL avec historique − LL SSP) ; exige --shift_hist et --shift_hist_idx")
    p.add_argument("--shift_qh_hi", type=float, default=0.0, help="v220 : fenêtre LL adaptative du transport : h = shift_qh au bord bas de G, shift_qh_hi à l'intérieur (0 = fenêtre fixe)")
    p.add_argument("--shift_qh_ramp", default="0.45,0.75", help="v220 : rampe de la fenêtre adaptative, en K au-dessus du G minimal des donneurs SSP")
    p.add_argument("--shift_hd", type=float, default=0.0, help="poids des donneurs ∝ exp(−(G_y−G*)²/2hd²) (0 = égaux)")
    p.add_argument("--shift_qdm_fit", default="lin", choices=["lin", "ll", "quad"], help="lissage en G des quantiles mensuels de --shift_qdm_idx (v142 : ll = barycentre W2 local, h = --shift_qh)")
    p.add_argument("--ns_mc", type=int, default=0, help="v252 : nombre de mondes simulés pour le dosage optimal α* de la tendance des cibles T APRÈS la correction NS (0 = non)")
    p.add_argument("--ns_mc_kappa", type=float, default=0.7, help="v252 : rapport bruit d'estimation des cibles de la chaîne / bruit d'une LL simple")
    p.add_argument("--ns_mc_idx", default="FD,SU,ID,TR,TXx,TNn,WSDI,CSDI", help="v252 : indices T concernés")
    p.add_argument("--shift_qlev", type=int, default=0, help="v247 : degré max (Legendre en Φ⁻¹(p)) du changement de quantiles entre niveaux, 0 = non")
    p.add_argument("--shift_qmon", type=int, default=0, help="v247 : nombre d'harmoniques du changement de quantiles entre mois, 0 = non")
    p.add_argument("--shift_qh", type=float, default=0.65, help="bande passante LL (K) des quantiles lissés (--shift_qdm_fit ll, --shift_pr_kant)")
    p.add_argument("--shift_pr_kant", action="store_true", help="avec --shift_pr W : indices pluie de la cible décalée par couplage de Kantorovich (v143) au lieu du rapport des moyennes")
    p.add_argument("--shift_tab_dir", default="", help="avec --shift_qdm_fit ll : dossier de quantiles TabICL par bloc (v150, blk_NN.npz) mélangés au transport par quantiles")
    p.add_argument("--shift_tab_pr_dir", default="", help="v183 (09/11) : avec --shift_pr_kant, dossier de quantiles TabICL de pluie par bloc (v183_tab_pr_quantiles.py) ; second transport de Kantorovich mélangé")
    p.add_argument("--shift_tab_pr_w", type=float, default=0.5, help="v183 : poids du transport de Kantorovich TabICL (pluie)")
    p.add_argument("--shift_tab_w", type=float, default=0.5, help="poids du transport TabICL dans le mélange (--shift_tab_dir)")
    p.add_argument("--shift_tab_idx", default="", help="v179 : indices où le mélange TabICL s'applique (vide = tous les indices --shift_qdm_idx)")
    p.add_argument("--shift_qh2", type=float, default=0.0, help="v168 : seconde bande passante des quantiles (cible décalée par régime, avec --shift_qmix_file)")
    p.add_argument("--tgt_shift_w_reg", default="", help="v169 : poids de la cible décalée dans les cases à --shift_qmix_file > 0, ex. GSL:0.667,TXx:0.667")
    p.add_argument("--shift_rule_file", default="", help="v172 : npz WQ, WH (9, 55296) poids par (indice, case) des cibles décalées h = --shift_qh et h = --shift_qh2 (remplace --tgt_shift_w ; indices idx)")
    p.add_argument("--dump_tgt_parts", action="store_true", help="v176 (CV) : écrit parts_NN.npz (base T, base GSL, cibles décalées h et h2, vérité) des années tenues et saute l'optimisation")
    p.add_argument("--shift_qmix_file", default="", help="v168 : npz w (55296,) poids par case de la cible à --shift_qh2 (0 = inchangé)")
    p.add_argument("--tgt_emu", default="", help="chemin (relatif à ROOT) des cartes d'indices émulées (86, 15, 192, 288) pour les années cibles")
    p.add_argument("--shift_emu", action="store_true", help="avec --shift_qdm_idx : quantiles mensuels émulés par l'U-Net v51 (results/v51_qemu_all_*) au lieu du linéaire en G")
    p.add_argument("--tgt_emu_idx", default="TXx,TNn"); p.add_argument("--tgt_emu_w", type=float, default=0.33)
    p.add_argument("--shift_noscale", action="store_true")
    p.add_argument("--shift_pr", type=float, default=0.0, help="poids de la cible décalée pour la pluie (ratio mensuel)")
    p.add_argument("--sat_freq", type=float, default=0.0,
                   help="réparations : saturé (365, 364 en 2100) si la fréquence de saturation des années SSP d'entraînement ≥ ce seuil, ou cible ≥ 364,5 (0 = cible seule)")
    p.add_argument("--tgt_local", type=float, default=0.0,
                   help="cibles des 8 indices température par régression locale linéaire en G (noyau gaussien h K, années --tgt_fit) au lieu de la quadratique (0 = quadratique)")
    p.add_argument("--spell_repair", action="store_true", help="réparation discrète exacte WSDI/CSDI (gpu_opt.repair_spells) après --t_repair")
    p.add_argument("--spell_dmax", type=float, default=20.0)
    p.add_argument("--t_coh2", action="store_true", help="v329 : conflit TR/TNn (cible TNn par membre pour les membres sans nuit à 20 °C ou moins ; comptages inchangés)")
    p.add_argument("--pr_exact_best", action="store_true", help="v321 : passe exacte de pluie gardée (pas de repli) quand elle est plus proche des trois cibles que le champ d'origine")
    p.add_argument("--spell_iters2", type=int, default=0, help="v320 : itérations supplémentaires de la réparation des vagues, restreintes aux années encore en écart")
    p.add_argument("--spell_cut", default="3,4", help="seuils de cible sous lesquels WSDI,CSDI valent 0")
    p.add_argument("--ns_skew", type=float, default=0.0, help="correction analytique de Nash-Sutcliffe des cibles des années cibles (v114) : ŷ = m − λ·κ3/D̃, κ3 = 3e moment conditionnel (au G cible) des résidus in-sample (LL h=tgt_local sur les années SSP pour T/GSL, quadratique toutes années pour la pluie), D̃ = Σ(m−m̄)² + Σσ² ; CV : λ = 1 → +1e-3")
    p.add_argument("--ns_shrink_lam", type=float, default=0.0, help="λ2 du terme de rétrécissement 2(m−m̄)σ²/D̃ (0 = absent ; CV v114b : λ1 = 2, λ2 = 0,5)")
    p.add_argument("--ns_shrink", action="store_true", help="ajoute le terme de rétrécissement 2(m−m̄)σ²/D̃ (mixte en CV)")
    p.add_argument("--ns_idx", default="FD,SU,ID,TR,GSL,TXx,TNn,WSDI,CSDI,Rx5day,CDD,CWD,R95p,SDII,R10mm", help="indices corrigés par --ns_skew")
    p.add_argument("--t_coh", action="store_true", help="v312 : tramage cohérent FD/TNn et SU/TXx (gpu_opt_coh.repair_t_counts)")
    p.add_argument("--ic_mem", type=float, default=0.0,
                   help="mémoire de l'état initial : cibles 2015-2017 += ρ·(1, ½, ¼)·résidu commun des SSP d'entraînement")
    p.add_argument("--ic_idx", default="FD,SU,TR,GSL,TXx,TNn,WSDI", help="indices concernés par --ic_mem")
    p.add_argument("--tgt_file", default="", help="npz (scripts_dev/v121_tabicl_targets.py) : cibles P (86, 15, 55296) remplaçant celles des indices --tgt_file_idx aux années cibles")
    p.add_argument("--tgt_file_idx", default="FD,SU,TR,CSDI,Rx5day,CDD,CWD,R95p,SDII,R10mm", help="indices pris dans --tgt_file (exclure de --ns_idx)")
    p.add_argument("--tgt_delta_file", default="", help="v202 : npz D (86, 6, 55296) ajouté aux cibles PLUIE (ordre PR_ORDER) des années cibles, après la cible décalée et avant la correction NS (écart rang faible − LL, scripts_dev/v202_delta.py)")
    p.add_argument("--pr_shrink", default="", help="fichier npz (scripts_dev/v104_pr_shrink_table.py) : cible pluie analogue ZANA (86, 6, 55296) ; les cibles pluie des années cibles deviennent (1−λ)·quad + λ·ZANA sur les cases terre")
    p.add_argument("--pr_shrink_lam", type=float, default=0.25, help="λ du rétrécissement des cibles pluie (CV v102b : 0,25)")
    p.add_argument("--pr_tgt", default="quad", choices=["quad", "lin", "ll"], help="cibles pluie : quadratique en G (défaut), linéaire en G sur toutes les années (v80), ou local-linéaire h=--pr_h K sur toutes les années (v79/v89, robuste)")
    p.add_argument("--pr_h", type=float, default=1.5, help="bande passante (K) du LL des cibles pluie (--pr_tgt ll)")
    p.add_argument("--dither", type=int, default=0,
                   help="K>1 : moyenne des indices de K membres, réparations discrètes vers ⌊cible + (m+½)/K⌋ (optimisation continue commune)")
    p.add_argument("--tgt_stack", default="",
                   help="indices dont la cible = moyenne (local-lin h=0,5 ; local-lin h=1,0 ; deux étapes saisons→indice), ex. FD,ID,GSL,TXx,TNn,CSDI")
    p.add_argument("--t_steps", type=int, default=150)
    p.add_argument("--t_lam", type=float, default=0.3)
    p.add_argument("--select", default="TP", choices=["TP", "per_var"],
                   help="groupes de sélection du gabarit : TP (une année pour tas/tasmax/tasmin, une pour pr) "
                        "ou per_var (tasmax←SU,ID,TXx,WSDI ; tasmin←FD,TR,TNn,CSDI ; tas←GSL ; pr←pluie)")
    return p.parse_args()


SELECT_GROUPS = {
    "TP": {"T": GI.GROUP["T"], "P": GI.GROUP["P"]},
    "per_var": {"tasmax": ["SU", "ID", "TXx", "WSDI"], "tasmin": ["FD", "TR", "TNn", "CSDI"], "tas": ["GSL"], "pr": GI.GROUP["P"]},
}
GROUP_VARS = {"T": ["tas", "tasmax", "tasmin"], "P": ["pr"], "tasmax": ["tasmax"], "tasmin": ["tasmin"], "tas": ["tas"], "pr": ["pr"]}


def load_time(scn: str) -> dict:
    parts = HIST_PARTS if scn == "historical" else [scn]
    parts = [p for p in parts if (NP / p / "DONE").exists()]
    assert parts, f"aucune donnée ETL pour {scn}"
    z = [np.load(NP / p / "time.npz") for p in parts]
    return {k: np.concatenate([x[k] for x in z]) for k in ("year", "month", "doy", "day")} | {"parts": parts,
            "lat": z[0]["lat"], "lon": z[0]["lon"]}


def load_block(parts: list[str], var: str, a: int, b: int) -> np.ndarray:
    arrs = [np.ascontiguousarray(np.load(NP / p / f"{var}.npy", mmap_mode="r")[:, a:b, :]) for p in parts]
    x = np.concatenate(arrs, 0) if len(arrs) > 1 else arrs[0]
    return x.reshape(x.shape[0], -1)


def save_member(prefix: Path, m: int, xs: dict, rows: tuple[int, int]) -> None:
    """Champs journaliers d'un membre → <prefix>_mYY.npz (tas/tasmax/tasmin/pr float32 (T, C), rows) ; écriture atomique."""
    path = prefix.parent / f"{prefix.name}_m{m:02d}.npz"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, rows=np.array(rows), **{v: xs[v].detach().cpu().numpy().astype(np.float32) for v in GI.VARS})
    tmp.rename(path)


def test_axis() -> dict:
    import netCDF4
    nc = netCDF4.Dataset(ROOT / "data/full/NorESM2-MM_r1i1p1f1_with_forcing_test_forcings_ssp245.nc")
    tv = nc.variables["time"]
    dates = netCDF4.num2date(tv[:], tv.units, getattr(tv, "calendar", "noleap"))
    year = np.array([d.year for d in dates]); month = np.array([d.month for d in dates]) - 1
    doy = np.array([d.dayofyr for d in dates]) - 1
    nc.close()
    return {"year": year, "month": month, "doy": doy}


def main() -> None:
    args = parse()
    dev = torch.device(args.device)
    out = ROOT / "results/full_gpu" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    scn_all = args.scenarios.split(",")
    scn = [s for s in scn_all if s != args.holdout]
    tm = {s: load_time(s) for s in scn_all}
    Gcsv = pd.read_csv(ROOT / "data/derived/G_forced.csv")
    G = {s: Gcsv[Gcsv.scenario == s].set_index("year")["G"] for s in [*scn_all, "ssp245"]}  # scn_all : le tenu aussi
    tax = test_axis()
    daily = None
    if args.save_daily:
        daily = ROOT / "results/daily" / args.tag
        daily.mkdir(parents=True, exist_ok=True)
        if not (daily / "time.npz").exists():
            tmp = daily / f"time.{args.device.replace(':', '')}.tmp"  # un nom par processus (29/10 : deux GPU lancés ensemble se percutaient)
            with open(tmp, "wb") as fh:
                np.savez(fh, **tax)
            tmp.rename(daily / "time.npz")
    years_245 = np.unique(tax["year"])
    G245 = torch.as_tensor(G["ssp245"].reindex(years_245).values, device=dev, dtype=torch.float32)
    if args.G_shift:
        G245 = G245 + args.G_shift; print(f"G_shift {args.G_shift:+.3f} K appliqué au G cible", flush=True)
    Gcorr = None
    if args.G_corr:
        gc = pd.read_csv(ROOT / args.G_corr if not args.G_corr.startswith("/") else args.G_corr).set_index("year")["dG"]
        Gcorr = lambda yrs: torch.as_tensor(gc.reindex(yrs).fillna(0.0).values, device=dev, dtype=torch.float32)  # noqa: E731
        G245 = G245 + Gcorr(years_245); print(f"G_corr {args.G_corr} appliqué au G cible : moyenne {float(Gcorr(years_245).mean()):+.4f} K, max |.| {float(Gcorr(years_245).abs().max()):.4f} K", flush=True)
    yi245 = torch.as_tensor(np.searchsorted(years_245, tax["year"]), device=dev)
    mo245 = torch.as_tensor(tax["month"], device=dev); doy245 = torch.as_tensor(tax["doy"], device=dev)
    s0, s1, st = (int(x) for x in args.blocks.split(":"))
    NLAT, NLON = len(tm[scn_all[0]]["lat"]), len(tm[scn_all[0]]["lon"])  # 192 x 288 at full resolution
    nblk = NLAT // args.rows
    tt = lambda a, dt=None: torch.as_tensor(a, device=dev, dtype=dt)  # noqa: E731

    TGF = None; TGF_IDX = []
    if args.tgt_file:
        zT = np.load(ROOT / args.tgt_file if not args.tgt_file.startswith("/") else args.tgt_file)
        assert str(zT["holdout"]) == (args.holdout or ""), f"--tgt_file pour holdout={zT['holdout']} mais --holdout={args.holdout}"
        TGF_IDX = [GI.INDEX_ORDER.index(x) for x in filter(None, args.tgt_file_idx.split(","))]; TGF = zT["P"]
        print(f"cibles externes : {args.tgt_file} pour {[GI.INDEX_ORDER[k] for k in TGF_IDX]}", flush=True)
    TGD = None; TGDT = None
    if args.tgt_delta_file:
        zD = np.load(ROOT / args.tgt_delta_file if not args.tgt_delta_file.startswith("/") else args.tgt_delta_file)
        assert str(zD["holdout"]) == (args.holdout or "final"), f"--tgt_delta_file pour holdout={zD['holdout']} mais --holdout={args.holdout}"
        TGD = zD["D"]; assert TGD.shape == (86, 6, NLAT * NLON), f"--tgt_delta_file : forme {TGD.shape}"
        TGDT = zD["DT"] if "DT" in zD.files else None  # v218 : écart des cibles TEMPÉRATURE (86, 8, 55296), ordre T_ORDER (GSL à part, non concerné)
        if TGDT is not None: assert TGDT.shape == (86, 8, NLAT * NLON), f"--tgt_delta_file DT : forme {TGDT.shape}"
        print(f"écart de cibles pluie : {args.tgt_delta_file} (|D| moyen {float(np.abs(TGD).mean()):.4g})" + ("" if TGDT is None else f" ; température |DT| moyen {float(np.abs(TGDT).mean()):.4g}"), flush=True)
    PRS = None
    if args.pr_shrink:
        assert not args.holdout, "--pr_shrink : table calculée pour les années cibles ssp245 (pas de CV)"
        zS = np.load(ROOT / args.pr_shrink if not args.pr_shrink.startswith("/") else args.pr_shrink)
        assert list(zS["pr_order"]) == GO.PR_ORDER, zS["pr_order"]
        PRS = (zS["P0"], zS["ZANA"]); print(f"rétrécissement des cibles pluie : {args.pr_shrink}, λ = {args.pr_shrink_lam}", flush=True)
    for blk in range(s0, min(s1, nblk), st):
        path = out / f"blk_{blk:02d}.npz"
        if path.exists():
            print(f"bloc {blk} déjà fait", flush=True); continue
        t0 = time.time()
        a, b = blk * args.rows, (blk + 1) * args.rows
        # --- données journalières par scénario
        X, YI, MO, DOY, YRS, Gs = {}, {}, {}, {}, {}, {}
        for s in scn_all:
            YRS[s] = np.unique(tm[s]["year"])
            yi = np.searchsorted(YRS[s], tm[s]["year"])
            YI[s], MO[s], DOY[s] = tt(yi), tt(tm[s]["month"]), tt(tm[s]["doy"])
            Gs[s] = tt(G[s].reindex(YRS[s]).values, torch.float32)
            if s == args.holdout and args.G_shift:
                Gs[s] = Gs[s] + args.G_shift  # tenu : même sonde qu'en test ; les G d'entraînement (scn) restent intacts
            if s == args.holdout and Gcorr is not None:
                Gs[s] = Gs[s] + Gcorr(YRS[s])
            X[s] = {v: tt(load_block(tm[s]["parts"], v, a, b)) for v in GI.VARS}
        C = X[scn[0]]["tas"].shape[1]
        # --- seuils (historique 1961-1990 du bloc)
        hs = "historical" if "historical" in scn else scn[0]
        base = (tm[hs]["year"] >= 1961) & (tm[hs]["year"] <= 1990)
        bm = tt(base)
        thr = {"tx90": GI.percentile_doy(X[hs]["tasmax"][bm], DOY[hs][bm], 90.0).float(),
               "tn10": GI.percentile_doy(X[hs]["tasmin"][bm], DOY[hs][bm], 10.0).float(),
               "pr95": (GI.percentile_doy(X[hs]["pr"][bm], DOY[hs][bm], 95.0) * GI.MM_DAY).float()}
        idx = lambda xs, yr, dy: GI.compute_indices(xs["tas"], xs["tasmax"], xs["tasmin"], xs["pr"], yr, dy,  # noqa: E731
                                                    thr["tx90"], thr["tn10"], thr["pr95"])
        # --- indices, moyennes mensuelles, gabarits d'entraînement
        Y = torch.cat([idx(X[s], tt(tm[s]["year"]), DOY[s]) for s in scn], 0)  # (n, 15, C)
        Gtr = torch.cat([Gs[s] for s in scn])
        M = {v: torch.cat([GI.monthly_means(X[s][v], YI[s], MO[s], len(YRS[s])) for s in scn], 0) for v in GI.VARS}
        coef = {v: GI.fit_monthly(Gtr, M[v]) for v in GI.VARS}
        off = np.cumsum([0] + [len(YRS[s]) for s in scn])
        tmpl = {v: torch.cat([GI.templates(X[s][v], M[v][off[i]:off[i + 1]], YI[s], MO[s], DOY[s], len(YRS[s]), v == "pr",
                                           interp=args.base_interp) for i, s in enumerate(scn)], 0) for v in GI.VARS}
        if args.qdm:
            # quantiles mensuels (17 niveaux) des années d'entraînement, linéaires en G ; QDM du gabarit vers la cible
            qa, qb, Mtr = {}, {}, {}
            for v in GI.VARS:
                Qs = torch.cat([QD.monthly_quantiles(X[s][v], YI[s], MO[s], DOY[s], len(YRS[s])) for s in scn], 0)
                qa[v], qb[v] = QD.fit_linear_G(Gtr, Qs)
                del Qs
                Mtr[v] = M[v]  # moyennes mensuelles des années d'entraînement (pour reconstituer les jours bruts du gabarit)
            mo_of_doy = torch.repeat_interleave(torch.arange(12, device=dev), GI._MONTH_LEN.to(dev).to(torch.long))

            def recon(G_t, sel, yi, mo, dy):
                out = {}
                for v in GI.VARS:
                    tp = tmpl[v][sel[v], :, torch.arange(C, device=dev)].T  # (365, C) anomalies ou ratios
                    My = Mtr[v][sel[v], :, torch.arange(C, device=dev)].T  # (12, C) moyennes mensuelles du gabarit
                    raw = tp * My[mo_of_doy] if v == "pr" else tp + My[mo_of_doy]  # (365, C) jours bruts du gabarit
                    x = raw[dy]  # (T, C) alignés sur l'axe cible
                    Gsrc = Gtr[sel[v]]  # (C,) G de l'année gabarit de chaque cellule
                    # quantiles source par cellule : a + b·G_src(c), (12, L, C)
                    Qsrc = torch.cummax(qa[v] + qb[v] * Gsrc[None, None, :].float(), dim=1).values  # (12, L, C)
                    Qtgt = QD.quantiles_at(qa[v], qb[v], G_t)  # (nt, 12, L, C)
                    out[v] = QD.map_sequence(x, mo, dy, Qsrc[mo], Qtgt[yi, mo], mult=(v == "pr"))
                    if v == "pr":
                        out[v] = out[v].clamp(min=0)
                return out
        elif args.morph:
            # statistiques de forme par année d'entraînement (concaténées) et leurs ajustements quadratiques en G
            tstats, coef_m = {}, {}
            for v in GI.VARS:
                parts = [GI.monthly_stats(X[s][v], YI[s], MO[s], len(YRS[s]), ratio=(v == "pr")) for s in scn]
                tstats[v] = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}
                coef_m[v] = {k: GI.fit_monthly(Gtr, tstats[v][k]) for k in tstats[v]}
            recon = lambda G_t, sel, yi, mo, dy: GI.reconstruct_morph(coef_m, G_t, tmpl, sel, yi, mo, dy, tstats, interp=args.base_interp)  # noqa: E731
        else:
            recon = lambda G_t, sel, yi, mo, dy: GI.reconstruct(coef, G_t, tmpl, sel, yi, mo, dy, interp=args.base_interp)  # noqa: E731
        # --- candidats : z² des résidus du fit quadratique des indices
        n = Y.shape[0]
        fit_rows = torch.ones(n, dtype=torch.bool, device=dev)
        if args.tgt_fit == "ssp" and "historical" in scn:
            i_h = scn.index("historical"); fit_rows[off[i_h]:off[i_h + 1]] = False
        # cibles : cY (toutes années) sert aux candidats, à la pluie et aux σ ; cYT (--tgt_fit) ne sert qu'aux cibles
        # température et à leur carte de confiance (le fit SSP-seul dégradait légèrement CDD/Rx5day)
        cY = GI.fit_quadratic(Gtr, Y.reshape(n, -1))
        cYlin = torch.linalg.lstsq(torch.stack([torch.ones_like(Gtr), Gtr], 1).to(torch.float64), Y.reshape(n, -1).to(torch.float64)).solution if args.pr_tgt == "lin" else None  # (2, 15·C) cibles pluie linéaires en G, toutes années
        pr_lin = lambda G_t: (torch.stack([torch.ones_like(G_t), G_t], 1).to(torch.float64) @ cYlin).reshape(len(G_t), 15, C).float()  # noqa: E731
        def pr_ll(G_t):
            """cibles pluie par régression locale linéaire en G (noyau gaussien h=args.pr_h) sur TOUTES les années d'entraînement → (ny, 15, C)"""
            Gf = Gtr.to(torch.float64); Gq = G_t.to(torch.float64); dG = Gf[None, :] - Gq[:, None]; wk = torch.exp(-0.5 * (dG / args.pr_h) ** 2)
            S0, S1, S2 = wk.sum(1, keepdim=True), (wk * dG).sum(1, keepdim=True), (wk * dG ** 2).sum(1, keepdim=True)
            Lm = wk * (S2 - dG * S1) / (S0 * S2 - S1 ** 2).clamp(min=1e-12)
            return (Lm @ Y.reshape(n, -1).to(torch.float64)).reshape(len(G_t), 15, C).float()
        pr_tgt_fn = pr_lin if args.pr_tgt == "lin" else (pr_ll if args.pr_tgt == "ll" else None)
        cYT = GI.fit_quadratic(Gtr[fit_rows], Y[fit_rows].reshape(int(fit_rows.sum()), -1)) if not bool(fit_rows.all()) else cY
        res = (Y.reshape(n, -1).to(torch.float64) - GI.predict_quadratic(cY, Gtr)).reshape(n, 15, C)
        s2 = (res**2).sum(0) / max(n - 3, 1)
        z2 = res**2 / s2.clamp(min=1e-12)[None]
        groups = SELECT_GROUPS[args.select]
        cand = {}
        for g, names in groups.items():
            ks = [GI.INDEX_ORDER.index(x) for x in names]
            cand[g] = torch.argsort(z2[:, ks].sum(1), 0)[:args.k]  # (k, C)
        # --- évaluation des rangs sur 1 année sur EVAL_STRIDE
        score = {g: torch.zeros((args.k, C), device=dev, dtype=torch.float64) for g in groups}
        ev = {}
        for s in scn:
            ymask = np.zeros(len(YRS[s]), bool); ymask[::EVAL_STRIDE] = True
            dm = tt(ymask[np.searchsorted(YRS[s], tm[s]["year"])])
            ev_years = YRS[s][ymask]
            ev[s] = {"dm": dm, "yi": tt(np.searchsorted(ev_years, tm[s]["year"][ymask.astype(bool)[np.searchsorted(YRS[s], tm[s]["year"])]])),
                     "mo": MO[s][dm], "doy": DOY[s][dm], "G": Gs[s][tt(ymask)], "yr": tt(tm[s]["year"])[dm],
                     "gt": Y[off[scn.index(s)]:off[scn.index(s) + 1]][tt(ymask)]}
        ev2 = ev
        if args.trust_offset >= 0:
            ev2 = {}
            for s in scn:
                ymask = np.zeros(len(YRS[s]), bool); ymask[args.trust_offset % EVAL_STRIDE::EVAL_STRIDE] = True
                dm = tt(ymask[np.searchsorted(YRS[s], tm[s]["year"])])
                ev_years = YRS[s][ymask]
                ev2[s] = {"dm": dm, "yi": tt(np.searchsorted(ev_years, tm[s]["year"][ymask.astype(bool)[np.searchsorted(YRS[s], tm[s]["year"])]])),
                          "mo": MO[s][dm], "doy": DOY[s][dm], "G": Gs[s][tt(ymask)], "yr": tt(tm[s]["year"])[dm],
                          "gt": Y[off[scn.index(s)]:off[scn.index(s) + 1]][tt(ymask)]}
        ar = torch.arange(C, device=dev)
        to_var = lambda sg: {v: sg[g] for g in groups for v in GROUP_VARS[g]}  # noqa: E731  groupe → variable
        for r in range(args.k):
            sel = to_var({g: cand[g][r] for g in groups})
            acc = torch.zeros((15, C), device=dev, dtype=torch.float64); cnt = torch.zeros_like(acc)
            for s in scn:
                e = ev[s]
                xs = recon(e["G"], sel, e["yi"], e["mo"], e["doy"])
                nn = GI.cell_nnse(e["gt"], idx(xs, e["yr"], e["doy"]))
                ok = torch.isfinite(nn)
                acc[ok] += nn[ok].to(torch.float64); cnt[ok] += 1
            nn_mean = torch.where(cnt > 0, acc / cnt.clamp(min=1), torch.zeros_like(acc))
            for g, names in groups.items():
                ks = [GI.INDEX_ORDER.index(x) for x in names]
                score[g][r] = nn_mean[ks].sum(0)
        best = {g: score[g].argmax(0) for g in groups}
        sel = to_var({g: cand[g][best[g], ar] for g in groups})
        # membres d'ensemble : rangs classés par score métrique (par cellule), du meilleur au K-ième
        order = {g: torch.argsort(score[g], 0, descending=True) for g in groups}  # (k, C)
        members = [to_var({g: cand[g][order[g][m], ar] for g in groups}) for m in range(min(args.ens, args.k))]
        selT, selP = sel["tasmax"], sel["pr"]  # sauvegarde (per_var : selT = gabarit de tasmax)
        score = {"T": score.get("T", score.get("tasmax")), "P": score["P" if "P" in score else "pr"]}
        kP = [GI.INDEX_ORDER.index(x) for x in GO.PR_ORDER]
        sigP = torch.sqrt(s2.reshape(15, C)[kP]).float()  # (6, C) σ résiduelle d'entraînement

        kT8 = [GI.INDEX_ORDER.index(x) for x in GO.T_ORDER]
        sigT = torch.sqrt(s2.reshape(15, C)[kT8]).float()  # (8, C)
        trustT = torch.ones((8, C), device=dev)
        members_tgt = [to_var({g: cand[g][order[g][m], ar] for g in groups}) for m in range(min(args.tgt_ens, args.k))]

        GfitL = Gtr[fit_rows].to(torch.float64); YfitL = Y[fit_rows].reshape(int(fit_rows.sum()), -1).to(torch.float64)
        shiftT = None; qmix = None
        if args.tgt_shift > 0 or args.shift_pr > 0:
            from climx_emulator import gpu_shift as GS
            don = [s_ for s_ in scn if s_ != "historical"]
            Xd = {v: torch.cat([X[s_][v] for s_ in don], 0) for v in GI.VARS}
            offs_d = np.cumsum([0] + [len(YRS[s_]) for s_ in don])
            yi_d = torch.cat([YI[s_] + int(offs_d[i_]) for i_, s_ in enumerate(don)]); mo_d = torch.cat([MO[s_] for s_ in don]); doy_d = torch.cat([DOY[s_] for s_ in don])
            g_d = torch.cat([Gs[s_] for s_ in don]); HIST2 = None
            QHG = (0.0, 1.0)
            if args.shift_qh_hi > 0:  # v220 : rampe relative au bord bas (G minimal des donneurs SSP, avant ajout éventuel de l'historique)
                r0_, r1_ = (float(x_) for x_ in args.shift_qh_ramp.split(",")); gm_ = float(g_d.min()); QHG = (gm_ + r0_, gm_ + r1_)
            if args.shift_hist > 0 and "historical" in scn:
                # donneurs historiques ≥ shift_hist (v41w : réduisent le biais de queue froide à faible G)
                assert not args.shift_emu, "--shift_hist incompatible avec --shift_emu"
                hm = tt(tm["historical"]["year"] >= args.shift_hist); y0h = int(np.searchsorted(YRS["historical"], args.shift_hist))
                yi_h = torch.cat([yi_d, YI["historical"][hm] - y0h + int(offs_d[-1])]); mo_h = torch.cat([mo_d, MO["historical"][hm]]); doy_h = torch.cat([doy_d, DOY["historical"][hm]])
                g_h = torch.cat([g_d, Gs["historical"][y0h:]])
                if args.shift_hist_idx: HIST2 = (hm, yi_h, mo_h, doy_h, g_h)  # v210 : 2e cible décalée réservée à --shift_hist_idx ; champs concaténés APRÈS la 1re cible (mémoire, 15/11)
                else: Xd = {v: torch.cat([Xd[v], X["historical"][v][hm]], 0) for v in GI.VARS}; yi_d, mo_d, doy_d, g_d = yi_h, mo_h, doy_h, g_h
            G_all = torch.cat([g_d, Gs[args.holdout] if args.holdout else G245])
            g_grid = torch.linspace(float(G_all.min()), float(G_all.max()), args.shift_grid, device=dev)
            if args.shift_grid_tab and args.shift_tab_dir: g_grid = tt(np.load(ROOT / args.shift_tab_dir / f"blk_{blk:02d}.npz")["g_grid"], torch.float32)
            qemu = None
            if args.shift_emu:
                # quantiles mensuels ÉMULÉS (v51) : rangs years.npz (hist, 126, 370, 585) ; cibles = tenu, ou ssp245 ajouté en fin d'axe (final)
                yz = np.load(ROOT / "results/v50_q/years.npz"); key = {(str(s_), int(y_)): i_ for i_, (s_, y_) in enumerate(zip(yz["scn"], yz["year"]))}
                tgt_scn = args.holdout if args.holdout else "ssp245"; qemu = {}
                for v in ("tas", "tasmax", "tasmin"):
                    E_ = np.load(ROOT / f"results/v51_qemu_all_{tgt_scn}_{v}.npy", mmap_mode="r")  # (n_all, 12, 17, 192, 288) float16
                    rows_e = np.load(ROOT / f"results/v51_qemu_rows_{tgt_scn}_{v}.npy"); pos = {int(r_): i_ for i_, r_ in enumerate(rows_e)}
                    don_rows = [pos[key[(s_, int(y_))]] for s_ in don for y_ in YRS[s_]]
                    tgt_rows = [pos[key[(args.holdout, int(y_))]] for y_ in YRS[args.holdout]] if args.holdout else [pos[len(yz["scn"]) + i_] for i_ in range(86)]
                    Eb = np.ascontiguousarray(E_[:, :, :, a:b, :]).reshape(E_.shape[0], 12, 17, C)
                    qemu[v] = (tt(Eb[don_rows], torch.float16), tt(Eb[tgt_rows], torch.float16)); del Eb
            qtab = None
            qmix = tt(np.load(ROOT / args.shift_qmix_file)["w"][a * NLON:b * NLON], torch.float32) if args.shift_qmix_file else None
            if args.shift_tab_dir:  # v150 : quantiles TabICL précalculés hors chaîne ; mêmes donneurs et même grille exigés
                zt = np.load(ROOT / args.shift_tab_dir / f"blk_{blk:02d}.npz")
                assert np.allclose(zt["g_d"], g_d.cpu().numpy(), atol=1e-5) and np.allclose(zt["g_grid"], g_grid.cpu().numpy(), atol=1e-5), "v150 : donneurs ou grille G différents"
                qtab = {v: (tt(zt[f"Qd_{v}"], torch.float32), tt(zt[f"Qg_{v}"], torch.float32)) for v in ("tas", "tasmax", "tasmin")}; del zt
            qtab_pr = None
            if args.shift_tab_pr_dir:  # v183 : quantiles TabICL de pluie (103 niveaux), mêmes donneurs et même grille exigés
                zp = np.load(ROOT / args.shift_tab_pr_dir / f"blk_{blk:02d}.npz")
                assert np.allclose(zp["g_d"], g_d.cpu().numpy(), atol=1e-5) and np.allclose(zp["g_grid"], g_grid.cpu().numpy(), atol=1e-5), "v183 : donneurs ou grille G différents"
                qtab_pr = (tt(zp["Qd_pr"], torch.float32), tt(zp["Qg_pr"], torch.float32)); del zp
            shiftT = GS.ShiftTarget(Xd, yi_d, mo_d, doy_d, g_d, idx, g_grid, scale=not args.shift_noscale, pr_scale=args.shift_pr > 0, log=(blk == s0),
                                    qdm_idx=set(filter(None, args.shift_qdm_idx.split(","))) or None, qemu=qemu, hd=args.shift_hd,
                                    qfit=args.shift_qdm_fit, qh=args.shift_qh, qh_hi=args.shift_qh_hi, qlev=args.shift_qlev, qmon=args.shift_qmon, qh_g=QHG, pr_kant=args.shift_pr_kant, qtab_pr=qtab_pr, qtab_pr_w=args.shift_tab_pr_w, qtab=qtab, qtab_w=args.shift_tab_w, qtab_idx=set(filter(None, args.shift_tab_idx.split(","))) or None, qh2=args.shift_qh2, qmix=qmix,
                                    keep2=bool(args.shift_rule_file) or args.dump_tgt_parts)
            shiftL = None
            if HIST2 is not None and args.shift_hist_tab_idx:  # v214 : cible décalée LL seule (donneurs SSP, sans TabICL ni pluie) pour isoler la moitié LL
                torch.cuda.empty_cache()
                shiftL = GS.ShiftTarget(Xd, yi_d, mo_d, doy_d, g_d, idx, g_grid, scale=not args.shift_noscale, pr_scale=False, log=False,
                                        qdm_idx=set(filter(None, args.shift_qdm_idx.split(","))) or None, qemu=None, hd=args.shift_hd,
                                        qfit=args.shift_qdm_fit, qh=args.shift_qh, qh_hi=args.shift_qh_hi, qlev=args.shift_qlev, qmon=args.shift_qmon, qh_g=QHG, pr_kant=False, qh2=args.shift_qh2, qmix=qmix)
            if HIST2 is not None:  # v210 : cible décalée avec donneurs historiques pour quelques indices (pas de quantiles TabICL : donneurs différents)
                hm_, yi_h, mo_h, doy_h, g_h = HIST2; tgtG_ = Gs[args.holdout] if args.holdout else G245
                torch.cuda.empty_cache(); Xd_h = {}
                for v in GI.VARS: Xd_h[v] = torch.cat([Xd[v], X["historical"][v][hm_]], 0); del Xd[v]
                gg_h = torch.linspace(float(torch.cat([g_h, tgtG_]).min()), float(torch.cat([g_h, tgtG_]).max()), args.shift_grid, device=dev)
                # 15/11 : pas de pluie dans cette 2e cible (pr_scale / pr_kant coupés : inutiles pour les indices T, et manque de mémoire en final à 293 donneurs)
                assert not any(n_ in GI.INDEX_ORDER[9:] for n_ in args.shift_hist_idx.split(",")), "--shift_hist_idx : indices de température seulement"
                shiftH = GS.ShiftTarget(Xd_h, yi_h, mo_h, doy_h, g_h, idx, gg_h, scale=not args.shift_noscale, pr_scale=False, log=(blk == s0),
                                        qdm_idx=set(filter(None, args.shift_qdm_idx.split(","))) or None, qemu=None, hd=args.shift_hd,
                                        qfit=args.shift_qdm_fit, qh=args.shift_qh, qh_hi=args.shift_qh_hi, qlev=args.shift_qlev, qmon=args.shift_qmon, qh_g=QHG, pr_kant=False, qh2=args.shift_qh2, qmix=qmix)
                del Xd_h, HIST2
                KH_ = [GI.INDEX_ORDER.index(n_) for n_ in filter(None, args.shift_hist_idx.split(","))]; shiftS = shiftT
                KHT_ = [GI.INDEX_ORDER.index(n_) for n_ in filter(None, args.shift_hist_tab_idx.split(","))]; wHT_ = float(args.shift_tab_w)
                assert not (set(KH_) & set(KHT_)), "--shift_hist_idx et --shift_hist_tab_idx disjoints"
                class _ShiftMix:
                    F2 = shiftS.F2
                    def __call__(self, G_t, second=False):
                        o = shiftS(G_t, second=second)
                        if second: return o
                        oh = shiftH(G_t); o = o.clone(); o[:, KH_] = oh[:, KH_]
                        if KHT_: o[:, KHT_] = o[:, KHT_] + wHT_ * (oh[:, KHT_] - shiftL(G_t)[:, KHT_])
                        return o
                shiftT = _ShiftMix()
            del Xd
        satF = None
        if args.sat_freq > 0:
            rows_s = torch.zeros(n, dtype=torch.bool, device=dev)
            for i_s, s_ in enumerate(scn):
                if s_ != "historical": rows_s[off[i_s]:off[i_s + 1] - 1] = True  # années SSP hors la dernière (2100, 364 j)
            satF = (Y[rows_s] >= 364.999).float().mean(0)  # (15, C)

        cposF = None
        if args.t_coh:  # v312 : moyenne des comptages POSITIFS (FD, SU) des années SSP d'entraînement, par case
            rows_c = torch.zeros(n, dtype=torch.bool, device=dev)
            for i_s, s_ in enumerate(scn):
                if s_ != "historical": rows_c[off[i_s]:off[i_s + 1] - 1] = True
            Yc_ = Y[rows_c][:, [GI.INDEX_ORDER.index("FD"), GI.INDEX_ORDER.index("SU")]].float(); pos_ = (Yc_ > 0.5).float()
            cposF = torch.where(pos_.sum(0) > 0, (Yc_ * pos_).sum(0) / pos_.sum(0).clamp(min=1.0), torch.ones_like(pos_[0])).clamp(min=1.0)  # (2, C)
            if blk == s0: print(f"    tramage cohérent : comptage positif moyen FD {float(cposF[0].mean()):.1f}, SU {float(cposF[1].mean()):.1f} ; cases à moyenne < 5 j : FD {float((cposF[0] < 5).float().mean()):.1%}, SU {float((cposF[1] < 5).float().mean()):.1%}", flush=True)
        STK = [GI.INDEX_ORDER.index(x) for x in filter(None, args.tgt_stack.split(","))]
        med = {}
        if STK:
            # deux étapes : indice ← moyennes saisonnières (ridge quadratique, années SSP) ; moyennes saisonnières ← G (quadratique)
            VARK = {"FD": "tasmin", "ID": "tasmax", "TNn": "tasmin", "CSDI": "tasmin", "TR": "tasmin", "SU": "tasmax", "TXx": "tasmax",
                    "WSDI": "tasmax", "GSL": "tas", "Rx5day": "pr", "CDD": "pr", "CWD": "pr", "R95p": "pr", "SDII": "pr", "R10mm": "pr"}
            SE = [(11, 0, 1), (2, 3, 4), (5, 6, 7), (8, 9, 10)]
            Gf = Gtr[fit_rows].to(torch.float64); Gm_ = Gf.mean()
            Bq = lambda g: torch.stack([torch.ones_like(g), g - Gm_, (g - Gm_) ** 2], 1)  # noqa: E731
            Pq = torch.linalg.pinv(Bq(Gf))  # (3, nf)
            for k in STK:
                v = VARK[GI.INDEX_ORDER[k]]
                Mv = M[v][fit_rows].to(torch.float64)  # (nf, 12, C)
                if v == "pr": Mv = torch.log1p(Mv.clamp(min=0) * 86400.0)
                Xs_ = torch.stack([Mv[:, list(se)].mean(1) for se in SE], 2)  # (nf, C, 4)
                cX = torch.einsum("kn,ncs->kcs", Pq, Xs_)
                vX = ((Xs_ - torch.einsum("nk,kcs->ncs", Bq(Gf), cX)) ** 2).mean(0)
                mu_, sd_ = Xs_.mean(0), Xs_.std(0) + 1e-9
                Z = (Xs_ - mu_) / sd_
                A = torch.cat([torch.ones_like(Z[..., :1]), Z, Z ** 2], 2).permute(1, 0, 2)  # (C, nf, 9)
                R_ = torch.eye(9, dtype=A.dtype, device=dev) * 1e-3 * A.shape[1]; R_[0, 0] = 0
                yk = Y[fit_rows][:, k].to(torch.float64).T  # (C, nf)
                beta = torch.linalg.solve(torch.einsum("cnp,cnq->cpq", A, A) + R_, torch.einsum("cnp,cn->cp", A, yk)[..., None])[..., 0]
                med[k] = (cX, mu_, sd_, vX / sd_ ** 2, beta)

        def med_pred(G_t, k):
            cX, mu_, sd_, vZ, beta = med[k]
            Xh = torch.einsum("tk,kcs->tcs", Bq(G_t.to(torch.float64)), cX); Zh = (Xh - mu_) / sd_
            Ah = torch.cat([torch.ones_like(Zh[..., :1]), Zh, Zh ** 2 + vZ[None]], 2)  # (ny, C, 9)
            return torch.einsum("tcp,cp->tc", Ah, beta).float()

        def ll_pred(G_t, h):
            g = G_t.to(torch.float64)[:, None]; dG = GfitL[None, :] - g
            w = torch.exp(-0.5 * (dG / h) ** 2)
            S0, S1, S2 = w.sum(1, keepdim=True), (w * dG).sum(1, keepdim=True), (w * dG**2).sum(1, keepdim=True)
            return ((w * (S2 - dG * S1) / (S0 * S2 - S1**2).clamp(min=1e-12)) @ YfitL).reshape(len(G_t), 15, C).float()

        def stack_k(G_t, k, base=None):
            """cible cumulée de l'indice k (ny, C) : moyenne (LL 0,5 ; LL 1,0 ; deux étapes)."""
            l05 = ll_pred(G_t, 0.5)[:, k] if base is None else base
            return (l05 + ll_pred(G_t, 1.0)[:, k] + med_pred(G_t, k)) / 3.0

        def tgt_GSL_base(G_t):
            iG0 = GI.INDEX_ORDER.index("GSL")
            if iG0 in STK:
                return stack_k(G_t, iG0)
            if args.gsl_local and args.tgt_local > 0:
                return ll_pred(G_t, args.tgt_local)[:, iG0]
            return GI.predict_quadratic(cYT, G_t).reshape(len(G_t), 15, C)[:, iG0].float()

        SHIFT_IDX = set(filter(None, args.tgt_shift_idx.split(","))) or set(GO.T_ORDER) | {"GSL"}
        SHIFT_W = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in filter(None, args.tgt_shift_w.split(","))}  # poids par indice
        w_of = lambda n: SHIFT_W.get(n, args.tgt_shift) if n in SHIFT_IDX else 0.0  # noqa: E731
        shiftW = torch.tensor([w_of(n) for n in GO.T_ORDER], device=dev)[None, :, None]
        shiftWG = w_of("GSL")
        SHIFT_W_REG = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in filter(None, args.tgt_shift_w_reg.split(","))}
        if SHIFT_W_REG and qmix is not None:  # v169 (06/11) : poids de la cible décalée PAR RÉGIME (cases à qmix > 0)
            reg_ = (qmix > 0).float()[None, :]; wv_ = torch.tensor([w_of(n) for n in GO.T_ORDER], device=dev)[:, None]
            wr_ = torch.tensor([SHIFT_W_REG.get(n, w_of(n)) for n in GO.T_ORDER], device=dev)[:, None]; shiftW = (wv_ + reg_ * (wr_ - wv_))[None]
            if "GSL" in SHIFT_W_REG: shiftWG = w_of("GSL") + reg_[0] * (SHIFT_W_REG["GSL"] - w_of("GSL"))
            if blk == s0: print(f"    poids de la cible décalée par régime : {SHIFT_W_REG} sur {float(reg_.mean()):.0%} des cases", flush=True)
        RULE = None
        if args.shift_rule_file:  # v172 (07/11) : cible = (1 − wq − wh)·base + wq·S(h) + wh·S(h2), poids par (indice, case) — règle (régime, indice) v171
            assert shiftT is not None and shiftT.F2 is not None, "--shift_rule_file exige --shift_qh2 > 0 et --shift_qdm_fit ll"
            zr = np.load(ROOT / args.shift_rule_file); rn = [str(x) for x in zr["idx"]]
            assert {"FD", "ID"} <= set(filter(None, args.shift_qdm_idx.split(","))) or not (zr["WQ"][[rn.index("FD"), rn.index("ID")]].any() or zr["WH"][[rn.index("FD"), rn.index("ID")]].any()), "FD/ID pondérés : les ajouter à --shift_qdm_idx"
            WQ_ = tt(zr["WQ"][:, a * NLON:b * NLON], torch.float32); WH_ = tt(zr["WH"][:, a * NLON:b * NLON], torch.float32)
            kr = [rn.index(n) for n in GO.T_ORDER]; RULE = (WQ_[kr][None], WH_[kr][None], WQ_[rn.index("GSL")], WH_[rn.index("GSL")])
            if blk == s0: print(f"    règle (régime, indice) {args.shift_rule_file} : poids moyens wq {float(WQ_.mean()):.3f}, wh {float(WH_.mean()):.3f}", flush=True)

        def tgt_GSL(G_t):
            out = tgt_GSL_base(G_t)
            if RULE is not None:
                kG_ = GI.INDEX_ORDER.index("GSL"); wq_, wh_ = RULE[2], RULE[3]
                return (1.0 - wq_ - wh_) * out + wq_ * shiftT(G_t)[:, kG_] + wh_ * shiftT(G_t, second=True)[:, kG_]
            if shiftT is not None and float(torch.as_tensor(shiftWG).max()) > 0:
                out = (1.0 - shiftWG) * out + shiftWG * shiftT(G_t)[:, GI.INDEX_ORDER.index("GSL")]
            return out

        emuT = None
        if args.tgt_emu:
            # cartes d'indices émulées (U-Net spatial v49, prédiction des 86 années cibles) mélangées aux cibles T par indice
            E_ = np.load(ROOT / args.tgt_emu, mmap_mode="r")  # (86, 15, 192, 288)
            emuT = tt(np.ascontiguousarray(E_[:, :, a:b, :]).reshape(86, 15, C), torch.float32)[:, kT8]
            EMU_IDX = set(filter(None, args.tgt_emu_idx.split(",")))
            emuW = torch.tensor([args.tgt_emu_w if n_ in EMU_IDX else 0.0 for n_ in GO.T_ORDER], device=dev)[None, :, None]
            if blk == s0:
                print(f"    cibles émulées ({args.tgt_emu}) : poids {args.tgt_emu_w} sur {sorted(EMU_IDX)}", flush=True)

        def tgt_T(G_t):
            out = tgt_T_base(G_t)
            if RULE is not None:
                out = (1.0 - RULE[0] - RULE[1]) * out + RULE[0] * shiftT(G_t)[:, kT8] + RULE[1] * shiftT(G_t, second=True)[:, kT8]
            elif shiftT is not None and args.tgt_shift > 0:
                out = (1.0 - shiftW) * out + shiftW * shiftT(G_t)[:, kT8]
            if emuT is not None and len(G_t) == 86:  # années cibles seulement (pas les années d'entraînement de la confiance / mémoire)
                out = (1.0 - emuW) * out + emuW * emuT
            return out

        def tgt_T_base(G_t):
            """Cibles des 8 indices T (ny, 8, C) : quadratique (cYT) ou régression locale linéaire (noyau h)."""
            if args.tgt_local <= 0:
                return GI.predict_quadratic(cYT, G_t).reshape(len(G_t), 15, C)[:, kT8].float()
            if STK:
                L05 = ll_pred(G_t, args.tgt_local); out = L05[:, kT8].clone()
                for j, k in enumerate(kT8):
                    if k in STK:
                        out[:, j] = stack_k(G_t, k, base=L05[:, k])
                return out
            g = G_t.to(torch.float64)[:, None]; dG = GfitL[None, :] - g  # (ny, n)
            w = torch.exp(-0.5 * (dG / args.tgt_local) ** 2)
            S0, S1, S2 = w.sum(1, keepdim=True), (w * dG).sum(1, keepdim=True), (w * dG**2).sum(1, keepdim=True)
            Lm = w * (S2 - dG * S1) / (S0 * S2 - S1**2).clamp(min=1e-12)
            return (Lm @ YfitL).reshape(len(G_t), 15, C)[:, kT8].float()

        icT = icG = None
        if args.ic_mem > 0:
            # résidu in-sample (même cible que tgt_T / GSL) des SSP d'entraînement en 2015-2017, moyenné : état initial commun
            iG_ = GI.INDEX_ORDER.index("GSL"); rT, rG = [], []
            for i_s, s_ in enumerate(scn):
                if s_ == "historical": continue
                r_ = torch.arange(int(off[i_s]), int(off[i_s]) + 3, device=dev)
                rT.append(Y[r_][:, kT8].float() - tgt_T(Gtr[r_]))
                rG.append(Y[r_][:, iG_].float() - tgt_GSL(Gtr[r_]))
            dec = (args.ic_mem * torch.tensor([1.0, 0.5, 0.25], device=dev))[:, None, None]
            selT = torch.tensor([float(n in args.ic_idx.split(",")) for n in GO.T_ORDER], device=dev)[None, :, None]
            icT = torch.stack(rT).mean(0) * dec * selT
            icG = torch.stack(rG).mean(0) * dec[:, 0] * float("GSL" in args.ic_idx.split(","))
            if blk == s0:
                print(f"    mémoire état initial : |résidu commun| moyen 2015 " + " ".join(f"{n}={icT[0, j].abs().mean():.2f}" for j, n in enumerate(GO.T_ORDER)), flush=True)

        GIDX = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in filter(None, args.G_idx_shift.split(","))}  # décalage de G par indice (cibles des années cibles)
        assert all(n_ in GO.T_ORDER or n_ == "GSL" for n_ in GIDX), f"--G_idx_shift : indices inconnus {GIDX}"
        if GIDX and blk == s0:
            print("    décalage de G par indice (cibles des années cibles seulement) : " + ", ".join(f"{n_}:{d_:+.3f} K" for n_, d_ in GIDX.items()), flush=True)

        def tgt_T_tgt(G_t):
            """cibles T des ANNÉES CIBLES : tgt_T, l'indice n recevant G_t + GIDX[n] (--G_idx_shift) ; les appels d'entraînement (mémoire, confiance) gardent tgt_T."""
            out = tgt_T(G_t)
            for n_, d_ in GIDX.items():
                if n_ in GO.T_ORDER:
                    j_ = GO.T_ORDER.index(n_); out = out.clone(); out[:, j_] = tgt_T(G_t + d_)[:, j_]
            return out

        def tgt_GSL_tgt(G_t):
            return tgt_GSL(G_t + GIDX["GSL"]) if "GSL" in GIDX else tgt_GSL(G_t)

        def target_all(G_t, yi, mo, dy, yr, tgt_years: bool = False):
            """Cibles (ny, 15, C) : quadratique, ou mélange avec l'espérance Monte-Carlo sur les K meilleurs gabarits."""
            q = GI.predict_quadratic(cY, G_t).reshape(len(G_t), 15, C).float()
            q[:, kT8] = tgt_T_tgt(G_t) if tgt_years else tgt_T(G_t)
            if pr_tgt_fn is not None: q[:, kP] = pr_tgt_fn(G_t)[:, kP]
            if not members_tgt:
                return q
            e = None
            for m_sel in members_tgt:
                p_m = idx(recon(G_t, m_sel, yi, mo, dy), yr, dy)
                e = p_m if e is None else e + p_m
            e = e / len(members_tgt)
            if args.tgt_ens_tonly:
                out = q.clone(); out[:, kT8] = args.tgt_mix * e[:, kT8] + (1.0 - args.tgt_mix) * q[:, kT8]; return out
            return args.tgt_mix * e + (1.0 - args.tgt_mix) * q

        if args.t_trust:
            # carte de confiance : sur les années d'évaluation d'entraînement, la cible quadratique bat-elle le gabarit retenu ?
            accT = torch.zeros((15, C), device=dev, dtype=torch.float64); accG = torch.zeros_like(accT); cnt = torch.zeros_like(accT)
            for s in scn:
                e = ev2[s]
                nn_t = GI.cell_nnse(e["gt"], idx(recon(e["G"], sel, e["yi"], e["mo"], e["doy"]), e["yr"], e["doy"]))
                nn_g = GI.cell_nnse(e["gt"], target_all(e["G"], e["yi"], e["mo"], e["doy"], e["yr"]))
                ok = torch.isfinite(nn_t) & torch.isfinite(nn_g)
                accT[ok] += nn_t[ok].to(torch.float64); accG[ok] += nn_g[ok].to(torch.float64); cnt[ok] += 1
            better = (accG > accT + 0.02 * cnt) & (cnt > 0)
            trustT = better[kT8].float()
            for name in filter(None, args.t_force.split(",")):
                trustT[GO.T_ORDER.index(name)] = 1.0
            if blk == s0:
                print("    confiance cibles T (part de cellules) : " + " ".join(f"{n}={trustT[j].mean():.0%}" for j, n in enumerate(GO.T_ORDER)), flush=True)

        NSK = None; NS_SEL = set(filter(None, args.ns_idx.split(","))); LAST_TGT = {}
        if args.ns_skew > 0:
            # v114 : moments conditionnels (au G cible) des résidus in-sample ; LL h=tgt_local sur les années SSP (T, GSL), quadratique toutes années (pluie)
            Gq_ = (Gs[args.holdout] if args.holdout else G245).to(torch.float64); hT_ = args.tgt_local if args.tgt_local > 0 else 0.65
            def _mom(Gf_, Rf_, h_):
                Kw_ = torch.exp(-0.5 * ((Gf_[None, :] - Gq_[:, None]) / h_) ** 2); Kw_ = Kw_ / Kw_.sum(1, keepdim=True)
                m1 = torch.einsum("tn,nkc->tkc", Kw_, Rf_); m2 = torch.einsum("tn,nkc->tkc", Kw_, Rf_ ** 2); m3 = torch.einsum("tn,nkc->tkc", Kw_, Rf_ ** 3)
                return (m2 - m1 ** 2).clamp(min=0.0), m3 - 3 * m1 * m2 + 2 * m1 ** 3
            RT_ = Y[fit_rows].to(torch.float64) - ll_pred(GfitL, hT_).to(torch.float64)
            RP_ = Y.to(torch.float64) - GI.predict_quadratic(cY, Gtr).reshape(n, 15, C).to(torch.float64)
            S2T_, K3T_ = _mom(GfitL, RT_, hT_); S2P_, K3P_ = _mom(Gtr.to(torch.float64), RP_, hT_); iG_ns = GI.INDEX_ORDER.index("GSL")
            NSK = dict(T=(S2T_[:, kT8].float(), K3T_[:, kT8].float()), G=(S2T_[:, iG_ns:iG_ns + 1].float(), K3T_[:, iG_ns:iG_ns + 1].float()), P=(S2P_[:, kP].float(), K3P_[:, kP].float()))
            if blk == s0:
                print(f"    correction NS (v114) λ={args.ns_skew}{' + rétrécissement' if args.ns_shrink else ''} sur {sorted(NS_SEL)} ; |κ3|/σ³ médian : " + " ".join(f"{n_}={float((K3T_[:, k_].abs() / S2T_[:, k_].clamp(min=1e-9) ** 1.5).median()):.2f}" for n_, k_ in zip(GO.T_ORDER, kT8)) + f" GSL={float((K3T_[:, iG_ns].abs() / S2T_[:, iG_ns].clamp(min=1e-9) ** 1.5).median()):.2f}", flush=True)
            del RT_, RP_
        def ns_fix(tgt, S2_, K3_, names, lo=None, hi=None):
            """tgt (86, k, C) → ŷ = tgt − λ (2(tgt−t̄)S2 [si ns_shrink] + K3)/D̃ pour les indices sélectionnés, borné à [lo, hi]."""
            sel_ = torch.tensor([float(n_ in NS_SEL) for n_ in names], device=dev)[None, :, None]
            tb = tgt.mean(0, keepdim=True); Dt = ((tgt - tb) ** 2).sum(0, keepdim=True) + S2_.sum(0, keepdim=True); ok_ = (Dt > 1e-6).float(); Dt = torch.where(Dt > 1e-6, Dt, torch.ones_like(Dt))
            l2_ = args.ns_shrink_lam if args.ns_shrink_lam > 0 else (args.ns_skew if args.ns_shrink else 0.0)
            corr = ((2 * (tgt - tb) * S2_) * (l2_ / args.ns_skew) if l2_ > 0 else 0.0) + K3_
            out = tgt - args.ns_skew * sel_ * ok_ * corr / Dt
            if lo is not None: out = torch.maximum(out, lo)
            if hi is not None: out = torch.minimum(out, hi)
            return out
        NSMC = {}
        def ns_mc_alpha(tg0, G_t):
            """v252 (30/11) : α* (1, 8, C) = argmax, sur --ns_mc mondes simulés depuis les années d'entraînement (résidus LL tirés à G voisin, bornes), de E[nNSE exact] de
            m + α·(ŷ − m), ŷ = cible simulée (cible + κ·erreur d'estimation LL simulée) passée par la correction NS ; égalité → α = 1."""
            gq = G_t.to(torch.float64); gf = GfitL
            dG = gf[None, :] - gq[:, None]; w_ = torch.exp(-0.5 * (dG / hT_) ** 2); S0, S1, S2 = w_.sum(1, keepdim=True), (w_ * dG).sum(1, keepdim=True), (w_ * dG ** 2).sum(1, keepdim=True)
            Wq = (w_ * (S2 - dG * S1) / (S0 * S2 - S1 ** 2).clamp(min=1e-12)).float()
            r = Y[fit_rows][:, kT8].float() - ll_pred(gf, hT_)[:, kT8]
            pf = torch.softmax(-0.5 * ((gf[:, None] - gf[None, :]) / hT_) ** 2, 1).float(); ph = torch.softmax(-0.5 * ((gq[:, None] - gf[None, :]) / hT_) ** 2, 1).float()
            gen = torch.Generator(device=dev).manual_seed(1000 + int(blk)); AL = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 1.25], device=dev)
            acc = torch.zeros((len(AL),) + tuple(tg0.shape[1:]), device=dev); cnt = torch.zeros(tuple(tg0.shape[1:]), device=dev)
            for _b in range(args.ns_mc):
                e = torch.einsum("tn,nkc->tkc", Wq, r[torch.multinomial(pf, 1, generator=gen)[:, 0]]) * args.ns_mc_kappa
                tr = torch.minimum(torch.maximum(tg0 + r[torch.multinomial(ph, 1, generator=gen)[:, 0]], loT_), hiT_)
                ys = ns_fix(torch.minimum(torch.maximum(tg0 + e, loT_), hiT_), NSK["T"][0], NSK["T"][1], GO.T_ORDER, loT_, hiT_); m = ys.mean(0, keepdim=True)
                var = tr.var(0, unbiased=False); ok = var > 1e-6
                for ia in range(len(AL)):
                    r2 = 1 - ((tr - (m + AL[ia] * (ys - m))) ** 2).mean(0) / var.clamp(min=1e-6); acc[ia] += torch.where(ok, r2 / (2 - r2), torch.zeros_like(r2))
                cnt += ok.float()
            acc[4] += 1e-6 * args.ns_mc
            A = AL[acc.argmax(0)]; A = torch.where(cnt > 0, A, torch.ones_like(A))
            sel_ = torch.tensor([n_ in args.ns_mc_idx.split(",") for n_ in GO.T_ORDER], device=dev)[:, None]; A = torch.where(sel_, A, torch.ones_like(A))
            print("    dosage par simulation (v252) κ=" + str(args.ns_mc_kappa) + " : α* moyen " + " ".join(f"{n_}={float(A[j].mean()):.2f}" for j, n_ in enumerate(GO.T_ORDER)), flush=True)
            return A[None]
        loT_ = torch.tensor([0.0 if n_ not in ("TXx", "TNn") else -1e9 for n_ in GO.T_ORDER], device=dev)[None, :, None]; hiT_ = torch.tensor([365.0 if n_ not in ("TXx", "TNn") else 1e9 for n_ in GO.T_ORDER], device=dev)[None, :, None]
        hiP_ = torch.tensor([365.0 if n_ in ("CDD", "CWD", "R10mm") else 1e9 for n_ in GO.PR_ORDER], device=dev)[None, :, None]
        prS_blk = None
        TGF_blk = None if TGF is None else tt(np.ascontiguousarray(TGF[:, TGF_IDX, a * NLON:b * NLON]), torch.float32)
        TGD_blk = None if TGD is None else torch.nan_to_num(tt(np.ascontiguousarray(TGD[:, :, a * NLON:b * NLON]), torch.float32), nan=0.0)
        TGDT_blk = None if TGDT is None else torch.nan_to_num(tt(np.ascontiguousarray(TGDT[:, :, a * NLON:b * NLON]), torch.float32), nan=0.0)
        if PRS is not None:
            prS_blk = (tt(np.ascontiguousarray(PRS[0][:, :, a * NLON:b * NLON]), torch.float32), tt(np.ascontiguousarray(PRS[1][:, :, a * NLON:b * NLON]), torch.float32))
            # 09/11 : diagnostic seul, sauté pour les blocs sans terre (8, 47) où max() sur un tenseur vide plantait
            if blk == s0 and bool(torch.isfinite(prS_blk[0]).any(dim=2).any(dim=0).all()):
                q_ = GI.predict_quadratic(cY, G245).reshape(len(G245), 15, C).float()[:, kP]; ok_ = torch.isfinite(prS_blk[0])
                print("    rétrécissement pluie (cases terre, par indice) : |quad fichier − quad calculée| max " + " ".join(f"{n_}={float((prS_blk[0][:, j_] - q_[:, j_])[ok_[:, j_]].abs().max()):.3g}" for j_, n_ in enumerate(GO.PR_ORDER))
                      + " ; |ZANA − quad| moyen " + " ".join(f"{n_}={float((prS_blk[1][:, j_] - q_[:, j_])[ok_[:, j_]].abs().mean()):.3g}" for j_, n_ in enumerate(GO.PR_ORDER)) + f" ; {int(ok_[0, 0].sum())} cases", flush=True)

        def maybe_opt(xs: dict, G_t: torch.Tensor, yi: torch.Tensor, dy: torch.Tensor, mo=None, yr=None,
                      stage: str = "all", u: float | None = None, cont: dict | None = None) -> dict:
            """stage « all » : chaîne complète (ordre historique) ; « cont » : parties continues seules (T optimisée, pluie) ;
            « disc » : réparations discrètes T/vagues/GSL sur `cont`, tramées par u."""
            if not (args.pr_opt or args.pr_repair or args.t_opt):
                return xs
            if members_tgt and mo is not None:
                tg_all = target_all(G_t, yi, mo, dy, yr, tgt_years=True)
            else:
                tg_all = GI.predict_quadratic(cY, G_t).reshape(len(G_t), 15, C).float()
                tg_all[:, kT8] = tgt_T_tgt(G_t)
                if pr_tgt_fn is not None: tg_all[:, kP] = pr_tgt_fn(G_t)[:, kP]
            if prS_blk is not None and len(G_t) == 86:  # années cibles : (1−λ)·quad + λ·cible analogue (cases terre)
                za_ = prS_blk[1]; mix_ = (1.0 - args.pr_shrink_lam) * tg_all[:, kP] + args.pr_shrink_lam * za_
                tg_all = tg_all.clone(); tg_all[:, kP] = torch.where(torch.isfinite(za_), mix_, tg_all[:, kP])
            if TGF_blk is not None and len(G_t) == 86:  # cibles externes (TabICL) des indices sélectionnés, cases terre
                tg_all = tg_all.clone(); tg_all[:, TGF_IDX] = torch.where(torch.isfinite(TGF_blk), TGF_blk, tg_all[:, TGF_IDX])
            tg = tg_all[:, kP].float()  # cibles pluie (ny, 6, C)
            if shiftT is not None and args.shift_pr > 0:
                tg = (1.0 - args.shift_pr) * tg + args.shift_pr * shiftT(G_t)[:, kP]
            if TGD_blk is not None and len(G_t) == 86:  # v202 : écart rang faible − LL des cibles pluie (années cibles), bornes [0, 365] pour CDD/CWD/R10mm
                tg = torch.minimum(torch.clamp(tg + TGD_blk, min=0.0), hiP_)
            tgT = tg_all[:, kT8].float()  # cibles température
            if icT is not None and len(G_t) == 86:  # séries de test (2015-2100) seulement
                tgT = tgT.clone(); tgT[:3] += icT
            if TGDT_blk is not None and len(G_t) == 86:  # v218 : écart des cibles température (années cibles), avant la correction NS, bornes des comptages
                tgT = torch.minimum(torch.maximum(tgT + TGDT_blk, loT_), hiT_)
            if NSK is not None and len(G_t) == 86:  # v114 : correction de Nash-Sutcliffe des cibles T et pluie des années cibles
                tgT0_ = tgT
                tgT = ns_fix(tgT, NSK["T"][0], NSK["T"][1], GO.T_ORDER, loT_, hiT_); tg = ns_fix(tg, NSK["P"][0], NSK["P"][1], GO.PR_ORDER, torch.zeros((), device=dev), hiP_)
                if args.ns_mc > 0:  # v252 : dosage optimal de la tendance par simulation, calculé une fois par bloc
                    if "A" not in NSMC: NSMC["A"] = ns_mc_alpha(tgT0_, G_t)
                    mT_ = tgT.mean(0, keepdim=True); tgT = torch.minimum(torch.maximum(mT_ + NSMC["A"] * (tgT - mT_), loT_), hiT_)
            if len(G_t) == 86 and stage != "disc": LAST_TGT["T"] = tgT.detach(); LAST_TGT["P"] = tg.detach()  # cibles finales (contrôle sortie vs cible en CV)
            xs = dict(xs) if cont is None else dict(cont)
            pr0 = xs["pr"]
            if args.t_opt and stage != "disc":
                xs["tas"], xs["tasmax"], xs["tasmin"] = GO.optimise_temp(
                    xs["tas"], xs["tasmax"], xs["tasmin"], yi, dy, thr["tx90"], thr["tn10"], tgT, sigT,
                    steps=args.t_steps, lam=args.t_lam, log=(blk == s0), trust=trustT)
            if stage == "cont":
                if args.pr_opt or args.pr_repair:
                    xs["pr"] = GO.optimise_pr(xs["pr"], yi, dy, thr["pr95"], tg, sigP, steps=args.opt_steps if args.pr_opt else 0,
                                              lam=args.opt_lam, log=False, repair=args.pr_repair, refine=args.pr_refine)
                return xs
            if args.t_repair:
                sf4 = None if satF is None else satF[[GI.INDEX_ORDER.index(x) for x in ("FD", "SU", "ID", "TR")]]
                xs["tasmax"], xs["tasmin"] = GO.repair_t_counts(xs["tasmax"], xs["tasmin"], yi, dy, tgT, trust=trustT,
                                                                extremes=args.t_rep_ext, log=(blk == s0 and u is None), sat_freq=sf4,
                                                                p_sat=args.sat_freq, u=u, coh=cposF, K=args.dither if args.dither > 1 else None, coh2=args.t_coh2)
            if args.spell_repair:
                cw, cc = (float(v) for v in args.spell_cut.split(","))
                xs["tasmax"], xs["tasmin"] = GO.repair_spells(xs["tasmax"], xs["tasmin"], xs["tas"], yi, dy, thr["tx90"], thr["tn10"], tgT,
                                                              trust=trustT, cut=(cw, cc), dmax=args.spell_dmax, log=(blk == s0 and (u is None or u < 0.1)), u=u,
                                                              K=args.dither if (args.dither > 1 and args.spell_K) else None, iters2=args.spell_iters2)
            if args.gsl_repair:
                iG = GI.INDEX_ORDER.index("GSL")
                tgG = tgt_GSL_tgt(G_t)
                if icG is not None and len(G_t) == 86:
                    tgG = tgG.clone(); tgG[:3] += icG
                if NSK is not None and len(G_t) == 86:
                    tgG = ns_fix(tgG[:, None, :], NSK["G"][0], NSK["G"][1], ["GSL"], torch.zeros((), device=dev), torch.full((), 365.0, device=dev))[:, 0]
                if len(G_t) == 86: LAST_TGT["G"] = tgG.detach()
                xs["tas"] = GO.repair_gsl(xs["tas"], yi, dy, tgG, log=(blk == s0 and u is None),
                                          sat_freq=None if satF is None else satF[iG], p_sat=args.sat_freq, u=u)
                if args.gsl_build:
                    xs["tas"] = GO.repair_gsl_build(xs["tas"], yi, dy, tgG, dmax=args.gsl_build_dmax, log=(blk == s0 and (u is None or u < 0.1)),
                                                    sat_freq=None if satF is None else satF[iG], p_sat=args.sat_freq, u=u, K=args.dither if args.dither > 1 else None,
                                                    tasmin=xs["tasmin"] if args.gsl_bounds else None, tasmax=xs["tasmax"] if args.gsl_bounds else None)
            if args.t_ext_final:  # v181 : TXx/TNn exacts après repair_spells (qui déplace les extrêmes)
                xs["tasmax"], xs["tasmin"] = GO.exact_extremes(xs["tasmax"], xs["tasmin"], yi, dy, tgT, trust=trustT)
            if args.phys_fix:  # v181 : cohérence physique des champs journaliers (v180 : violations 5e-5 à 1e-3 des jours)
                tx_, tn_ = torch.maximum(xs["tasmax"], xs["tasmin"]), torch.minimum(xs["tasmax"], xs["tasmin"])
                xs["tasmax"], xs["tasmin"], xs["tas"] = tx_, tn_, torch.minimum(torch.maximum(xs["tas"], tn_), tx_)
            if stage == "disc" and args.pr_dither and u is not None and args.pr_repair:
                xs["pr"] = GO.repair_pr_disc(xs["pr"], yi, dy, tg, u, r10=not args.pr_dither_no_r10)
                if args.pr_exact > 0:
                    xs["pr"] = GO.exact_pr(xs["pr"], yi, dy, thr["pr95"], tg, rounds=args.pr_exact, iters=args.pr_exact_iters, revert_tol=args.pr_exact_tol, log=(blk == s0 and u < 0.1), sig=sigP if args.pr_exact_best else None, best=args.pr_exact_best)
            if stage == "disc" or not (args.pr_opt or args.pr_repair):
                return xs
            xs["pr"] = GO.optimise_pr(xs["pr"], yi, dy, thr["pr95"], tg, sigP, steps=args.opt_steps if args.pr_opt else 0,
                                      lam=args.opt_lam, log=(blk == s0), repair=args.pr_repair, refine=args.pr_refine)
            if blk == s0:  # diagnostic : indices exacts vs cibles, avant / après
                yr = tt(np.unique(np.asarray(yi.cpu()))) if False else None
                for lab, p in (("avant", pr0), ("après", xs["pr"])):
                    e = idx({"tas": None, "tasmax": None, "tasmin": None, "pr": p} | {k: v for k, v in xs.items() if k != "pr"},
                            yi + 2000, dy)[:, kP]  # années relabellisées : seules les bornes d'année comptent
                    d = (e - tg)
                    print("    " + lab + " : " + "  ".join(f"{n} biais {d[:, j].mean():+.2f} MAE {d[:, j].abs().mean():.2f}"
                                                            for j, n in enumerate(GO.PR_ORDER)), flush=True)
            return xs

        def untie(xs: dict, dy) -> dict:
            """Lève les égalités exactes au seuil float32 (jours copiés des gabarits donneurs) : tasmax == tx90[doy] → tx90 − 1e-3 K,
            tasmin == tn10[doy] → tn10 + 1e-3 K ; sinon xclim (seuil float64, |Δ| ≤ 1,5e-5 K) tranche parfois autrement que nous (WSDI 99,95 %)."""
            tx, tn = thr["tx90"][dy], thr["tn10"][dy]
            xs = dict(xs)
            xs["tasmax"] = torch.where(xs["tasmax"] == tx, tx - 1e-3, xs["tasmax"])
            xs["tasmin"] = torch.where(xs["tasmin"] == tn, tn + 1e-3, xs["tasmin"])
            # GSL (28/10) : xclim 0.62 compte tas >= 5 °C (comparaison float32), nous tas > 5 °C → un jour pile à 278,15 K passe à −1e-3 K
            t5 = torch.tensor(278.15, dtype=xs["tas"].dtype, device=xs["tas"].device)
            xs["tas"] = torch.where(xs["tas"] == t5, t5 - 1e-3, xs["tas"])
            # R95p (29/10) : pr (mm/j, float32) == pr95[doy] → xclim (seuil float64 juste en dessous) le compte, nous non
            # (bloc 03, 2042, −76,8° : Δ 1,4e-8 mm/j) → pr95 − 1e-3 mm/j (≥ 0)
            p95 = thr["pr95"][dy]
            tie = (xs["pr"] * GI.MM_DAY == p95) & (p95 > 0)
            xs["pr"] = torch.where(tie, (p95 - 1e-3).clamp(min=0.0) / GI.MM_DAY, xs["pr"])
            return xs

        def predict(G_t, yi, mo, dy, yr, save_prefix: Path | None = None):
            """Indices prédits : série unique (sel) ou moyenne des indices sur les K membres ; save_prefix : champs journaliers par membre."""
            if args.dither > 1:
                xc = maybe_opt(recon(G_t, sel, yi, mo, dy), G_t, yi, dy, mo, yr, stage="cont")
                acc = None
                for m in range(args.dither):
                    xm = untie(maybe_opt(None, G_t, yi, dy, mo, yr, stage="disc", u=(m + 0.5) / args.dither, cont=xc), dy)
                    p_m = idx(xm, yr, dy)
                    if save_prefix is not None:
                        save_member(save_prefix, m, xm, (a, b))
                    acc = p_m if acc is None else acc + p_m
                return acc / args.dither
            if args.ens <= 1:
                xm = untie(maybe_opt(recon(G_t, sel, yi, mo, dy), G_t, yi, dy, mo, yr), dy)
                if save_prefix is not None:
                    save_member(save_prefix, 0, xm, (a, b))
                return idx(xm, yr, dy)
            acc = None
            for m, m_sel in enumerate(members):
                xm = untie(maybe_opt(recon(G_t, m_sel, yi, mo, dy), G_t, yi, dy), dy)
                if save_prefix is not None:
                    save_member(save_prefix, m, xm, (a, b))
                p_m = idx(xm, yr, dy)
                acc = p_m if acc is None else acc + p_m
            return acc / len(members)

        if args.dump_tgt_parts and args.holdout:  # v176 (07/11) : composantes des cibles de la chaîne pour l'ajustement des poids, sans optimisation
            h_ = args.holdout; Gh_ = Gs[h_]; out_p = out / f"parts_{blk:02d}.npz"
            np.savez(out_p, base_T=tgt_T_base(Gh_).cpu().numpy(), base_G=tgt_GSL_base(Gh_).cpu().numpy(), S=shiftT(Gh_).cpu().numpy(), S2=shiftT(Gh_, second=True).cpu().numpy(),
                     icT=(icT.cpu().numpy() if icT is not None else np.zeros(0)), gt=idx(X[h_], tt(tm[h_]["year"]), DOY[h_]).cpu().numpy(), rows=np.array([a, b]), T_ORDER=np.array(GO.T_ORDER))
            print(f"bloc {blk:2d} : composantes des cibles écrites ({time.time()-t0:.0f}s)", flush=True); del X, tmpl, M, Y; torch.cuda.empty_cache(); continue
        extra = {}
        if args.holdout:
            # --- CV pleine résolution : prédire le scénario tenu, nNSE par cellule × indice vs sa vérité (torch)
            h = args.holdout
            pred_h = predict(Gs[h], YI[h], MO[h], DOY[h], tt(tm[h]["year"]))
            gt_h = idx(X[h], tt(tm[h]["year"]), DOY[h])
            extra = {"pred_holdout": pred_h.cpu().numpy().astype(np.float32), "gt_holdout": gt_h.cpu().numpy().astype(np.float32),
                     "holdout_years": YRS[h],
                     **{f"tgt_{k_}_holdout": v_.cpu().numpy().astype(np.float32) for k_, v_ in LAST_TGT.items()},
                     # instrument (interdit en soumission) : réponse forcée directe en espace des indices
                     "direct_holdout": GI.predict_quadratic(cY, Gs[h]).reshape(len(Gs[h]), 15, C).float().cpu().numpy(),
                     "direct_ssp_holdout": GI.predict_quadratic(cYT, Gs[h]).reshape(len(Gs[h]), 15, C).float().cpu().numpy()}
            if args.save_train_idx:
                extra.update({"train_idx": Y.cpu().numpy().astype(np.float32), "train_G": Gtr.cpu().numpy(),
                              "train_scn": np.concatenate([[s] * len(YRS[s]) for s in scn]),
                              "train_year": np.concatenate([YRS[s] for s in scn]), "holdout_G": Gs[h].cpu().numpy()})
            if args.save_monthly:
                for v in GI.VARS:
                    extra[f"train_M_{v}"] = M[v].cpu().numpy().astype(np.float32)
                    extra[f"holdout_M_{v}"] = GI.monthly_means(X[h][v], YI[h], MO[h], len(YRS[h])).cpu().numpy().astype(np.float32)
        # --- ssp245 (inutile en CV : on ne garde que le tenu ; évite une optimisation coûteuse)
        if args.holdout:
            pred = torch.zeros((86, 15, C), device=dev)
        else:
            pred = predict(G245, yi245, mo245, doy245, tt(tax["year"]),
                           save_prefix=None if daily is None else daily / f"blk_{blk:02d}")  # (86, 15, C)
            assert pred.shape == (86, 15, C) and torch.isfinite(pred).all()
        # écriture atomique : un crash ne laisse pas de bloc tronqué ; via un descripteur ouvert, sinon np.savez
        # ajouterait « .npz » au nom temporaire et le glob « blk_*.npz » de l'assemblage le prendrait pour un bloc
        if not args.holdout: extra.update({f"tgt_{k_}": v_.cpu().numpy().astype(np.float32) for k_, v_ in LAST_TGT.items()})  # v306 (12/12) : cibles finales sauvegardées aussi en mode final (compensation cible → sortie) ; aucun effet sur le calcul
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, pred=pred.cpu().numpy().astype(np.float32), selT=selT.cpu().numpy(), selP=selP.cpu().numpy(),
                     scoreT=score["T"].cpu().numpy(), scoreP=score["P"].cpu().numpy(), rows=np.array([a, b]),
                     train_years=np.concatenate([YRS[s] for s in scn]), **extra)
        tmp.rename(path)
        del X, tmpl, M, Y; torch.cuda.empty_cache()
        ranks = " ".join(f"{g}={int(best[g].float().median())+1}" for g in best)
        print(f"bloc {blk:2d} lat[{a}:{b}] C={C} : {time.time()-t0:.0f}s | rang médian {ranks} | "
              f"GPU {torch.cuda.max_memory_allocated(dev)/1e9:.1f} Go", flush=True)


if __name__ == "__main__":
    main()
