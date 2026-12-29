"""v310 (12/12) — compensation cible → sortie, version ITÉRABLE (généralise v306). Nouvel écart de cibles = écart ayant produit la passe précédente
− facteur × (sortie de la passe précédente − cible D'ORIGINE). La cible d'origine est celle d'une passe sans compensation (COMP_TGT_TAG) : dans une passe
compensée, les cibles sauvegardées sont déjà décalées. Aucune vérité n'est utilisée.
Usage : v310_delta_compensation.py <tenu|final> <tag de la passe précédente> <npz des écarts de cette passe> <npz de sortie>
Variables : COMP_TGT_TAG (tag de la passe d'origine, défaut = même tag) ; COMP_IDX (indices compensés, défaut TXx,TNn,WSDI,CSDI,Rx5day,R95p,SDII) ;
COMP_RESET (indices remis à l'écart d'origine) + COMP_BASE0 (npz des écarts d'origine) ; COMP_FAC (défaut 1)."""

import glob, os, sys, numpy as np
from climx_emulator import cvfold_common as cf
from climx_emulator.config import ROOT

ROOT = str(ROOT)
held, tag, base, out = sys.argv[1:5]
IO = cf.IDX
N = 192 * 288
fac = float(os.environ.get("COMP_FAC", "1"))
tag0 = os.environ.get("COMP_TGT_TAG", tag)
TO = ["FD", "SU", "ID", "TR", "TXx", "TNn", "WSDI", "CSDI"]
PR = ["Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]
SEL = [x for x in os.environ.get("COMP_IDX", "TXx,TNn,WSDI,CSDI,Rx5day,R95p,SDII").split(",") if x]
RST = [x for x in os.environ.get("COMP_RESET", "").split(",") if x]
assert all(x in TO[4:] + ["Rx5day", "R95p", "SDII"] for x in SEL + RST), "indices non compensables (comptages et GSL exclus)"
kp, kt, kq = ("pred_holdout", "tgt_T_holdout", "tgt_P_holdout") if held != "final" else ("pred", "tgt_T", "tgt_P")
zb = np.load(f"{ROOT}/{base}")
D = zb["D"].astype(np.float32).copy()
DT = zb["DT"].astype(np.float32).copy()
fs = sorted(glob.glob(f"{ROOT}/results/full_gpu/{tag}/blk_[0-9][0-9].npz"))
st = {n: [] for n in SEL}
if RST:
    z0 = np.load(f"{ROOT}/{os.environ['COMP_BASE0']}")
    for n in RST:
        if n in TO:
            DT[:, TO.index(n)] = z0["DT"][:, TO.index(n)]
        else:
            D[:, PR.index(n)] = z0["D"][:, PR.index(n)]
for f in fs:
    z = np.load(f)
    zt = z if tag0 == tag else np.load(f"{ROOT}/results/full_gpu/{tag0}/{os.path.basename(f)}")
    r0, r1 = z["rows"]
    c = slice(r0 * 288, r1 * 288)
    p = z[kp].astype(np.float64)
    for n in SEL:
        if n in TO:
            e = np.nan_to_num(p[:, IO.index(n)] - zt[kt][:, TO.index(n)].astype(np.float64))
            DT[:, TO.index(n), c] -= (fac * e).astype(np.float32)
        else:
            e = np.nan_to_num(p[:, IO.index(n)] - zt[kq][:, PR.index(n)].astype(np.float64))
            D[:, PR.index(n), c] -= (fac * e).astype(np.float32)
        st[n].append(np.sqrt((e**2).mean()))
assert np.isfinite(D).all() and np.isfinite(DT).all()
np.savez(f"{ROOT}/{out}", D=D, DT=DT, holdout=zb["holdout"])
print(
    f"{held} ({len(fs)} blocs de {tag}, cibles d'origine {tag0}) : écart quadratique sortie − cible d'origine "
    + " ".join(f"{n} {np.mean(v):.3f}" for n, v in st.items())
    + (f" ; remis à l'origine : {RST}" if RST else "")
    + f" → {out} (facteur {fac})"
)
