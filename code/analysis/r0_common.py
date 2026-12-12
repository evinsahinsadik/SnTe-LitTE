"""Shared helpers for the experiment-planning analyses: data, features, models, single-band functions."""
import json, re, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.integrate import quad
OUT = "paper/results/planning/"; import os; os.makedirs(OUT, exist_ok=True)
FIX = {"51254": ("Gd", "Ge")}       # Starrydata2 lists Gd for 10.1039/d3ee02482b; the paper (and its abstract) uses Ge
ANION = {"Se", "S", "I", "Cl", "Br", "O", "F"}
FR = {}
def fr(f):
    if f not in FR:
        try: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
        except Exception: FR[f] = None
    return FR[f]
def load():
    A = pd.read_pickle("paper/results/v9/snte_300_900_phases.pkl").copy()
    for sid, (a, b) in FIX.items():
        m = A.SID == sid; A.loc[m, "comp"] = A.loc[m, "comp"].str.replace(a, b, regex=False)
    from pymatgen.core.periodic_table import Element
    ok = A.comp.map(lambda f: fr(f) is not None and all(Element.is_valid_symbol(k) for k in fr(f)))
    print("dropped records with invalid element symbols:", int((~ok).sum()), sorted(set(A.loc[~ok, "comp"]))[:5])
    A = A[ok].copy()
    A["ex"] = [{k: v for k, v in fr(f).items() if k not in ("Sn", "Te")} for f in A.comp]; A["nd"] = A.ex.map(len)
    A["set"] = A.ex.map(lambda d: "+".join(sorted(d)) or "SnTe"); A["rev"] = (A.src == "review").astype(float)
    A["doi"] = A.SID.str.replace(r"^[NR]:", "", regex=True)
    t = pd.read_pickle("work/starry_tab.pkl")[["SID", "DOI"]].drop_duplicates("SID"); t["SID"] = t.SID.astype(str)
    A["doi"] = A.SID.map(dict(zip(t.SID, t.DOI))).fillna(A.doi)
    A = A[A[["S", "sigma", "kappa", "ZT"]].notna().all(1) & (A.sigma > 0) & (A.kappa > 0)].reset_index(drop=True)
    A["logsig"] = np.log10(A.sigma)
    return A
def elements(A):
    from r_paper_order import ghost_elements
    return sorted({e for f in A.comp for e in fr(f)} | ghost_elements(A))
def X_of(comps, T, rev, ELS):
    rows = []
    for c, t_, r_ in zip(comps, T, rev):
        d = fr(c) if isinstance(c, str) else c
        rows.append([d.get(e, 0) for e in ELS] + [t_, r_])
    return np.array(rows, float)
def mk(s=0): return xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=2, random_state=s)
TARGETS = ["ZT", "S", "logsig", "kappa"]
def boot_fit(X, Y, sids, B, seed0=100):
    """paper-level bootstrap ensemble; returns list of dicts target->model"""
    pid = pd.unique(sids); out = []
    for b in range(B):
        bs = np.random.default_rng(seed0 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
        idx = np.where(pd.Series(sids).isin(w.index).values)[0]; sw = pd.Series(sids[idx]).map(w).values
        out.append({t: mk(b).fit(X[idx], Y[t][idx], sample_weight=sw) for t in TARGETS})
    return out
def boot_pred(models, X):
    return {t: np.array([m[t].predict(X) for m in models]) for t in TARGETS}
def comp_string(d):
    """formula per SnTe formula unit from a dopant dict of per-formula-unit amounts"""
    cat = sum(v for k, v in d.items() if k not in ANION); an = sum(v for k, v in d.items() if k in ANION)
    parts = [("Sn", 1 - cat)] + [(k, v) for k, v in sorted(d.items()) if k not in ANION] + [("Te", 1 - an)] + [(k, v) for k, v in sorted(d.items()) if k in ANION]
    return "".join(f"{e}{v:.3g}" if abs(v - 1) > 1e-9 else e for e, v in parts if v > 1e-9)
def per_fu(ex):        # atomic fraction -> amount per SnTe formula unit (2 atoms)
    return {k: 2 * v for k, v in ex.items()}
# ---------------- single parabolic band
kB, e, me, h = 1.380649e-23, 1.602176634e-19, 9.1093837e-31, 6.62607015e-34; KE = kB / e * 1e6
ETA = np.linspace(-12, 60, 4321)
def _Fj(j, x): return quad(lambda t: t ** j / (1 + np.exp(np.clip(t - x, -700, 700))), 0, max(60, x + 60), limit=200)[0]
_F0 = np.log1p(np.exp(ETA)); _F1 = np.array([_Fj(1, x) for x in ETA]); _F2 = np.array([_Fj(2, x) for x in ETA]); _Fh = np.array([_Fj(0.5, x) for x in ETA])
_s = 2 * _F1 / _F0 - ETA; _l = (3 * _F0 * _F2 - 4 * _F1 ** 2) / _F0 ** 2
_BG = np.logspace(-2.5, 1.5, 801); _ZM = np.array([(_s ** 2 * _F0 * b / (1 + _l * _F0 * b)).max() for b in _BG])
def spb(S_uVK, sig_Scm, kap, T):
    eta = np.interp(-np.abs(S_uVK) / KE, -_s, ETA); f0 = np.log1p(np.exp(eta)); sig = np.asarray(sig_Scm) * 100
    sE0 = sig / f0; L = np.interp(eta, ETA, _l) * (KE * 1e-6) ** 2; kL = np.asarray(kap) - L * sig * T
    muw = sE0 / (8 * np.pi * e * (2 * me * kB * T) ** 1.5 / (3 * h ** 3)) * 1e4
    B = np.where(kL > 0.05, (KE * 1e-6) ** 2 * sE0 * T / np.maximum(kL, 0.05), np.nan)
    ztm = np.interp(np.log10(np.where(np.isnan(B), 1e-3, B)), np.log10(_BG), _ZM)
    return eta, muw, kL, B, np.where(np.isnan(B), np.nan, ztm)
def hall_p(S_uVK, T, mstar):
    eta = np.interp(-np.abs(S_uVK) / KE, -_s, ETA)
    return 4 * np.pi * (2 * mstar * me * kB * T / h ** 2) ** 1.5 * np.interp(eta, ETA, _Fh) / 1e6
