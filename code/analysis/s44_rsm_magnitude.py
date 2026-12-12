"""Absolute size of the model response surfaces at 873 K (SI Section S4, Fig. S5b).
Retrains the 30 paper-bootstrap models of s24c_extended.py (same data, seeds and settings), checks that the
quadratic-vs-model R2 reproduces rsm_adequacy.csv, and reports for each model and property how much the model
surface varies over the 9^3 design grid (range and 5th-95th percentile span, absolute and relative to the centre)."""
import os, json, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers, ghost_elements
from pymatgen.core import Composition
from itertools import product
os.chdir(os.environ.get("SNTE_ROOT", os.getcwd())); O = "paper/results/v27/"; os.makedirs(O, exist_ok=True); V16 = "paper/results/v16/"
A = pd.read_pickle(V16 + "snte_300_900_corrected.pkl")
FR = {}
def fr(f):
    if f not in FR: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
    return FR[f]
CL = ["Cu", "Ag", "M2+", "M3+", "other"]
ELS = sorted({e for f in A.comp for e in fr(f)} | ghost_elements(A)); Tv = A["T"].values; isrev = (A.src == "review").values
XE = np.array([[fr(f).get(e, 0) for e in ELS] for f in A.comp])
X3 = np.c_[XE, Tv, isrev, A.ph_frac.values, np.array([(A.ph_class == c).values for c in CL]).T.astype(float)]
Y = {"ZT": A.ZT.values, "S": A.S.values, "logsig": np.log10(A.sigma.clip(lower=1e-3)).values, "kappa": A.kappa.values}
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
pid = arch(A.SID.unique())
def boot(B, targets=("ZT",), seed0=100):
    out = []
    for b in range(B):
        bs = np.random.default_rng(seed0 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
        idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
        out.append({t: mk(b).fit(X3[idx], Y[t][idx], sample_weight=sw) for t in targets})
    return out
def feat(cc, T, rev, ph=None, f=0.0):
    tot = sum(v for k, v in cc.items()); host = {"Sn": 1 - tot, "Te": 1.0}; host.update(cc); c = Composition(host)
    if ph: c = c * (1 - f) + Composition(ph) * f
    d = c.fractional_composition.as_dict(); cl = {"Cu2Te": "Cu", "Cu2Se": "Cu", "AgCuTe": "Cu", "AgSbTe2": "Ag", "AgBiTe2": "Ag", "MnTe": "M2+", "CdSe": "M2+", "Bi2Te3": "M3+"}.get(ph, "none") if ph else "none"
    return [d.get(e, 0) for e in ELS] + [T, rev, f if ph else 0.0, *[float(cl == k) for k in CL]]
LV = {"Mn": (0.09, 0.12, 0.15), "Sb": (0.03, 0.06, 0.09), "AgSbTe2": (0.0, 0.05, 0.10)}
def uncode(a, b, c): return LV["Mn"][1] + a * 0.03, LV["Sb"][1] + b * 0.03, LV["AgSbTe2"][1] + c * 0.05
BBD = np.array([p for p in product([-1, 0, 1], repeat=3) if sum(abs(np.array(p))) == 2] + [(0, 0, 0)] * 3, float)
def F_of(codes, T=873, rev=0):
    out = []
    for a, b, c in codes:
        mn, sb, f = uncode(a, b, c); out.append(feat({"Mn": mn, "Sb": sb}, T, rev, "AgSbTe2" if f > 1e-9 else None, f))
    return np.array(out)
def quad_X(Z):
    a, b, c = Z.T; return np.c_[np.ones(len(Z)), a, b, c, a * b, a * c, b * c, a ** 2, b ** 2, c ** 2]
M30 = boot(30, targets=("ZT", "S", "logsig", "kappa"), seed0=300)
G1 = np.linspace(-1, 1, 9); GRID = np.array(list(product(G1, G1, G1))); FB, FG = F_of(BBD), F_of(GRID)
ic = int(np.where((GRID == 0).all(1))[0][0]); rows = []
for b, m_ in enumerate(M30):
    for t in ["ZT", "S", "logsig", "kappa"]:
        yb = m_[t].predict(FB); beta = np.linalg.lstsq(quad_X(BBD), yb, rcond=None)[0]; yg = m_[t].predict(FG).astype(float); yq = quad_X(GRID) @ beta
        r2 = 1 - ((yg - yq) ** 2).sum() / ((yg - yg.mean()) ** 2).sum(); c0 = yg[ic]; rng = yg.max() - yg.min(); span = np.quantile(yg, .95) - np.quantile(yg, .05)
        rel = (10 ** rng - 1) if t == "logsig" else rng / abs(c0)          # log10(sigma): range as a factor of sigma
        rels = (10 ** span - 1) if t == "logsig" else span / abs(c0)
        rows.append(dict(model=b, target=t, R2_quad_vs_model=r2, centre=c0, range=rng, span90=span, sd=yg.std(), range_rel=rel, span90_rel=rels))
R = pd.DataFrame(rows); R.to_csv(O + "rsm_magnitude_by_model.csv", index=False)
ref = pd.read_csv(V16 + "rsm_adequacy.csv").sort_values(["model", "target"]).reset_index(drop=True)
chk = R[["model", "target", "R2_quad_vs_model"]].sort_values(["model", "target"]).reset_index(drop=True)
dmax = float(np.abs(chk.R2_quad_vs_model.values - ref.R2_quad_vs_model.values).max()); print("max |R2 - stored R2|:", dmax)
# between-model spread at the centre point (how much the surface depends on the training papers)
cen = R.groupby("target").centre.agg(lambda v: np.quantile(v, .9) - np.quantile(v, .1)).rename("centre_q10_q90")
S = R.groupby("target").agg(R2_median=("R2_quad_vs_model", "median"), centre_median=("centre", "median"), range_median=("range", "median"),
                            range_q10=("range", lambda v: np.quantile(v, .1)), range_q90=("range", lambda v: np.quantile(v, .9)),
                            span90_median=("span90", "median"), range_rel_median=("range_rel", "median"), span90_rel_median=("span90_rel", "median")).join(cen)
S.to_csv(O + "rsm_magnitude_summary.csv"); pd.set_option("display.width", 220); print(S.round(4).to_string())
json.dump(dict(max_abs_diff_R2_vs_stored=dmax), open(O + "rsm_magnitude_check.json", "w"), indent=1)
# ---- mean surface over the 30 models: size, quadratic adequacy and the share of grid variance carried by each factor
PG = {t: np.array([m_[t].predict(FG) for m_ in M30]).astype(float) for t in ["ZT", "S", "logsig", "kappa"]}
PB = {t: np.array([m_[t].predict(FB) for m_ in M30]).astype(float) for t in ["ZT", "S", "logsig", "kappa"]}
mrows = []
for t in PG:
    yg = PG[t].mean(0); beta = np.linalg.lstsq(quad_X(BBD), PB[t].mean(0), rcond=None)[0]; yq = quad_X(GRID) @ beta
    r2 = 1 - ((yg - yq) ** 2).sum() / ((yg - yg.mean()) ** 2).sum(); span = np.quantile(yg, .95) - np.quantile(yg, .05); c0 = yg[ic]
    d = pd.DataFrame(GRID, columns=["Mn", "Sb", "Ag"]).assign(y=yg); vt = yg.var()
    share = {f"share_{k}": d.groupby(k).y.mean().var(ddof=0) / vt for k in ["Mn", "Sb", "Ag"]}
    # signal-to-noise: variance of the mean surface over the grid vs mean between-model variance at a grid point
    snr = yg.var() / PG[t].var(0, ddof=1).mean()
    wq = float((np.quantile(PG[t], .9, axis=0) - np.quantile(PG[t], .1, axis=0)).mean())   # between-model 10-90% width, mean over grid points
    mrows.append(dict(target=t, R2_quad_mean_surface=r2, centre=c0, span90=span, span90_rel=(10 ** span - 1) if t == "logsig" else span / abs(c0),
                      range=yg.max() - yg.min(), between_model_sd=np.sqrt(PG[t].var(0, ddof=1).mean()), grid_var_over_model_var=snr,
                      model_q10_q90=wq, model_q10_q90_rel=(10 ** wq - 1) if t == "logsig" else wq / abs(c0), **share))
MS = pd.DataFrame(mrows).set_index("target"); MS.to_csv(O + "rsm_mean_surface.csv"); print(MS.round(3).to_string())
