"""Synthesis-route-specific design. With the route feature of s28 (extended data, 30 paper-bootstrap models, seeds 300+b), for each
of the five route classes at 873 K (typical laboratory):
  (1) coded quadratic response surface over the Box-Behnken design of the main text (Mn 0.09-0.15, Sb 0.03-0.09, AgSbTe2 0-10 mol%),
      fitted to each bootstrap model; a term is supported when its 5th-95th percentile excludes zero;
  (2) optimum of the mean model surface on a 9^3 grid of the design region, with the 10th-90th percentile over the bootstrap models;
  (3) ranking of the literature-supported candidates of s28 (5 dopant hosts x {no phase, AgSbTe2, AgBiTe2, Cu2Te at 3/5/7/10 mol%});
  (4) data support: papers, papers at 800-900 K and papers with Mn, Sb and an Ag-class phase; a route is flagged as weakly supported
      when it has fewer than 5 papers at 800-900 K, fewer than 3 papers with Mn or with Sb, or fewer than 2 papers with an Ag-class phase.
Run from the workspace root (see RUN_ORDER.md)."""
import os, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers, ghost_elements
os.chdir(os.environ.get("SNTE_ROOT", os.getcwd()))
from itertools import product
from pymatgen.core import Composition
O = "paper/results/v32/"; os.makedirs(O, exist_ok=True)
# ---- setup identical to s28 sections 1 and 3 (route labels, features, 30 bootstrap models with the route feature)
LAB = "paper/results/v32/route_labels.csv"
if os.path.exists("work/route/pdfproc/labels.csv"):              # study workspace: labels from the experimental sections (as in s28)
    src = open("paper/code/s28_design.py").read(); setup = src.split("# ---------------- 2. does the route feature help?")[0]
    ns = {}; exec(compile(setup, "s28_setup", "exec"), ns); A, fr = ns["A"], ns["fr"]
    A[["doi", "route"]].drop_duplicates("doi").to_csv(LAB, index=False)
else:                                                             # package workspace: stored labels
    FR = {}
    def fr(f):
        if f not in FR: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
        return FR[f]
    A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl").reset_index(drop=True)
    st = pd.read_pickle("work/starry_tab.pkl")[["SID", "DOI"]].drop_duplicates("SID"); st["SID"] = st.SID.astype(str)
    A["doi"] = A.SID.map(dict(zip(st.SID, st.DOI))).fillna(A.SID.str.replace(r"^[NR]:", "", regex=True)).str.lower()
    L = pd.read_csv(LAB); A["route"] = A.doi.map(dict(zip(L.doi, L.route))).fillna("unknown")
RC = A.groupby("route").agg(papers=("SID", "nunique"), records=("ZT", "size")); RC["papers_800_900"] = A[A["T"] >= 800].groupby("route").SID.nunique()
RC["papers_Mn"] = A[A.ex.map(lambda d: "Mn" in d)].groupby("route").SID.nunique(); RC["papers_Sb"] = A[A.ex.map(lambda d: "Sb" in d)].groupby("route").SID.nunique()
RC["papers_Ag_phase"] = A[A.ph_class == "Ag"].groupby("route").SID.nunique(); RC = RC.fillna(0).astype(int)
CL = ["Cu", "Ag", "M2+", "M3+", "other"]; ELS = sorted({e for f in A.comp for e in fr(f)} | ghost_elements(A)); Tv = A["T"].values; rev = (A.src == "review").values
XE = np.array([[fr(f).get(e, 0) for e in ELS] for f in A.comp]); PH = np.c_[A.ph_frac.values, np.array([(A.ph_class == c).values for c in CL]).T.astype(float)]
RT = sorted(A.route.unique()); XR = np.array([(A.route == r).values for r in RT]).T.astype(float)
X3R = np.c_[XE, Tv, rev, PH, XR]; y = A.ZT.values
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
pid = arch(A.SID.unique()); M = []
for b in range(30):
    bs = np.random.default_rng(300 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
    idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values; M.append(mk(b).fit(X3R[idx], y[idx], sample_weight=sw))
def feat(cc, T, route, ph=None, f=0.0, r=0):
    tot = sum(cc.values()); host = {"Sn": 1 - tot, "Te": 1.0}; host.update(cc); c_ = Composition(host)
    if ph and f > 0: c_ = c_ * (1 - f) + Composition(ph) * f
    d = c_.fractional_composition.as_dict(); cl = {"Cu2Te": "Cu", "AgSbTe2": "Ag", "AgBiTe2": "Ag", "MnTe": "M2+"}.get(ph, "none") if (ph and f > 0) else "none"
    return [d.get(e, 0) for e in ELS] + [T, r, f if (ph and f > 0) else 0.0, *[float(cl == k) for k in CL]] + [float(route == q) for q in RT]
def pred(F): return np.array([m.predict(np.array(F)) for m in M])
uncode = lambda a, b, c: (0.12 + 0.03 * a, 0.06 + 0.03 * b, 0.05 + 0.05 * c)
def F_of(Z, route): return [feat({"Mn": mn, "Sb": sb}, 873, route, "AgSbTe2", ag) for mn, sb, ag in (uncode(*z) for z in Z)]
def quad_X(Z):
    a, b, c = Z.T; return np.c_[np.ones(len(Z)), a, b, c, a * b, a * c, b * c, a ** 2, b ** 2, c ** 2]
TERMS = ["b0", "Mn", "Sb", "Ag", "Mn x Sb", "Mn x Ag", "Sb x Ag", "Mn^2", "Sb^2", "Ag^2"]
BBD = np.array([p for p in product([-1, 0, 1], repeat=3) if sum(abs(np.array(p))) == 2] + [(0, 0, 0)], float)
GRID = np.array(list(product(np.linspace(-1, 1, 9), repeat=3)))
hosts = {"Mn 0.10 + Sb 0.089": {"Mn": 0.10, "Sb": 0.089}, "Bi 0.03 + Mn 0.10": {"Bi": 0.03, "Mn": 0.10}, "Mn 0.165": {"Mn": 0.165}, "Bi 0.03 + Zn 0.077": {"Bi": 0.03, "Zn": 0.077}, "Mn 0.12 + Sb 0.06": {"Mn": 0.12, "Sb": 0.06}}
cand = [(h, ph, f) for h in hosts for ph in [None, "AgSbTe2", "AgBiTe2", "Cu2Te"] for f in ([0] if ph is None else [0.03, 0.05, 0.07, 0.10])]
coef_rows, opt_rows, top_rows = [], [], []
for route in [r for r in RT if r != "unknown"]:
    PB = pred(F_of(BBD, route)); beta = np.array([np.linalg.lstsq(quad_X(BBD), PB[i], rcond=None)[0] for i in range(len(M))])
    for j, t in enumerate(TERMS):
        q05, q95 = np.quantile(beta[:, j], [.05, .95])
        coef_rows.append(dict(route=route, term=t, mean=beta[:, j].mean(), q05=q05, q95=q95, supported=bool(q05 > 0 or q95 < 0)))
    PG = pred(F_of(GRID, route)); mg = PG.mean(0); k = int(mg.argmax()); mn, sb, ag = uncode(*GRID[k])
    sup = RC.loc[route]; weak = []
    if sup.papers_800_900 < 5: weak.append("<5 papers at 800-900 K")
    if sup.papers_Mn < 3: weak.append("<3 Mn papers")
    if sup.papers_Sb < 3: weak.append("<3 Sb papers")
    if sup.papers_Ag_phase < 2: weak.append("<2 Ag-class papers" if sup.papers_Ag_phase else "no Ag-class paper (AgSbTe2 extrapolated)")
    opt_rows.append(dict(route=route, papers=int(sup.papers), papers_800_900=int(sup.papers_800_900), papers_Mn=int(sup.papers_Mn), papers_Sb=int(sup.papers_Sb), papers_Ag_phase=int(sup.papers_Ag_phase),
                         support="supported" if not weak else "weak: " + "; ".join(weak), opt_Mn=mn, opt_Sb=sb, opt_AgSbTe2=ag, opt_ZT=mg[k],
                         opt_q10=np.quantile(PG[:, k], .1), opt_q90=np.quantile(PG[:, k], .9), centre_ZT=pred(F_of(np.zeros((1, 3)), route)).mean(), surface_range=mg.max() - mg.min()))
    PC = pred([feat(hosts[h], 873, route, ph, f) for h, ph, f in cand]); mc = PC.mean(0)
    for rank, i in enumerate(np.argsort(-mc)[:5], 1):
        h, ph, f = cand[i]; top_rows.append(dict(route=route, rank=rank, composition=h + (f" + {int(round(f * 100))} mol% {ph}" if ph else ""), ZT=mc[i], q10=np.quantile(PC[:, i], .1), q90=np.quantile(PC[:, i], .9)))
C = pd.DataFrame(coef_rows); C.to_csv(O + "route_rsm_coefficients.csv", index=False)
P = pd.DataFrame(opt_rows); P.to_csv(O + "route_optima.csv", index=False)
T = pd.DataFrame(top_rows); T.to_csv(O + "route_top_candidates.csv", index=False)
pd.set_option("display.width", 250)
print(C.pivot(index="term", columns="route", values="mean").round(3).loc[TERMS].to_string())
print(C[C.supported].groupby("route").term.apply(list).to_string())
print(P.round(3).to_string(index=False)); print(T.round(3).to_string(index=False))
