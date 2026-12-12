"""Synthesis routes (labels, counts, route feature in paper-grouped validation, route-specific response surfaces and optima),
response-surface sensitivity (Sb range, Bi instead of Sb, AgBiTe2, 800 K), support counts, and checks of the
sub-additive pair interactions (pairs in >= 2 papers, smooth kernel model, measured same-paper interactions)."""
import json, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers, ghost_elements
from pymatgen.core import Composition
from itertools import product
from sklearn.metrics import r2_score
O = "paper/results/v18/"; A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl").reset_index(drop=True)
FR = {}
def fr(f):
    if f not in FR: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
    return FR[f]
st = pd.read_pickle("work/starry_tab.pkl")[["SID", "DOI"]].drop_duplicates("SID"); st["SID"] = st.SID.astype(str)
A["doi"] = A.SID.map(dict(zip(st.SID, st.DOI))).fillna(A.SID.str.replace(r"^[NR]:", "", regex=True)).str.lower()
# ---------------- 1. route labels: manual labels of 76 Starrydata2 papers + 24 papers labelled here from their experimental sections
L = pd.read_csv("work/route/pdfproc/labels.csv"); L["doi"] = L.DOI.str.lower()
def cat(syn, con):
    syn, con = str(syn), str(con)
    if syn.startswith("Melting + ball milling") or syn.startswith("Mechanical"): return "Ball milling (MA or melting + BM)"
    if syn.startswith("Melting"): return "Melting + SPS" if con.startswith("SPS") else ("Melting + hot pressing" if con.startswith("Hot pressing") else "Melting, other consolidation")
    return "Solution, crystal growth or other"
ROUTE = {d: cat(s, c) for d, s, c in zip(L.doi, L.syn, L.con)}
MANUAL = {"10.1007/s10853-019-03502-y": "Melting + SPS", "10.1016/j.mtphys.2019.100158": "Solution, crystal growth or other", "10.1021/acs.inorgchem.3c03991": "Solution, crystal growth or other",
          "10.1016/j.jallcom.2019.07.220": "Melting + hot pressing", "10.1039/c9tc01184f": "Melting, other consolidation", "10.3390/molecules29204974": "Melting, other consolidation",
          "10.1021/acsami.9b05880": "Melting + hot pressing", "10.1016/j.jallcom.2021.161651": "Melting, other consolidation", "10.1016/j.matlet.2025.139244": "Ball milling (MA or melting + BM)",
          "10.1002/smll.201902493": "Melting + hot pressing", "10.1021/acssuschemeng.3c00929": "Melting + SPS", "10.1002/asia.202400130": "Solution, crystal growth or other",
          "10.1016/j.jallcom.2026.187615": "Melting + hot pressing", "10.1016/j.mssp.2024.108877": "Melting + SPS", "10.1016/j.cej.2025.165143": "Ball milling (MA or melting + BM)",
          "10.1016/j.mtphys.2026.102242": "Melting + SPS", "10.1039/d1ee01977e": "Melting, other consolidation", "10.1039/d6tc00054a": "Melting + SPS", "10.1016/j.jallcom.2023.170182": "Melting + SPS",
          "10.1002/smll.202310692": "Melting + SPS", "10.1021/acsaem.3c02314": "Melting + SPS"}
ROUTE.update(MANUAL); A["route"] = A.doi.map(ROUTE).fillna("unknown")
RC = A.groupby("route").agg(papers=("SID", "nunique"), records=("ZT", "size")); RC["papers_800_900"] = A[A["T"] >= 800].groupby("route").SID.nunique()
RC["papers_Mn"] = A[A.ex.map(lambda d: "Mn" in d)].groupby("route").SID.nunique(); RC["papers_Sb"] = A[A.ex.map(lambda d: "Sb" in d)].groupby("route").SID.nunique()
RC["papers_Ag_phase"] = A[A.ph_class == "Ag"].groupby("route").SID.nunique(); RC = RC.fillna(0).astype(int); RC.to_csv(O + "route_counts.csv"); print(RC)
# ---------------- 2. does the route feature help? paper-grouped CV on labelled papers, with and without route
CL = ["Cu", "Ag", "M2+", "M3+", "other"]; ELS = sorted({e for f in A.comp for e in fr(f)} | ghost_elements(A)); Tv = A["T"].values; rev = (A.src == "review").values
XE = np.array([[fr(f).get(e, 0) for e in ELS] for f in A.comp]); PH = np.c_[A.ph_frac.values, np.array([(A.ph_class == c).values for c in CL]).T.astype(float)]
RT = sorted(A.route.unique()); XR = np.array([(A.route == r).values for r in RT]).T.astype(float)
X3 = np.c_[XE, Tv, rev, PH]; X3R = np.c_[X3, XR]; y = A.ZT.values
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
lab = (A.route != "unknown").values; ev = lab & (A.nd.values > 0) & ~rev; out = []
for rep in range(5):
    u = np.array(sorted(A.SID[lab].unique())); g = A.SID.map(dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5))).fillna(-1).values
    for name, X in [("without route", X3), ("with route", X3R)]:
        p = np.full(len(A), np.nan)
        for k in range(5):
            tr, te = lab & (g != k), lab & (g == k); p[te] = mk(rep).fit(X[tr], y[tr]).predict(X[te])
        r2a = np.mean([r2_score(y[ev & (Tv == T)], p[ev & (Tv == T)]) for T in [300, 400, 500, 600, 700, 800, 850, 900] if (ev & (Tv == T)).sum() >= 10])
        r2h = np.mean([r2_score(y[ev & (Tv == T)], p[ev & (Tv == T)]) for T in [800, 850, 900] if (ev & (Tv == T)).sum() >= 10])
        out.append(dict(rep=rep, model=name, R2_perT=r2a, R2_perT_800_900=r2h, MAE=np.nanmean(np.abs(p[ev] - y[ev]))))
RV_ = pd.DataFrame(out); RV_.to_csv(O + "route_feature_cv.csv", index=False); print(RV_.groupby("model")[["R2_perT", "R2_perT_800_900", "MAE"]].agg(["mean", "std"]).round(3))
# ---------------- 3. route-specific predictions with the route feature (30 paper-bootstrap models on all data)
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
rows = []
for route in [r for r in RT if r != "unknown"]:
    P = pred([feat({}, 873, route), feat({"Mn": 0.12, "Sb": 0.06}, 873, route), feat({"Mn": 0.12, "Sb": 0.06}, 873, route, "AgSbTe2", 0.05),
              feat({"Mn": 0.09, "Sb": 0.06}, 873, route, "AgSbTe2", 0.05), feat({"Mn": 0.15, "Sb": 0.06}, 873, route, "AgSbTe2", 0.05),
              feat({"Mn": 0.12, "Sb": 0.03}, 873, route, "AgSbTe2", 0.05), feat({"Mn": 0.12, "Sb": 0.09}, 873, route, "AgSbTe2", 0.05)]).mean(0)
    hosts = {"Mn 0.10 + Sb 0.089": {"Mn": 0.10, "Sb": 0.089}, "Bi 0.03 + Mn 0.10": {"Bi": 0.03, "Mn": 0.10}, "Mn 0.165": {"Mn": 0.165}, "Bi 0.03 + Zn 0.077": {"Bi": 0.03, "Zn": 0.077}, "Mn 0.12 + Sb 0.06": {"Mn": 0.12, "Sb": 0.06}}
    cand = [(h, ph, f) for h in hosts for ph in [None, "AgSbTe2", "AgBiTe2", "Cu2Te"] for f in ([0] if ph is None else [0.03, 0.05, 0.07, 0.10])]
    pc = pred([feat(hosts[h], 873, route, ph, f) for h, ph, f in cand]).mean(0); kb = int(pc.argmax())
    sup = RC.loc[route]; ok = (sup.papers_800_900 >= 5) and (sup.papers_Mn >= 1) and (sup.papers_Sb >= 1)
    rows.append(dict(route=route, papers=int(sup.papers), papers_800_900=int(sup.papers_800_900), applicability="inside" if ok else "outside (sparse data)", pristine_873=P[0], host_873=P[1], host_AgSbTe2_5=P[2],
                     AgSbTe2_effect=P[2] - P[1], Mn_effect=P[4] - P[3], Sb_effect=P[6] - P[5], best=f"{cand[kb][0]}" + (f" + {int(cand[kb][2]*100)}% {cand[kb][1]}" if cand[kb][1] else ""), best_ZT=pc[kb]))
RS = pd.DataFrame(rows); RS.to_csv(O + "route_design.csv", index=False); pd.set_option("display.width", 250); print(RS.round(3).to_string(index=False))
# ---------------- 4. response-surface sensitivity with the extended model (no route), 30 bootstrap models
src = open("paper/code/s24c_extended.py").read().split("# ------------------------------------------------------------------ 2. candidate search")[0]
ns = {}; exec(compile(src, "s24c_setup", "exec"), ns)
M30 = ns["boot"](30, targets=("ZT", "S"), seed0=300); featn = ns["feat"]
def quad_X(Z):
    a, b, c = Z.T; return np.c_[np.ones(len(Z)), a, b, c, a * b, a * c, b * c, a ** 2, b ** 2, c ** 2]
TERMS = ["b0", "A", "B", "C", "AB", "AC", "BC", "A2", "B2", "C2"]
BBD = np.array([p for p in product([-1, 0, 1], repeat=3) if sum(abs(np.array(p))) == 2] + [(0, 0, 0)], float)
def rsm(name, lvA, lvB, lvC, elB="Sb", ph="AgSbTe2", T=873):
    def un(v, lv): return lv[0] + (v + 1) / 2 * (lv[1] - lv[0])
    F = [featn({"Mn": un(a, lvA), elB: un(b, lvB)}, T, 0, ph if un(c, lvC) > 1e-9 else None, un(c, lvC)) for a, b, c in BBD]
    B = np.array([np.linalg.lstsq(quad_X(BBD), m["ZT"].predict(np.array(F)), rcond=None)[0] for m in M30])
    r = dict(design=name)
    for i, t_ in enumerate(TERMS[1:], 1): r[t_] = B[:, i].mean(); r[t_ + "_sup"] = bool(np.quantile(B[:, i], .05) > 0 or np.quantile(B[:, i], .95) < 0)
    G = np.array(list(product(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21), np.linspace(-1, 1, 11)))); q = quad_X(G) @ B.mean(0); k = q.argmax()
    r.update(opt_Mn=un(G[k, 0], lvA), opt_B=un(G[k, 1], lvB), opt_C=un(G[k, 2], lvC), opt_ZT=q[k]); return r
SEN = [rsm("main: Mn 0.09-0.15, Sb 0.03-0.09, AgSbTe2 0-10%, 873 K", (0.09, 0.15), (0.03, 0.09), (0, 0.10)),
       rsm("Sb range 0.03-0.16 (Mn+Sb data range)", (0.09, 0.15), (0.03, 0.16), (0, 0.10)),
       rsm("Mn range 0.05-0.12 (Mn+Sb data range)", (0.05, 0.12), (0.03, 0.09), (0, 0.10)),
       rsm("Bi instead of Sb (0.02-0.06)", (0.09, 0.15), (0.02, 0.06), (0, 0.10), elB="Bi"),
       rsm("AgBiTe2 instead of AgSbTe2", (0.09, 0.15), (0.03, 0.09), (0, 0.10), ph="AgBiTe2"),
       rsm("same design at 800 K", (0.09, 0.15), (0.03, 0.09), (0, 0.10), T=800)]
SE = pd.DataFrame(SEN); SE.to_csv(O + "rsm_sensitivity.csv", index=False); print(SE.round(3).to_string(index=False))
# ---------------- 5. support counts
sup = dict(AgSbTe2_phase_records=int((A.ph == "AgSbTe2").sum()), AgSbTe2_phase_papers=int(A[A.ph == "AgSbTe2"].SID.nunique()),
           Ag_class_phase_papers=int(A[A.ph_class == "Ag"].SID.nunique()), Ag_class_phase_records=int((A.ph_class == "Ag").sum()), Ag_class_phase_papers_800=int(A[(A.ph_class == "Ag") & (Tv >= 800)].SID.nunique()),
           Ag_class_phases=A[A.ph_class == "Ag"].drop_duplicates(["SID", "ph"]).ph.value_counts().to_dict(),
           AgSb_codoped_papers=int(A[A.ex.map(lambda d: "Ag" in d and "Sb" in d)].SID.nunique()), AgSb_codoped_papers_800=int(A[A.ex.map(lambda d: "Ag" in d and "Sb" in d) & (Tv >= 800)].SID.nunique()),
           MnSb_papers=int(A[A.ex.map(lambda d: "Mn" in d and "Sb" in d)].SID.nunique()), MnSb_Sb_range=[float(min(2 * d["Sb"] for d in A.ex if "Mn" in d and "Sb" in d)), float(max(2 * d["Sb"] for d in A.ex if "Mn" in d and "Sb" in d))],
           MnSb_Mn_range=[float(min(2 * d["Mn"] for d in A.ex if "Mn" in d and "Sb" in d)), float(max(2 * d["Mn"] for d in A.ex if "Mn" in d and "Sb" in d))],
           MnBi_papers=int(A[A.ex.map(lambda d: "Mn" in d and "Bi" in d)].SID.nunique()), Mn_papers=int(A[A.ex.map(lambda d: "Mn" in d)].SID.nunique()), Sb_papers=int(A[A.ex.map(lambda d: "Sb" in d)].SID.nunique()),
           In_papers=int(A[A.ex.map(lambda d: "In" in d)].SID.nunique()), Bi_papers=int(A[A.ex.map(lambda d: "Bi" in d)].SID.nunique()), Cd_papers=int(A[A.ex.map(lambda d: "Cd" in d)].SID.nunique()),
           Mn_papers_800=int(A[A.ex.map(lambda d: "Mn" in d) & (Tv >= 800)].SID.nunique()), In_papers_800=int(A[A.ex.map(lambda d: "In" in d) & (Tv >= 800)].SID.nunique()))
json.dump(sup, open(O + "support_counts.json", "w"), indent=1); print(sup)
# ---------------- 6. pair interactions: pairs in >= 2 papers, smooth kernel model, measured same-paper interactions
PI = pd.read_csv("paper/results/v16/pair_interactions_x3.csv")
from sklearn.kernel_ridge import KernelRidge
hiT = (Tv >= 800) & ~rev & (A.ph_frac.values == 0); Eu = [e for e in ELS if e not in ("Sn", "Te")]
Xk = np.array([[2 * d.get(e, 0) for e in Eu] for d in A.ex])[hiT]; sc = np.maximum(Xk.max(0), 1e-3); Xk = np.c_[Xk / sc, (Tv[hiT] - 850) / 50]
kr = KernelRidge(alpha=0.3, kernel="rbf", gamma=2.0).fit(Xk, y[hiT])
def kz(d):
    v = np.array([[d.get(e, 0) for e in Eu]]) / sc; return kr.predict(np.c_[v, [[(873 - 850) / 50]]])[0]
kk = []
for r in PI.itertuples():
    a, b = r.pair.split("+"); i_ = kz({a: r.x_a, b: r.x_b}) - kz({a: r.x_a}) - kz({b: r.x_b}) + kz({}); kk.append(i_)
PI["interaction_kernel"] = kk
# measured: same paper reports pristine, A alone, B alone and A+B at the same T
meas = []
for T in [600, 800]:
    hh = A[(Tv == T) & ~rev & (A.ph_frac.values == 0)]
    for sid, g in hh.groupby("SID"):
        p0 = g[g.nd == 0]
        if len(p0) == 0: continue
        z0 = p0.ZT.median(); sets = g.ex.map(lambda d: tuple(sorted(d)))
        for pair in PI.pair:
            a, b = pair.split("+"); za = g[sets == (a,)].ZT; zb = g[sets == (b,)].ZT; zab = g[sets.map(lambda s: set(s) == {a, b})].ZT
            if len(za) and len(zb) and len(zab): meas.append(dict(T=T, SID=sid, pair=pair, interaction=zab.max() - za.max() - zb.max() + z0, n=len(zab)))
ME = pd.DataFrame(meas); PI.to_csv(O + "pair_interactions_checks.csv", index=False); ME.to_csv(O + "pair_interactions_measured.csv", index=False)
print(PI[["pair", "interaction", "q10", "q90", "papers_800", "interaction_kernel"]].round(3).to_string(index=False)); print(ME.round(3).to_string(index=False) if len(ME) else "no same-paper A, B, A+B sets")
