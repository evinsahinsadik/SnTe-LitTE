"""(1) physics route on the 39 independent papers (models trained on the 90 core papers, applied unchanged, 3 seeds averaged),
with a paper-level bootstrap of physics - direct; (2) physics-route predictions for the design points of s29 at 873 K
(30 paper-bootstrap models on the extended data, same seeds as s29), compared with the direct model (SI Section S8).
Run from the workspace root (see RUN_ORDER.md)."""
import json, sys, os, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.stats import spearmanr
sys.path.insert(0, "paper/code"); import r0_common as rc
from s34_physics_general import zt, mk, withinT
O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)
# ============================================================ 1. 39 independent papers
Oa = pd.read_pickle("work/extend/all_hosts.pkl"); Oa = Oa[Oa.host == "SnTe"].copy(); Oa["new"] = False
N = pd.read_pickle("work/extend/new_rows.pkl"); N = N[~N.anomalous].copy(); N["new"] = True
S = pd.concat([Oa.reset_index(drop=True), N[Oa.columns.tolist()].reset_index(drop=True)], ignore_index=True)
S.loc[S.SID.astype(str) == "51254", "formula"] = S.loc[S.SID.astype(str) == "51254", "formula"].str.replace("Gd", "Ge")
FR = {f: {str(k): v for k, v in Composition(f).fractional_composition.items()} for f in S.formula.unique()}
ELS = sorted({e for f in S.formula for e in FR[f]})
XS = np.c_[np.array([[FR[f].get(e, 0) for e in ELS] for f in S.formula]), S["T"].values]
S["doped"] = [len([k for k in FR[f] if k not in ("Sn", "Te")]) > 0 for f in S.formula]
full = S[["S", "logsig", "kappa", "ZT"]].notna().all(1).values
old = (~S.new.values) & (S.kind == "orig").values & full; new = S.new.values & full; Tv = S["T"].values.astype(float)
eta, muw, kL, Bq, _ = rc.spb(S.S.values, 10 ** S.logsig.values, S.kappa.values, Tv); okB = np.isfinite(Bq); logB = np.log(np.where(okB, Bq, np.nan))
print("training papers", S[old].SID.nunique(), "rows", old.sum(), "| independent papers", S[new].SID.nunique(), "rows", new.sum(), "| valid B (indep.)", (okB & new).mean() / new.mean())
def fitpred(y, m): return np.mean([mk(s).fit(XS[m], y[m]).predict(XS[new]) for s in range(3)], 0)
pz = np.full(len(S), np.nan); pe = pz.copy(); pb = pz.copy(); bbar = pz.copy()
pz[new] = fitpred(S.ZT.values, old); pe[new] = fitpred(eta, old & okB); pb[new] = fitpred(logB, old & okB)
for T in np.unique(Tv[new]): bbar[new & (Tv == T)] = logB[old & okB & (Tv == T)].mean()
PRED = {"direct": pz, "physics": zt(pe, np.exp(pb)), "eta predicted, B at T-mean": zt(pe, np.exp(bbar)), "eta oracle, B predicted": zt(eta, np.exp(pb))}
y = S.ZT.values; ev = new & S.doped.values; TS = sorted(np.unique(Tv[ev])); evB = ev & okB
def wp_rank(p, T=600):
    r = []
    for sid, g in pd.DataFrame(dict(sid=S.SID.values, y=y, p=p))[ev & (Tv == T)].groupby("sid"):
        if len(g) >= 3 and g.y.nunique() > 2: r.append(spearmanr(g.y, g.p)[0])
    return np.nanmedian(r), np.mean(np.array(r) > 0), len(r)
rows = []
for k, p in PRED.items():
    r2, rho, mae = withinT(y, p, Tv, ev if k != "eta oracle, B predicted" else evB, TS); med, pos, n = wp_rank(p)
    rows.append(dict(quantity=k, R2_withinT=r2, rho_withinT=rho, MAE=mae, within_paper_rho_600_median=med, within_paper_rho_600_positive=pos, papers_ranked=n))
for k, yy, pp in [("eta", eta, pe), ("log B", logB, pb)]:
    r2, rho, mae = withinT(yy, pp, Tv, evB, TS); rows.append(dict(quantity=k, R2_withinT=r2, rho_withinT=rho, MAE=mae))
IND = pd.DataFrame(rows); IND.to_csv(O + "independent39.csv", index=False); print(IND.round(3).to_string(index=False))
rng = np.random.default_rng(11); U = np.unique(S.SID.values[ev]); IX = {u: np.where(ev & (S.SID.values == u))[0] for u in U}; bt = []
for b in range(2000):
    ix = np.concatenate([IX[u] for u in rng.choice(U, len(U), replace=True)]); m_ = np.ones(len(ix), bool)
    a = {k: withinT(y[ix], PRED[k][ix], Tv[ix], m_, TS) for k in ["direct", "physics", "eta predicted, B at T-mean"]}
    bt.append(dict(dR2_physics=a["physics"][0] - a["direct"][0], dR2_etaonly=a["eta predicted, B at T-mean"][0] - a["direct"][0], dMAE_physics=a["physics"][2] - a["direct"][2]))
bt = pd.DataFrame(bt); bt.to_csv(O + "independent39_boot.csv", index=False)
q = {c: [bt[c].quantile(.025), bt[c].quantile(.975), (bt[c] > 0).mean()] for c in bt}; print("bootstrap (2.5%, 97.5%, P>0):", {k: np.round(v, 3).tolist() for k, v in q.items()})
json.dump({k: [float(x) for x in v] for k, v in q.items()}, open(O + "independent39_boot_summary.json", "w"), indent=1)
# ============================================================ 2. physics-route predictions for the design points of s29 (873 K)
src = open("paper/code/s24c_extended.py").read().split("# ------------------------------------------------------------------ 2. candidate search")[0]
ns = {}; exec(compile(src, "s24c_setup", "exec"), ns); A = ns["A"]; X3 = ns["X3"]; feat = ns["feat"]; pid = ns["pid"]
ea, _, _, Ba, _ = rc.spb(A.S.values, A.sigma.values, A.kappa.values, A["T"].values.astype(float)); okA = np.isfinite(Ba) & (A.src != "review").values; lBa = np.log(np.where(okA, Ba, np.nan))
hiT = okA & (A["T"].values >= 850); lB873 = lBa[hiT].mean(); print("records with valid B at 850-900 K:", hiT.sum(), "mean log B %.3f" % lB873)
M = []
for b in range(30):
    bs = np.random.default_rng(100 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
    idx = np.where(A.SID.isin(w.index).values & okA)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
    M.append({t: mk(b).fit(X3[idx], v[idx], sample_weight=sw) for t, v in [("eta", ea), ("logB", lBa)]})
DV = pd.read_csv("paper/results/v18/design_points_873K.csv"); add = []
for _, r in DV.iterrows():
    cc = {k: v for k, v in [("Mn", r["Mn"]), ("Sb", r["Sb"])] if v > 0}; F = np.array([feat(cc, 873, 0, "AgSbTe2" if r["AgSbTe2"] > 0 else None, r["AgSbTe2"])])
    e_ = np.array([m["eta"].predict(F)[0] for m in M]); b_ = np.array([m["logB"].predict(F)[0] for m in M]); zp = zt(e_, np.exp(b_)); zo = zt(e_, np.exp(lB873))
    add.append(dict(eta_873=e_.mean(), logB_873=b_.mean(), ZT_873_physics=zp.mean(), ZT_873_physics_boot10=np.quantile(zp, .1), ZT_873_physics_boot90=np.quantile(zp, .9),
                    ZT_873_eta_only=zo.mean(), ZT_873_eta_only_boot10=np.quantile(zo, .1), ZT_873_eta_only_boot90=np.quantile(zo, .9)))
DV4 = pd.concat([DV, pd.DataFrame(add)], axis=1); DV4.to_csv(O + "design_points_873K_physics.csv", index=False)
cols = ["prep_order", "block", "Mn", "Sb", "AgSbTe2", "ZT_873", "ZT_873_physics", "ZT_873_eta_only", "eta_873", "logB_873"]; print(DV4[cols].round(3).to_string(index=False))
g = DV4[DV4.block.isin(["factorial", "centre"])]
cmp = dict(spearman_direct_vs_physics_23=float(spearmanr(DV4.ZT_873, DV4.ZT_873_physics)[0]), spearman_direct_vs_etaonly_23=float(spearmanr(DV4.ZT_873, DV4.ZT_873_eta_only)[0]),
           best_direct=DV4.loc[DV4.ZT_873.idxmax(), ["Mn", "Sb", "AgSbTe2"]].tolist(), best_physics=DV4.loc[DV4.ZT_873_physics.idxmax(), ["Mn", "Sb", "AgSbTe2"]].tolist(),
           best_etaonly=DV4.loc[DV4.ZT_873_eta_only.idxmax(), ["Mn", "Sb", "AgSbTe2"]].tolist())
for c in ["ZT_873", "ZT_873_physics", "ZT_873_eta_only"]:
    for fct in ["Mn", "Sb", "AgSbTe2"]:
        hi = g[g[fct] == g[fct].max()][c].mean(); lo = g[g[fct] == g[fct].min()][c].mean(); cmp[f"effect_{fct}_{c}"] = float(hi - lo)
print(json.dumps(cmp, indent=1)); json.dump(cmp, open(O + "design_routes_compare.json", "w"), indent=1)
