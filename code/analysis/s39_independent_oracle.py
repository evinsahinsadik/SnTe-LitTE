"""39 independent SnTe papers - oracle difference R2(eta from measurements, B predicted) - R2(eta predicted, B from measurements)
and rho_eta - rho_B, with a bootstrap over papers; models as in s35 (core papers, three seeds averaged). Run from the workspace root (see RUN_ORDER.md)."""
import json, sys, os, hashlib, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.stats import spearmanr
sys.path.insert(0, "paper/code"); import r0_common as rc
from s34_physics_general import zt, mk, withinT
O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)
# ---- 39 independent papers (as in s35)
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

mB = evB; Zb = zt(pe, Bq); Ze = PRED["eta oracle, B predicted"]
pt = dict(R2_eta_known=withinT(y, Ze, Tv, mB, TS)[0], R2_B_known=withinT(y, Zb, Tv, mB, TS)[0], rho_eta=withinT(eta, pe, Tv, mB, TS)[1], rho_B=withinT(logB, pb, Tv, mB, TS)[1])
U = np.unique(S.SID.values[mB]); IX = {u: np.where(mB & (S.SID.values == u))[0] for u in U}; rng = np.random.default_rng(23); bt = []
for b in range(2000):
    ix = np.concatenate([IX[u] for u in rng.choice(U, len(U), replace=True)]); mm = np.ones(len(ix), bool); t = Tv[ix]
    a = withinT(y[ix], Ze[ix], t, mm, TS)[0]; c = withinT(y[ix], Zb[ix], t, mm, TS)[0]; re_ = withinT(eta[ix], pe[ix], t, mm, TS)[1]; rb = withinT(logB[ix], pb[ix], t, mm, TS)[1]
    bt.append((a - c, re_, rb, re_ - rb))
bt = np.array(bt)
for j, k in enumerate(["dR2_oracle", "rho_eta_b", "rho_B_b", "drho"]):
    pt[k + "_lo"], pt[k + "_hi"] = np.nanquantile(bt[:, j], [.025, .975]); pt[k + "_Ppos"] = np.nanmean(bt[:, j] > 0)
pt["dR2_oracle"] = pt["R2_eta_known"] - pt["R2_B_known"]; pt["drho"] = pt["rho_eta"] - pt["rho_B"]
pd.DataFrame([dict(dataset="SnTe independent", scheme="paper", groups=len(U), **pt)]).to_csv(O + "oracle_boot_independent.csv", index=False)
pd.DataFrame([dict(dataset="SnTe independent", rho_eta=x[1], rho_B=x[2]) for x in bt[:400]]).to_csv(O + "map_draws_independent.csv", index=False)
print({k: round(float(v), 3) for k, v in pt.items()})
