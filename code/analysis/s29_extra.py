"""Same-paper changes of kappa_e and kappa_L per element; transfer between telluride families; the 900 K candidate table with
30 bootstrap models, calibrated intervals and P(ZT > 2); design points of the Mn-Sb-AgSbTe2 response surface at 873 K (used by s35)."""
import json, os, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from itertools import product
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
O = "paper/results/v18/"
# ---------------- 1. kappa_e and kappa_L changes (single-band Lorenz number), same paper, single dopants
import sys; sys.path.insert(0, "paper/code"); from r0_common import spb
A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl"); A = A[A.src != "review"]
rows = []
for T in [600, 800]:
    h = A[(A["T"] == T)].copy(); eta, muw, kL, B, _ = spb(h.S.values, h.sigma.values, h.kappa.values, float(T)); h["kL"] = kL; h["ke"] = h.kappa - kL
    for sid, g in h.groupby("SID"):
        p = g[(g.nd == 0) & (g.ph_frac == 0)]
        if len(p) == 0: continue
        kl0, ke0 = p.kL.median(), p.ke.median()
        for _, r in g[(g.nd == 1) & (g.ph_frac == 0)].iterrows():
            if r.kL > 0.1 and kl0 > 0.1: rows.append(dict(T=T, el=list(r.ex)[0], SID=sid, kL_ratio=r.kL / kl0, ke_ratio=r.ke / ke0))
K = pd.DataFrame(rows); KK = K.groupby(["T", "el"]).agg(papers=("SID", "nunique"), samples=("kL_ratio", "size"), kL_ratio=("kL_ratio", "median"), ke_ratio=("ke_ratio", "median")).reset_index()
KK = KK[KK.papers >= 2]; KK.to_csv(O + "kappa_e_L.csv", index=False); print(KK.round(2).to_string(index=False))
# ---------------- 2. transfer between telluride families (300-600 K, element fractions + T)
from pymatgen.core import Composition
fam = {}
for f in ["SnTe", "GeTe", "PbTe"]:
    d = pd.read_pickle(f"paper/results/families/{f}/feats.pkl"); d["fam"] = f; fam[f] = d
allc = pd.concat(fam.values(), ignore_index=True); FR = {}
def fr(x):
    if x not in FR: FR[x] = {str(k): v for k, v in Composition(x).fractional_composition.items()}
    return FR[x]
ELS = sorted({e for x in allc.formula for e in fr(x)}); X = np.c_[np.array([[fr(x).get(e, 0) for e in ELS] for x in allc.formula]), allc["T"].values]; y = allc.ZT.values
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
TR = []
for test in ["SnTe", "GeTe", "PbTe"]:
    te = (allc.fam == test).values
    for train in [[f for f in ["SnTe", "GeTe", "PbTe"] if f != test], ["SnTe"] if test != "SnTe" else ["GeTe"]]:
        tr = allc.fam.isin(train).values; p = mk(0).fit(X[tr], y[tr]).predict(X[te]); Tv = allc["T"].values[te]; dop = (allc.n_extra.values[te] > 0)
        r2 = np.mean([r2_score(y[te][dop & (Tv == T)], p[dop & (Tv == T)]) for T in [300, 400, 500, 600] if (dop & (Tv == T)).sum() > 10])
        rho = np.mean([spearmanr(y[te][dop & (Tv == T)], p[dop & (Tv == T)])[0] for T in [300, 400, 500, 600] if (dop & (Tv == T)).sum() > 10])
        TR.append(dict(test=test, train="+".join(train), R2_perT=r2, rho_perT=rho, MAE=np.mean(np.abs(p - y[te])), pooled_R2=r2_score(y[te], p)))
TRd = pd.DataFrame(TR); TRd.to_csv(O + "family_transfer.csv", index=False); print(TRd.round(3).to_string(index=False))
# ---------------- 3. candidate table at 900 K with 30 bootstrap models, calibrated intervals and P(ZT > 2)
src = open("paper/code/s24c_extended.py").read().split("# ------------------------------------------------------------------ 2. candidate search")[0]
ns = {}; exec(compile(src, "s24c_setup", "exec"), ns)
M30 = ns["boot"](30, targets=("ZT", "S", "logsig", "kappa"), seed0=100); feat = ns["feat"]
rt = np.array(json.load(open(O + "typical_residuals.json"))["typical_residuals_850_900"]); rr = np.array(json.load(open(O + "review_residuals.json"))["review_residuals"])
q10, q90 = np.quantile(rt, [.1, .9]); print("typical residual q10/q90 %.3f %.3f (n=%d); review residuals median %.3f (n=%d)" % (q10, q90, len(rt), np.median(rr), len(rr)))
def P2(m, res): return float(np.mean(m + res > 2.0))
T3 = pd.read_csv("paper/results/v16/table3.csv"); PHN = {"Cu2Te": "Cu2Te", "AgSbTe2": "AgSbTe2", "AgBiTe2": "AgBiTe2"}
def parse(h):
    import re
    return {re.match(r"[A-Z][a-z]?", p).group(0): float(re.sub(r"^[A-Z][a-z]?", "", p)) for p in h.split("+")}
out = []
for r in T3.itertuples():
    cc = parse(r.host); Ft = [feat(cc, 900, 0)]; Fa = [feat(cc, 900, 1, ph, f) for ph in ["AgSbTe2", "AgBiTe2", "Cu2Te"] for f in [0.03, 0.05, 0.07, 0.10]]; Fm = [feat(cc, 900, 1, "MnTe", f) for f in [0.03, 0.05, 0.07, 0.10]]
    pt = np.array([m["ZT"].predict(np.array(Ft)) for m in M30]); pa = np.array([m["ZT"].predict(np.array(Fa)) for m in M30]); pm = np.array([m["ZT"].predict(np.array(Fm)) for m in M30])
    ka, km = pa.mean(0).argmax(), pm.mean(0).argmax(); pha = [("AgSbTe2", f) for f in [0.03, 0.05, 0.07, 0.10]] + [("AgBiTe2", f) for f in [0.03, 0.05, 0.07, 0.10]] + [("Cu2Te", f) for f in [0.03, 0.05, 0.07, 0.10]]
    out.append(dict(host=r.host, papers=r.papers, above_solubility=r.above_solubility, typical=pt.mean(), typ_cal10=pt.mean() + q10, typ_cal90=pt.mean() + q90, typ_P2=P2(pt.mean(), rt),
                    agcu_phase=pha[ka][0], agcu_frac=pha[ka][1], agcu=pa[:, ka].mean(), agcu_lo=np.quantile(pa[:, ka], .1), agcu_hi=np.quantile(pa[:, ka], .9), agcu_P2=P2(pa[:, ka].mean(), rr),
                    mnte_frac=[0.03, 0.05, 0.07, 0.10][km], mnte=pm[:, km].mean(), mnte_lo=np.quantile(pm[:, km], .1), mnte_hi=np.quantile(pm[:, km], .9), mnte_P2=P2(pm[:, km].mean(), rr)))
T3n = pd.DataFrame(out).sort_values("agcu", ascending=False); T3n.to_csv(O + "table3_30.csv", index=False); print(T3n.round(3).to_string(index=False))
pr = np.array([m["ZT"].predict(np.array([feat({}, 900, 0)])) for m in M30]).mean(); print("pristine 900 typical (30 models): %.3f" % pr)
# ---------------- 4. design points: 2^3 in duplicate + 4 centre points + pristine + 2 negative controls (873 K, typical laboratory)
LV = {"Mn": (0.09, 0.15), "Sb": (0.03, 0.09), "Ag": (0.0, 0.10)}
runs = []
for a, b, c in product([0, 1], repeat=3):
    for rep in range(2): runs.append(dict(block="factorial", Mn=LV["Mn"][a], Sb=LV["Sb"][b], AgSbTe2=LV["Ag"][c]))
runs += [dict(block="centre", Mn=0.12, Sb=0.06, AgSbTe2=0.05) for _ in range(4)] + [dict(block="pristine reference", Mn=0, Sb=0, AgSbTe2=0), dict(block="negative control", Mn=0.03, Sb=0, AgSbTe2=0), dict(block="negative control", Mn=0, Sb=0.03, AgSbTe2=0)]
order = np.random.default_rng(2030).permutation(len(runs)) + 1; mo = np.random.default_rng(2031).permutation(len(runs)) + 1; res = {t: json.load(open(O + "typical_residuals.json")) for t in ["ZT"]}
CAL = json.load(open("paper/results/v16/x3_calibration.json")); DV = []
for r, o, m_ in zip(runs, order, mo):
    cc = {k: v for k, v in [("Mn", r["Mn"]), ("Sb", r["Sb"])] if v > 0}; row = dict(prep_order=int(o), measurement_order=int(m_), **r)
    for T in (300, 873):
        F = np.array([feat(cc, T, 0, "AgSbTe2" if r["AgSbTe2"] > 0 else None, r["AgSbTe2"])])
        for t in ["ZT", "S", "logsig", "kappa"]:
            v = np.array([m[t].predict(F)[0] for m in M30]); row[f"{t}_{T}"] = v.mean(); row[f"{t}_{T}_boot10"] = np.quantile(v, .1); row[f"{t}_{T}_boot90"] = np.quantile(v, .9)
            if T == 873: row[f"{t}_{T}_cal10"] = v.mean() + CAL[t][0]; row[f"{t}_{T}_cal90"] = v.mean() + CAL[t][1]
    row["P_ZT_gt_2_873"] = P2(row["ZT_873"], rt); DV.append(row)
DV = pd.DataFrame(DV).sort_values("prep_order"); DV.to_csv(O + "design_points_873K.csv", index=False)
print(DV[["prep_order", "block", "Mn", "Sb", "AgSbTe2", "ZT_873", "ZT_873_cal10", "ZT_873_cal90", "S_873", "P_ZT_gt_2_873"]].round(3).to_string(index=False))
