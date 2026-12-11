"""Core data (300-800 K): validation table (Table 2) with the Gd->Ge correction, parity data, 39-paper external test, SHAP at 600 K (Fig. S3)."""
import json, os, warnings, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
from pymatgen.core import Composition
warnings.filterwarnings("ignore")
R = "paper/results/families/SnTe800/"; O = "paper/results/v16/"; os.makedirs(O, exist_ok=True)
d = pd.read_pickle(R + "feats.pkl"); fn = json.load(open(R + "feature_names.json"))
t = pd.read_pickle("work/starry_tab.pkl")[["SID", "sample_id", "T", "S_uVK", "sigma_Scm", "kappa"]]
d = d.merge(t, on=["SID", "sample_id", "T"], how="left"); d["logsig"] = np.log10(d.sigma_Scm.where(d.sigma_Scm > 0))
m = d.SID.astype(str) == "51254"; print("core rows with Gd:", int((d.frac_Gd > 0).sum()), "all in 51254:", bool((d.frac_Gd[~m] == 0).all()))
d.loc[m, "frac_Ge"] += d.loc[m, "frac_Gd"]; d.loc[m, "frac_Gd"] = 0.0
d.loc[m, "main_dop"] = d.loc[m, "main_dop"].replace("Gd", "Ge")
d.loc[m, "others"] = d.loc[m, "others"].map(lambda o: {("Ge" if k == "Gd" else k): v for k, v in o.items()})
TARGETS = {"S": "S_uVK", "log sigma": "logsig", "kappa": "kappa", "ZT": "ZT"}
X_COLS = fn["elem"] + ["T"]; TS = [300, 400, 500, 600, 700, 800]
mk = lambda seed=0: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=seed)
full = d[["S_uVK", "logsig", "kappa", "ZT"]].notna().all(1).values
print("rows with all four properties:", full.sum(), "papers:", d[full].SID.nunique())
zt_from = lambda S, ls, k, T: (S * 1e-6) ** 2 * (10 ** ls * 100) * T / k
def splits(name, idx):
    sub = d.iloc[idx]; X0 = np.zeros((len(idx), 1))
    if name == "random": S_ = KFold(5, shuffle=True, random_state=0).split(X0)
    elif name == "paper": S_ = GroupKFold(5).split(X0, groups=sub.SID)
    else: S_ = GroupKFold(5).split(X0, groups=sub.main_dop)
    return [(idx[a], idx[b]) for a, b in S_]
def perT(y, p, idx):
    r2, sp = [], []
    for T in TS:
        mm = (d.n_extra.values[idx] > 0) & (d["T"].values[idx] == T)
        if mm.sum() > 10: r2.append(r2_score(y[mm], p[mm])); sp.append(spearmanr(y[mm], p[mm])[0])
    return np.mean(r2), np.mean(sp)
idx = np.where(full)[0]; X = d[X_COLS].values; res = []; P = {}
for sp in ["random", "paper", "dopant"]:
    for name, col in TARGETS.items():
        y = d[col].values; p = np.full(len(d), np.nan)
        for tr, te in splits(sp, idx): p[te] = mk().fit(X[tr], y[tr]).predict(X[te])
        r2T, spT = perT(y[idx], p[idx], idx)
        res.append(dict(split=sp, target=name, R2=r2_score(y[idx], p[idx]), MAE=mean_absolute_error(y[idx], p[idx]), R2_perT=r2T, Spearman_perT=spT)); P[(sp, name)] = p
    pz = zt_from(P[(sp, "S")], P[(sp, "log sigma")], np.clip(P[(sp, "kappa")], 0.2, None), d["T"].values)
    r2T, spT = perT(d.ZT.values[idx], pz[idx], idx)
    res.append(dict(split=sp, target="ZT from S, sigma, kappa", R2=r2_score(d.ZT.values[idx], pz[idx]), MAE=mean_absolute_error(d.ZT.values[idx], pz[idx]), R2_perT=r2T, Spearman_perT=spT))
res = pd.DataFrame(res); res.to_csv(O + "table1_corrected.csv", index=False)
old = pd.read_csv("paper/results/snte800/property_models.csv")
cmp = res.merge(old, on=["split", "target"], suffixes=("", "_v15"))
for c in ["R2", "R2_perT", "Spearman_perT"]: cmp["d_" + c] = cmp[c] - cmp[c + "_v15"]
print(cmp[["split", "target", "R2", "R2_perT", "Spearman_perT", "d_R2", "d_R2_perT", "d_Spearman_perT"]].round(3).to_string(index=False))
par = d.loc[idx, ["SID", "sample_id", "T", "n_extra", "ZT"]].copy(); par["p_random"] = P[("random", "ZT")][idx]; par["p_paper"] = P[("paper", "ZT")][idx]
par.to_csv(O + "parity_core.csv", index=False)
# ---------------- 39 independent papers (models trained on the 90 core papers, applied unchanged)
Oa = pd.read_pickle("work/extend/all_hosts.pkl"); Oa = Oa[Oa.host == "SnTe"].copy(); Oa["new"] = False
N = pd.read_pickle("work/extend/new_rows.pkl"); N = N[~N.anomalous].copy(); N["new"] = True
S = pd.concat([Oa.reset_index(drop=True), N[Oa.columns.tolist()].reset_index(drop=True)], ignore_index=True)
S.loc[S.SID.astype(str) == "51254", "formula"] = S.loc[S.SID.astype(str) == "51254", "formula"].str.replace("Gd", "Ge")
FR = {f: {str(k): v for k, v in Composition(f).fractional_composition.items()} for f in S.formula.unique()}
ELS = sorted({e for f in S.formula for e in FR[f]})
XS = np.c_[np.array([[FR[f].get(e, 0) for e in ELS] for f in S.formula]), S["T"].values]
S["doped"] = [len([k for k in FR[f] if k not in ("Sn", "Te")]) > 0 for f in S.formula]
fullS = S[["S", "logsig", "kappa", "ZT"]].notna().all(1).values
old_pool = (~S.new.values) & (S.kind == "orig").values & fullS; new_pool = S.new.values & fullS
Tv = S["T"].values; print("independent papers:", S[new_pool].SID.nunique(), "rows:", new_pool.sum(), "| training papers:", S[old_pool].SID.nunique())
def withinT(y, p, t):
    r2 = []
    for T in np.unique(t):
        mm = t == T
        if mm.sum() >= 8: yy, pp = y[mm], p[mm]; r2.append(1 - ((yy - pp) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
    return np.mean(r2)
ext = []; PE = {}
for tg, c in {"S": "S", "log sigma": "logsig", "kappa": "kappa", "ZT": "ZT"}.items():
    y = S[c].values; p = np.full(len(S), np.nan)
    p[new_pool] = np.mean([mk(s).fit(XS[old_pool], y[old_pool]).predict(XS[new_pool]) for s in range(3)], 0); PE[tg] = p
    ev = new_pool & S.doped.values; rhos = []
    for sid, g in pd.DataFrame(dict(sid=S.SID.values, y=y, p=p))[new_pool & S.doped.values & (Tv == 600)].groupby("sid"):
        if len(g) >= 3 and g.y.nunique() > 2: rhos.append(spearmanr(g.y, g.p)[0])
    ext.append(dict(target=tg, R2_withinT=withinT(y[ev], p[ev], Tv[ev]), R2_pooled=r2_score(y[new_pool], p[new_pool]), wp_rho_median=np.nanmedian(rhos), wp_rho_positive=np.mean(np.array(rhos) > 0), n_papers_rank=len(rhos)))
ext = pd.DataFrame(ext); ext.to_csv(O + "external39.csv", index=False); print(ext.round(3).to_string(index=False))
pe = S.loc[new_pool, ["SID", "sample_id", "T", "ZT"]].copy(); pe["p"] = PE["ZT"][new_pool]; pe.to_csv(O + "parity_external.csv", index=False)
# ---------------- SHAP at 600 K: core models trained on all core rows; mean contribution when the element is present
same = pd.read_csv("paper/results/snte800/same_paper_summary_600.csv").set_index("el")
els = same[same.samples >= 6].index.tolist(); print("elements with >= 6 same-paper samples:", els)
sh = []
for name, col in TARGETS.items():
    y = d[col].values; mdl = mk().fit(X[idx], y[idx])
    sel = idx[(d["T"].values[idx] == 600) & (d.n_extra.values[idx] > 0)]
    C = mdl.get_booster().predict(xgb.DMatrix(X[sel]), pred_contribs=True)
    for e in els:
        j = X_COLS.index("frac_" + e); pres = X[sel, j] > 0
        if pres.sum() == 0: continue
        sh.append(dict(target=name, el=e, shap_mean=C[pres, j].mean(), n=int(pres.sum()), papers=d.SID.values[sel][pres].tolist()))
sh = pd.DataFrame(sh); sh["papers"] = sh.papers.map(lambda v: len(set(v)))
ref = {"S": "dS", "log sigma": "dsig", "kappa": "dk", "ZT": "dZT"}
sh["same_paper_median"] = [same.loc[r.el, ref[r.target]] for r in sh.itertuples()]
sh["agree"] = np.sign(sh.shap_mean) == np.sign(sh.same_paper_median)
sh.to_csv(O + "shap_600K_vs_samepaper.csv", index=False)
print(sh.pivot(index="el", columns="target", values="shap_mean").round(3)); print(sh.pivot(index="el", columns="target", values="agree"))
print("sign agreement:", int(sh.agree.sum()), "of", len(sh), "| by target:", sh.groupby("target").agree.mean().round(2).to_dict())
