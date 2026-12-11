"""Table 2 as mean (SD) over 5 repetitions of each split (corrected data), and the SnTe laboratory-variance rows of s18 with the Gd->Ge correction."""
import json, os, warnings, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
O = "paper/results/v16/"
def fix_gd(d):
    m = d.SID.astype(str) == "51254"
    if "frac_Gd" in d:
        d.loc[m, "frac_Ge"] += d.loc[m, "frac_Gd"]; d.loc[m, "frac_Gd"] = 0.0
    if "main_dop" in d: d.loc[m, "main_dop"] = d.loc[m, "main_dop"].replace("Gd", "Ge")
    return d
R = "paper/results/families/SnTe800/"; d = fix_gd(pd.read_pickle(R + "feats.pkl")); fn = json.load(open(R + "feature_names.json"))
t = pd.read_pickle("work/starry_tab.pkl")[["SID", "sample_id", "T", "S_uVK", "sigma_Scm", "kappa"]]
d = d.merge(t, on=["SID", "sample_id", "T"], how="left"); d["logsig"] = np.log10(d.sigma_Scm.where(d.sigma_Scm > 0))
TARGETS = {"S": "S_uVK", "log sigma": "logsig", "kappa": "kappa", "ZT": "ZT"}
X_COLS = fn["elem"] + ["T"]; TS = [300, 400, 500, 600, 700, 800]
mk = lambda seed=0: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=seed)
full = d[["S_uVK", "logsig", "kappa", "ZT"]].notna().all(1).values; idx = np.where(full)[0]; X = d[X_COLS].values
zt_from = lambda S, ls, k, T: (S * 1e-6) ** 2 * (10 ** ls * 100) * T / k
def folds(name, rep):
    sub = d.iloc[idx]
    if name == "random": return [(idx[a], idx[b]) for a, b in KFold(5, shuffle=True, random_state=rep).split(np.zeros((len(idx), 1)))]
    key = sub.SID if name == "paper" else sub.main_dop
    u = key.unique(); g = key.map(dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5))).values
    return [(idx[g != k], idx[g == k]) for k in range(5)]
def perT(y, p):
    r2, sp = [], []
    for T in TS:
        mm = (d.n_extra.values[idx] > 0) & (d["T"].values[idx] == T)
        if mm.sum() > 10: r2.append(r2_score(y[mm], p[mm])); sp.append(spearmanr(y[mm], p[mm])[0])
    return np.mean(r2), np.mean(sp)
def offset_r2(y, p):
    """within-T R2 among doped samples after adding the mean residual of the other samples of the same paper at the same T"""
    df = pd.DataFrame(dict(sid=d.SID.values[idx], T=d["T"].values[idx], dop=d.n_extra.values[idx] > 0, y=y, p=p)); df["r"] = df.y - df.p
    g = df.groupby(["sid", "T"]).r; cnt = g.transform("count"); sm = g.transform("sum")
    df["off"] = np.where(cnt >= 2, (sm - df.r) / (cnt - 1).clip(lower=1), np.nan); r0, r1 = [], []
    for T in TS:
        s = df[(df["T"] == T) & df.dop & df.off.notna()]
        if len(s) > 10: r0.append(r2_score(s.y, s.p)); r1.append(r2_score(s.y, s.p + s.off))
    return np.mean(r0), np.mean(r1)
rows = []; PAR = {}
for rep in range(5):
    for sp in ["random", "paper", "dopant"]:
        F = folds(sp, rep); P = {}
        for name, col in TARGETS.items():
            y = d[col].values; p = np.full(len(d), np.nan)
            for tr, te in F: p[te] = mk(rep).fit(X[tr], y[tr]).predict(X[te])
            P[name] = p; r2T, spT = perT(y[idx], p[idx])
            row = dict(rep=rep, split=sp, target=name, R2=r2_score(y[idx], p[idx]), R2_perT=r2T, Spearman_perT=spT)
            if name == "ZT" and sp == "paper": row["R2_perT_sub"], row["R2_perT_offset"] = offset_r2(y[idx], p[idx])
            rows.append(row)
        pz = zt_from(P["S"], P["log sigma"], np.clip(P["kappa"], 0.2, None), d["T"].values); r2T, spT = perT(d.ZT.values[idx], pz[idx])
        rows.append(dict(rep=rep, split=sp, target="ZT from S, sigma, kappa", R2=r2_score(d.ZT.values[idx], pz[idx]), R2_perT=r2T, Spearman_perT=spT))
        if rep == 0: PAR[sp] = P["ZT"][idx]
    print("rep", rep, "done", flush=True)
R1 = pd.DataFrame(rows); R1.to_csv(O + "table1_reps.csv", index=False)
M = R1.groupby(["split", "target"], sort=False).agg(["mean", "std"]); M.columns = [f"{a}_{b}" for a, b in M.columns]; M = M.drop(columns=["rep_mean", "rep_std"])
M.to_csv(O + "table1_mean_sd.csv"); pd.set_option("display.width", 250); print(M.round(3).to_string())
par = d.loc[idx, ["SID", "sample_id", "T", "n_extra", "ZT"]].copy(); par["p_random"] = PAR["random"]; par["p_paper"] = PAR["paper"]; par.to_csv(O + "parity_core.csv", index=False)
# ---------------- s18 for SnTe with the correction
src = open("paper/code/s18_lab_variance.py").read()
src = src.replace('for fam in ["SnTe", "PbTe", "GeTe", "Bi2Te3", "CoSb3"]:', 'for fam in ["SnTe"]:')
src = src.replace('d = pd.read_pickle(R + "feats.pkl");', 'd = fix_gd(pd.read_pickle(R + "feats.pkl"));')
src = src.replace('O = "paper/results/v10/"', 'O = "paper/results/v16/"')
exec(compile(src, "s18_snte", "exec"))
