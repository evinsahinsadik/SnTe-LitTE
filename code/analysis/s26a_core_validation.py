"""Core 300-800 K: Table 2 over 20 fold assignments (random 5), strict element-grouped and composition-cluster splits,
nested CV for the hyperparameters, normalised errors and +-0.1 ZT shares, consistency of direct and derived ZT, laboratory offset."""
import json, os, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import r2_score
from sklearn.cluster import KMeans
from scipy.stats import spearmanr
from itertools import product
O = "paper/results/v18/"
R = "paper/results/families/SnTe800/"; d = pd.read_pickle(R + "feats.pkl"); fn = json.load(open(R + "feature_names.json"))
m51 = d.SID.astype(str) == "51254"; d.loc[m51, "frac_Ge"] += d.loc[m51, "frac_Gd"]; d.loc[m51, "frac_Gd"] = 0.0; d.loc[m51, "main_dop"] = d.loc[m51, "main_dop"].replace("Gd", "Ge")
t = pd.read_pickle("work/starry_tab.pkl")[["SID", "sample_id", "T", "S_uVK", "sigma_Scm", "kappa"]]
d = d.merge(t, on=["SID", "sample_id", "T"], how="left"); d["logsig"] = np.log10(d.sigma_Scm.where(d.sigma_Scm > 0))
d = d[d[["S_uVK", "logsig", "kappa", "ZT"]].notna().all(1)].reset_index(drop=True); print("core rows", len(d), "papers", d.SID.nunique())
EL = [c for c in fn["elem"]]; X = d[EL + ["T"]].values; Tv = d["T"].values; dop = d.n_extra.values > 0; TS = [300, 400, 500, 600, 700, 800]
TG = {"S": "S_uVK", "log sigma": "logsig", "kappa": "kappa", "ZT": "ZT"}
def mk(seed=0, n=400, depth=4, lr=0.04): return xgb.XGBRegressor(n_estimators=n, max_depth=depth, learning_rate=lr, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=seed)
def metrics(y, p, mask=None):
    m = dop if mask is None else mask; r2, rho, rm, mae, w01, nr = [], [], [], [], [], []
    for T in TS:
        mm = m & (Tv == T) & np.isfinite(p)
        if mm.sum() > 10:
            yy, pp = y[mm], p[mm]; r2.append(r2_score(yy, pp)); rho.append(spearmanr(yy, pp)[0]); e = pp - yy
            rm.append(np.sqrt(np.mean(e ** 2))); mae.append(np.mean(np.abs(e))); nr.append(np.sqrt(np.mean(e ** 2)) / yy.std()); w01.append(np.mean(np.abs(e) <= 0.1))
    ok = np.isfinite(p)
    return dict(R2=r2_score(y[ok], p[ok]), R2_perT=np.mean(r2), rho_perT=np.mean(rho), RMSE_perT=np.mean(rm), MAE_perT=np.mean(mae), NRMSE_perT=np.mean(nr), within01=np.mean(w01))
dop_sets = d.others.map(lambda o: set(o))
def folds(kind, rep):
    if kind == "random": g = np.random.default_rng(rep).permutation(len(d)) % 5; return [(g != k, g == k) for k in range(5)]
    if kind == "paper":
        u = np.array(sorted(d.SID.astype(str).unique())); mp = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5)); g = d.SID.astype(str).map(mp).values
        return [(g != k, g == k) for k in range(5)]
    if kind == "dopant (main)":
        u = np.array(sorted(d.main_dop.unique())); mp = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5)); g = d.main_dop.map(mp).values
        return [(g != k, g == k) for k in range(5)]
    if kind == "element (strict)":
        u = np.array(sorted({e for s in dop_sets for e in s})); mp = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5)); out = []
        for k in range(5):
            hit = dop_sets.map(lambda s: any(mp[e] == k for e in s)).values; out.append((~hit, hit))
        return out
    if kind == "composition cluster":
        V = d[[c for c in EL if c not in ("frac_Sn", "frac_Te")]].values; lab = KMeans(25, n_init=5, random_state=rep).fit_predict(V)
        g = np.random.default_rng(rep).permutation(25)[lab] % 5; return [(g != k, g == k) for k in range(5)]
def run(kind, reps):
    rows = []; keepP = None
    for rep in range(reps):
        F = folds(kind, rep); P = {}
        for name, col in TG.items():
            y = d[col].values; s_ = np.zeros(len(d)); c_ = np.zeros(len(d))
            for tr, te in F:
                if te.sum() == 0: continue
                s_[te] += mk(rep).fit(X[tr], y[tr]).predict(X[te]); c_[te] += 1
            p = np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan); P[name] = p
            rows.append(dict(split=kind, rep=rep, target=name, **metrics(y, p)))
        pz = (P["S"] * 1e-6) ** 2 * 10 ** P["log sigma"] * 100 * Tv / np.clip(P["kappa"], 0.2, None)
        rows.append(dict(split=kind, rep=rep, target="ZT from S, sigma, kappa", **metrics(d.ZT.values, pz)))
        ok = np.isfinite(P["ZT"]) & dop
        rows[-1]["direct_vs_derived_r"] = np.corrcoef(P["ZT"][ok], pz[ok])[0, 1]; rows[-1]["direct_vs_derived_MAD"] = np.median(np.abs(P["ZT"][ok] - pz[ok]))
        if kind == "paper":     # laboratory offset: mean residual of the other samples of the same paper at the same T
            df = pd.DataFrame(dict(sid=d.SID.values, T=Tv, y=d.ZT.values, p=P["ZT"], dop=dop)); df["r"] = df.y - df.p
            g = df.groupby(["sid", "T"]).r; cnt = g.transform("count"); sm = g.transform("sum"); df["off"] = np.where(cnt >= 2, (sm - df.r) / (cnt - 1).clip(lower=1), np.nan)
            sub = df.dop & df.off.notna(); r0, r1 = [], []
            for T in TS:
                s2 = df[sub & (df["T"] == T)]
                if len(s2) > 10: r0.append(r2_score(s2.y, s2.p)); r1.append(r2_score(s2.y, s2.p + s2.off))
            rows[-1 if False else -2].update(offset_sub=np.mean(r0), offset_corr=np.mean(r1))
        if rep == 0: keepP = P
        print(kind, rep, "ZT within-T %.3f" % [r for r in rows if r["target"] == "ZT"][-1]["R2_perT"], flush=True)
    return rows, keepP
ALL = []
for kind, reps in [("random", 5), ("paper", 20), ("dopant (main)", 20), ("element (strict)", 20), ("composition cluster", 10)]:
    rr, P = run(kind, reps); ALL += rr
    if kind == "paper": pd.DataFrame(dict(SID=d.SID, sample_id=d.sample_id, T=Tv, n_extra=d.n_extra, ZT=d.ZT, p_paper=P["ZT"])).to_csv(O + "parity_core_paper.csv", index=False)
    if kind == "random": pd.DataFrame(dict(SID=d.SID, sample_id=d.sample_id, T=Tv, n_extra=d.n_extra, ZT=d.ZT, p_random=P["ZT"])).to_csv(O + "parity_core_random.csv", index=False)
A = pd.DataFrame(ALL); A.to_csv(O + "table1_reps.csv", index=False)
M = A.groupby(["split", "target"], sort=False).agg(["mean", "std"]); M.columns = [f"{a}_{b}" for a, b in M.columns]; M = M.drop(columns=[c for c in M.columns if c.startswith("rep_")]); M.to_csv(O + "table1_mean_sd.csv")
pd.set_option("display.width", 250); print(M[["R2_mean", "R2_perT_mean", "R2_perT_std", "rho_perT_mean", "NRMSE_perT_mean", "within01_mean"]].round(3).to_string())
# ---------------- nested CV for the hyperparameters (ZT and S; outer paper-grouped 5-fold, inner paper-grouped 3-fold), 3 outer assignments
GRID = list(product([200, 400, 800], [3, 4, 6], [0.04, 0.08])); NR = []
for rep in range(3):
    F = folds("paper", 100 + rep)
    for name in ["ZT", "S"]:
        y = d[TG[name]].values; p_fix = np.zeros(len(d)); p_nest = np.zeros(len(d)); chosen = []
        for tr, te in F:
            sids = d.SID.astype(str).values[tr]; u = np.unique(sids); gi = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 3)); gin = np.array([gi[s_] for s_ in sids])
            Xi, yi, Ti, di = X[tr], y[tr], Tv[tr], dop[tr]; best, bp = -9, None
            for n, dep, lr in GRID:
                pi = np.zeros(len(yi))
                for k in range(3): pi[gin == k] = mk(rep, n, dep, lr).fit(Xi[gin != k], yi[gin != k]).predict(Xi[gin == k])
                sc = np.mean([r2_score(yi[di & (Ti == T)], pi[di & (Ti == T)]) for T in TS if (di & (Ti == T)).sum() > 10])
                if sc > best: best, bp = sc, (n, dep, lr)
            chosen.append(bp); p_nest[te] = mk(rep, *bp).fit(X[tr], y[tr]).predict(X[te]); p_fix[te] = mk(rep).fit(X[tr], y[tr]).predict(X[te])
        NR.append(dict(rep=rep, target=name, fixed=metrics(y, p_fix)["R2_perT"], nested=metrics(y, p_nest)["R2_perT"], fixed_rho=metrics(y, p_fix)["rho_perT"], nested_rho=metrics(y, p_nest)["rho_perT"], chosen=str(chosen)))
        print("nested", NR[-1], flush=True)
pd.DataFrame(NR).to_csv(O + "nested_cv.csv", index=False)
