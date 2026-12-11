"""Specimen-grouped benchmark. Core data (300-800 K, all four properties), ZT model as in
Table 2; folds group all temperatures of one specimen (paper + sample), five random assignments of specimens to five folds.
Compared with record-level random splitting and paper grouping run here with the same five seeds."""
import json, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
src = open("paper/code/s24a_core.py").read(); src = src[:src.index("full = d[")]
src = src.replace('O = "paper/results/v16/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/tmp_s64/"; os.makedirs(O, exist_ok=True)')
ns = {}; exec(src, ns); d, X_COLS, mk, TS = ns["d"], ns["X_COLS"], ns["mk"], ns["TS"]
full = d[["S_uVK", "logsig", "kappa", "ZT"]].notna().all(1).values; d = d[full].reset_index(drop=True)
X = d[X_COLS].values; y = d.ZT.values; Tv = d["T"].values; dop = d.n_extra.values > 0
groups = {"record (random)": np.arange(len(d)), "specimen": (d.SID.astype(str) + "|" + d.sample_id.astype(str)).values, "paper": d.SID.astype(str).values}
def perT(p):
    r2, rho = [], []
    for T in TS:
        m = dop & (Tv == T)
        if m.sum() > 10: r2.append(r2_score(y[m], p[m])); rho.append(spearmanr(y[m], p[m])[0])
    return np.mean(r2), np.mean(rho)
out = []
for name, g in groups.items():
    U = np.unique(g)
    for rep in range(5):
        f = dict(zip(U, np.random.default_rng(rep).permutation(len(U)) % 5)); fold = np.array([f[v] for v in g]); p = np.zeros(len(d))
        for k in range(5): tr, te = fold != k, fold == k; p[te] = mk(rep).fit(X[tr], y[tr]).predict(X[te])
        r2, rho = perT(p); out.append(dict(split=name, rep=rep, R2_pooled=r2_score(y, p), R2_withinT=r2, rho_withinT=rho))
        print(name, rep, round(r2, 3), round(rho, 3), flush=True)
R = pd.DataFrame(out); S = R.groupby("split").agg(["mean", "std"]); print(S.round(3))
R.to_csv("paper/results/v42/specimen_grouped.csv", index=False)
json.dump({"records": int(len(d)), "specimens": int(len(np.unique(groups["specimen"]))), "papers": int(d.SID.nunique())}, open("paper/results/v42/specimen_grouped_meta.json", "w"))
