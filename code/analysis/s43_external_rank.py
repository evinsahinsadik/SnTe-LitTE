"""Per-paper within-paper Spearman rho at 600 K for the 39 independent papers (core models applied unchanged, three seeds
averaged; as in s24a), for S, log sigma, kappa and ZT. Writes paper/results/v26/external_rank_per_paper.csv."""
import sys, os, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.stats import spearmanr
O = "paper/results/v26/"; os.makedirs(O, exist_ok=True)
mk = lambda seed=0: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=seed)
Oa = pd.read_pickle("work/extend/all_hosts.pkl"); Oa = Oa[Oa.host == "SnTe"].copy(); Oa["new"] = False
N = pd.read_pickle("work/extend/new_rows.pkl"); N = N[~N.anomalous].copy(); N["new"] = True
S = pd.concat([Oa.reset_index(drop=True), N[Oa.columns.tolist()].reset_index(drop=True)], ignore_index=True)
S.loc[S.SID.astype(str) == "51254", "formula"] = S.loc[S.SID.astype(str) == "51254", "formula"].str.replace("Gd", "Ge")
FR = {f: {str(k): v for k, v in Composition(f).fractional_composition.items()} for f in S.formula.unique()}
ELS = sorted({e for f in S.formula for e in FR[f]})
XS = np.c_[np.array([[FR[f].get(e, 0) for e in ELS] for f in S.formula]), S["T"].values]
S["doped"] = [len([k for k in FR[f] if k not in ("Sn", "Te")]) > 0 for f in S.formula]
full = S[["S", "logsig", "kappa", "ZT"]].notna().all(1).values
old = (~S.new.values) & (S.kind == "orig").values & full; new = S.new.values & full; Tv = S["T"].values
rows = []
for tg, c in {"S": "S", "log sigma": "logsig", "kappa": "kappa", "ZT": "ZT"}.items():
    y = S[c].values; p = np.full(len(S), np.nan); p[new] = np.mean([mk(s).fit(XS[old], y[old]).predict(XS[new]) for s in range(3)], 0)
    for sid, g in pd.DataFrame(dict(sid=S.SID.values, y=y, p=p))[new & S.doped.values & (Tv == 600)].groupby("sid"):
        if len(g) >= 3 and g.y.nunique() > 2: rows.append(dict(target=tg, SID=sid, n=len(g), rho=spearmanr(g.y, g.p)[0]))
R = pd.DataFrame(rows); R.to_csv(O + "external_rank_per_paper.csv", index=False)
print(R.groupby("target").rho.agg(["size", "median", lambda v: (v > 0).mean()]).round(3))
