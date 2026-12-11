"""M4. Standard published pipeline: Magpie composition features (Ward et al. 2016) + temperature + gradient boosting,
trained on the family data (as in ESTM / many TE ML papers). Same splits and strict LOEO as M2.
usage: python m4_magpie.py FAMILY"""
import sys, json, warnings, numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
import xgboost as xgb
warnings.filterwarnings("ignore")
fam = sys.argv[1]; R = f"paper/results/families/{fam}/"
sys.path.insert(0, "paper/code"); from m0_corrections import fix_gd, magpie_rows
d = fix_gd(pd.read_pickle(R + "feats.pkl")); y = d.ZT.values; MAG = pd.read_pickle("work/magpie.pkl")   # Gd -> Ge in SID 51254
new = sorted(set(d.formula) - set(MAG.index)); MAG = pd.concat([MAG, magpie_rows(new)]) if new else MAG
X = np.hstack([MAG.loc[d.formula].values, d[["T"]].values])
TS = [300, 400, 500, 600]; TD = 400 if fam == "Bi2Te3" else 600; cut = int(np.floor(np.quantile(d.year, 0.70)))
mk = lambda: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                              min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=0)
def splits(name):
    X0 = np.zeros((len(d), 1))
    if name == "random": return list(KFold(5, shuffle=True, random_state=0).split(X0))
    if name == "paper": return list(GroupKFold(5).split(X0, y, d.SID))
    if name == "dopant": return list(GroupKFold(5).split(X0, y, d.main_dop))
    return [(np.where(d.year <= cut)[0], np.where(d.year > cut)[0])]
rows = []
for sp in ["random", "paper", "temporal", "dopant"]:
    p = np.full(len(y), np.nan)
    for tr, te in splits(sp): p[te] = mk().fit(X[tr], y[tr]).predict(X[te])
    m = ~np.isnan(p); r2T, spT = [], []
    for T in TS:
        mm = m & (d.n_extra.values > 0) & (d["T"].values == T)
        if mm.sum() > 10: r2T.append(r2_score(y[mm], p[mm])); spT.append(spearmanr(y[mm], p[mm])[0])
    rows.append(dict(family=fam, split=sp, features="Magpie + T", model="XGBoost (Magpie)", n=int(m.sum()), R2=r2_score(y[m], p[m]),
                     MAE=mean_absolute_error(y[m], p[m]), R2_perT=np.mean(r2T), Spearman_perT=np.mean(spT)))
has = lambda E: d.others.map(lambda o: E in o).values
elements = [E for E in sorted({e for o in d.others for e in o}) if has(E).sum() >= 8]
yt, pt, Tt, Et = [], [], [], []
for E in elements:
    te = has(E); p = mk().fit(X[~te], y[~te]).predict(X[te])
    yt += list(y[te]); pt += list(p); Tt += list(d["T"].values[te]); Et += [E] * te.sum()
yt, pt, Tt, Et = map(np.array, (yt, pt, Tt, Et))
e = pd.DataFrame(dict(E=Et, y=yt, p=pt, T=Tt)).query("T == @TD").groupby("E").agg(ymax=("y", "max"), pmax=("p", "max"),
        ymean=("y", "mean"), pmean=("p", "mean"), n=("y", "size")); e = e[e.n >= 3]
rows.append(dict(family=fam, split="LOEO", features="Magpie + T", model="XGBoost (Magpie)", n=len(yt), R2=r2_score(yt, pt), MAE=mean_absolute_error(yt, pt),
                 R2_perT=np.mean([r2_score(yt[Tt == T], pt[Tt == T]) for T in TS if (Tt == T).sum() > 10]),
                 Spearman_perT=np.mean([spearmanr(yt[Tt == T], pt[Tt == T])[0] for T in TS if (Tt == T).sum() > 10]),
                 rho_mean=spearmanr(e.ymean, e.pmean)[0], rho_best=spearmanr(e.ymax, e.pmax)[0]))
pd.DataFrame(rows).to_csv(R + "magpie.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
