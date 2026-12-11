"""M2. Full evaluation protocol for one family.
usage: python m2_evaluate.py FAMILY
Writes paper/results/families/<FAM>/{bench.csv, preds.pkl, loeo.csv, loeo_elements.pkl, conformal.csv, discovery.json}"""
import sys, json, warnings, numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold, ShuffleSplit, GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from scipy.stats import spearmanr, norm
import xgboost as xgb
warnings.filterwarnings("ignore")
fam = sys.argv[1]; R = f"paper/results/families/{fam}/"
sys.path.insert(0, "paper/code"); from m0_corrections import fix_gd
d = fix_gd(pd.read_pickle(R + "feats.pkl")); fn = json.load(open(R + "feature_names.json")); y = d.ZT.values           # Gd -> Ge in SID 51254
TS = [300, 400, 500, 600]; TD = 400 if fam == "Bi2Te3" else 600
cut = int(np.floor(np.quantile(d.year, 0.70)))  # temporal split: test = papers after the 70th percentile year
FS = {"element fractions": fn["elem"] + ["T"], "physical descriptors": fn["phys"] + ["T"],
      "physical + global prior": fn["phys"] + ["T", "prior_ZT"], "temperature only": ["T"], "global prior only": ["T", "prior_ZT"]}
MK = {"1-NN": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(1)),
      "Random forest": lambda: RandomForestRegressor(300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=0),
      "XGBoost": lambda: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                                          min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=0)}
def splits(name):
    X0 = np.zeros((len(d), 1))
    if name == "random": return list(KFold(5, shuffle=True, random_state=0).split(X0))
    if name == "paper": return list(GroupKFold(5).split(X0, y, d.SID))
    if name == "dopant": return list(GroupKFold(5).split(X0, y, d.main_dop))
    return [(np.where(d.year <= cut)[0], np.where(d.year > cut)[0])]
def perT(p, mask=None):
    doped = (d.n_extra.values > 0) if mask is None else mask
    r2, sp = [], []
    for T in TS:
        m = doped & (d["T"].values == T) & ~np.isnan(p)
        if m.sum() > 10 and np.std(p[m]) > 0: r2.append(r2_score(y[m], p[m])); sp.append(spearmanr(y[m], p[m])[0])
    return (np.mean(r2) if r2 else np.nan), (np.mean(sp) if sp else np.nan)

# ---------- 1) benchmark
rows, preds = [], {}
for sp in ["random", "paper", "temporal", "dopant"]:
    S = splits(sp)
    for fsn, cols in FS.items():
        X = d[cols].values
        for mn, mk in MK.items():
            if fsn in ("temperature only", "global prior only") and mn != "XGBoost": continue
            p = np.full(len(y), np.nan)
            for tr, te in S: p[te] = mk().fit(X[tr], y[tr]).predict(X[te])
            m = ~np.isnan(p); r2T, spT = perT(p)
            rows.append(dict(family=fam, split=sp, features=fsn, model=mn, n=int(m.sum()), R2=r2_score(y[m], p[m]),
                             MAE=mean_absolute_error(y[m], p[m]), R2_perT=r2T, Spearman_perT=spT))
            preds[(sp, fsn, mn)] = p
    print(sp, "done", flush=True)
pd.DataFrame(rows).to_csv(R + "bench.csv", index=False); pd.to_pickle(preds, R + "preds.pkl")

# ---------- 2) strict leave-one-element-out
has = lambda E: d.others.map(lambda o: E in o).values
elements = [E for E in sorted({e for o in d.others for e in o}) if has(E).sum() >= 8]
lrows, store = [], {}
for mn in ["XGBoost", "Random forest"]:
    for fsn in ["element fractions", "physical descriptors", "physical + global prior", "global prior only", "temperature only"]:
        if mn == "Random forest" and fsn in ("global prior only", "temperature only"): continue
        X = d[FS[fsn]].values; yt, pt, Tt, Et = [], [], [], []
        for E in elements:
            te = has(E); p = MK[mn]().fit(X[~te], y[~te]).predict(X[te])
            yt += list(y[te]); pt += list(p); Tt += list(d["T"].values[te]); Et += [E] * te.sum()
        yt, pt, Tt, Et = map(np.array, (yt, pt, Tt, Et))
        r2T = [r2_score(yt[Tt == T], pt[Tt == T]) for T in TS if (Tt == T).sum() > 10]
        spT = [spearmanr(yt[Tt == T], pt[Tt == T])[0] for T in TS if (Tt == T).sum() > 10]
        e = pd.DataFrame(dict(E=Et, y=yt, p=pt, T=Tt)).query("T == @TD").groupby("E").agg(ymax=("y", "max"), pmax=("p", "max"),
                ymean=("y", "mean"), pmean=("p", "mean"), n=("y", "size"))
        e = e[e.n >= 3]
        lrows.append(dict(family=fam, model=mn, features=fsn, n_elements=len(elements), n_pairs=len(yt), MAE=mean_absolute_error(yt, pt),
                          R2_all=r2_score(yt, pt), R2_perT=float(np.mean(r2T)), Spearman_perT=float(np.nanmean(spT)),
                          rho_mean=spearmanr(e.ymean, e.pmean)[0], rho_best=spearmanr(e.ymax, e.pmax)[0],
                          rho_n_ybest=spearmanr(e.n, e.ymax)[0], rho_n_ymean=spearmanr(e.n, e.ymean)[0], n_el_TD=len(e), TD=TD))
        store[(mn, fsn)] = e.reset_index()
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in lrows[-1].items()}, flush=True)
pd.DataFrame(lrows).to_csv(R + "loeo.csv", index=False); pd.to_pickle(store, R + "loeo_elements.pkl")

# ---------- 3) conformal
crow = []
P = MK["XGBoost"]
for fsn in ["element fractions", "physical + global prior"]:
    X = d[FS[fsn]].values
    for outer in ["random", "dopant"]:
        for tr, te in splits(outer):
            for calib in ["random", "dopant-grouped"]:
                a, b = (next(ShuffleSplit(1, test_size=0.25, random_state=1).split(tr)) if calib == "random" else
                        next(GroupShuffleSplit(1, test_size=0.25, random_state=1).split(tr, groups=d.main_dop.values[tr])))
                m = P().fit(X[tr[a]], y[tr[a]]); res = np.abs(y[tr[b]] - m.predict(X[tr[b]])); n = len(res)
                q = np.quantile(res, min(1, np.ceil((n + 1) * 0.9) / n))
                crow.append(dict(family=fam, features=fsn, outer=outer, calibration=calib,
                                 coverage=np.mean(np.abs(y[te] - m.predict(X[te])) <= q), width=2 * q, n=len(te)))
c = pd.DataFrame(crow)
c = c.groupby(["family", "features", "outer", "calibration"]).apply(
    lambda g: pd.Series({"coverage": np.average(g.coverage, weights=g.n), "width": np.average(g.width, weights=g.n)})).reset_index()
c.to_csv(R + "conformal.csv", index=False); print(c.round(3).to_string(), flush=True)

# ---------- 4) retrospective sequential design (single-dopant pool at TD)
q = d[(d["T"] == TD) & (d.n_extra == 1)].copy()
q["x"] = q.others.map(lambda o: round(list(o.values())[0] * 400) / 400)  # 0.25 at.% bins of atomic fraction
phys = [c_ for c_ in fn["phys"] if c_ != "n_dopants"]
agg = q.groupby(["main_dop", "x"]).agg(ZT=("ZT", "mean"), prior=("prior_ZT", "mean"),
                                       **{c_: (c_, "mean") for c_ in phys + fn["elem"]}).reset_index()
out = {"family": fam, "TD": TD, "N": int(len(agg)), "n_dopants": int(agg.main_dop.nunique())}
if len(agg) >= 40:
    def std(X): s_ = X.std(0); keep = s_ > 0; return StandardScaler().fit_transform(X[:, keep])
    FE = {"physical": std(agg[phys + ["prior"]].values), "element fractions": std(agg[fn["elem"]].values)}
    yp = agg.ZT.values; N = len(yp); k = max(1, int(round(0.05 * N))); top = set(np.argsort(-yp)[:k])
    out.update(top_k=k, threshold=float(np.sort(yp)[-k]))
    def run(strategy, Xp, seed, budget=30, batch=3, init=3):
        r = np.random.default_rng(seed); seen = list(r.choice(N, init, replace=False))
        while len(seen) < budget:
            rest = np.setdiff1d(np.arange(N), seen)
            if strategy == "random": pick = r.choice(rest, batch, replace=False)
            else:
                gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=np.ones(Xp.shape[1]) * 2, nu=2.5) + WhiteKernel(0.01),
                                              normalize_y=True, random_state=0).fit(Xp[seen], yp[seen])
                mu, sd = gp.predict(Xp[rest], return_std=True); sd = np.maximum(sd, 1e-9)
                if strategy == "UCB": sc = mu + sd
                else: best = yp[seen].max(); z = (mu - best) / sd; sc = (mu - best) * norm.cdf(z) + sd * norm.pdf(z)
                pick = rest[np.argsort(-sc)[:batch]]
            seen += list(pick)
        return next((i + 1 for i, j in enumerate(seen) if j in top), budget + 1)
    out["hits"] = {}
    for key, strat, feat in [("random", "random", "physical"), ("UCB (element fractions)", "UCB", "element fractions"),
                             ("EI (element fractions)", "EI", "element fractions"), ("UCB (physical)", "UCB", "physical")]:
        h = [run(strat, FE[feat], s_) for s_ in range(100)]; out["hits"][key] = h
        print(key, "median", np.median(h), "success", np.mean(np.array(h) <= 30), flush=True)
json.dump(out, open(R + "discovery.json", "w"))
print("ALL DONE", fam, flush=True)
