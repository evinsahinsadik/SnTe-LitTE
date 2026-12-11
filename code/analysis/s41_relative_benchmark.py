"""SI Section S9: does training on within-paper differences help? Models, all with element fractions + T and the
XGBoost settings of the paper: M0 direct ZT; REL within-paper-x-temperature pairwise squared loss only (offset-free, level restored per T);
ABSREL absolute + lambda * pairwise loss; RANK xgboost rank:pairwise within paper x T; MEGB mixed-effects gradient boosting (XGBoost with shrunken paper x T
random effects estimated by EM, in the spirit of MERF, Hajjem et al. 2014). Pairs are weighted so that every paper carries the same total weight. Held-out papers or laboratories
(last author), doped records evaluated: within-temperature R2, within-paper pair sign accuracy, Spearman, top-1 hit, error of
within-paper deviations, MAE after a one-sample offset. Usage: python paper/code/s41_relative_benchmark.py FAM NREP SCHEMES
(as run: SnTe800 10 paper,laboratory; GeTe, PbTe, Bi2Te3 and CoSb3 with 10 paper)"""
import sys, time, json, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
sys.path.insert(0, "paper/code")
from s34_physics_general import load, withinT, AU, mk
O = "paper/results/v25/"; import os; os.makedirs(O, exist_ok=True)
P = dict(max_depth=4, eta=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", nthread=2)
def gstats(g):
    u, inv, cnt = np.unique(g, return_inverse=True, return_counts=True); return u, inv, cnt
def rel_parts(y, g, papers):
    u, inv, cnt = gstats(g); n = cnt[inv].astype(float)
    tcount = pd.Series(papers).groupby(papers).transform(lambda s: 1).values  # placeholder, replaced below
    pt = pd.DataFrame(dict(p=papers, g=g)).drop_duplicates().groupby("p").g.size(); Tp = pd.Series(papers).map(pt).values.astype(float)
    w = np.where(n >= 2, 1.0 / np.maximum(n * (n - 1) / 2, 1) / Tp, 0.0)
    ybar = np.bincount(inv, y) / cnt; yd = y - ybar[inv]
    h = 2 * w * (n - 1); c = len(y) / h.sum()
    return inv, cnt, n, w, yd, c
def make_obj(y, g, papers, lam, absolute=True):
    inv, cnt, n, w, yd, c = rel_parts(y, g, papers)
    def obj(pred, dtrain):
        pbar = np.bincount(inv, pred) / cnt; gr = c * 2 * w * n * ((pred - pbar[inv]) - yd); hs = c * 2 * w * (n - 1)
        if absolute: return (pred - y) + lam * gr, 1.0 + lam * hs
        return gr, hs + 1e-3
    return obj
def fit_custom(X, y, g, papers, lam, absolute, seed):
    d = xgb.DMatrix(X, label=y); p = dict(P, seed=seed, base_score=float(np.mean(y)))
    return xgb.train(p, d, num_boost_round=400, obj=make_obj(y, g, papers, lam, absolute))
def evaluate(y, p, Tv, grp, m, rng):
    TS = sorted(np.unique(Tv[m])); r2 = withinT(y, p, Tv, m, TS)[0] if np.isfinite(p[m]).all() else np.nan
    acc, rho, top, dev, k1 = [], [], [], [], []
    df = pd.DataFrame(dict(y=y, p=p, g=grp))[m]
    for _, h in df.groupby("g"):
        if len(h) < 2: continue
        yy, pp = h.y.values, h.p.values; i, j = np.triu_indices(len(h), 1); dy = yy[i] - yy[j]; ok = dy != 0
        if ok.any(): acc.append(np.mean(np.sign(pp[i] - pp[j])[ok] == np.sign(dy[ok])))
        dev.append(np.mean(np.abs((pp - pp.mean()) - (yy - yy.mean()))))
        c0 = rng.integers(len(h)); rest = np.arange(len(h)) != c0; k1.append(np.mean(np.abs(pp[rest] + (yy[c0] - pp[c0]) - yy[rest])))
        if len(h) >= 3 and np.unique(yy).size > 1:
            rho.append(spearmanr(yy, pp)[0]); top.append(float(np.argmax(pp) == np.argmax(yy)))
    return dict(R2_withinT=r2, pair_acc=np.mean(acc), rho_wp=np.nanmean(rho), rho_pos=np.nanmean(np.array(rho) > 0), top1=np.mean(top),
                top1_chance=np.nan, dev_MAE=np.mean(dev), k1_MAE=np.mean(k1), groups=len(dev))
def run(fam, nrep, schemes):
    t0 = time.time(); d, EL = load(fam); X = d[EL + ["T"]].values; Tv = d["T"].values; y = d.ZT.values; dop = d.n_extra.values > 0
    grp = (d.SID.astype(str) + "|" + d["T"].astype(str)).values; sids = sorted(d.SID.unique())
    keys = {"paper": {s: s for s in sids}, "laboratory": {s: (AU[s][-1] if AU.get(s) else s) for s in sids}}
    rows = []
    for sn in schemes:
        km = keys[sn]
        for rep in range(nrep):
            u = np.array(sorted(set(km.values()))); mp = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5)); fold = d.SID.map(lambda s: mp[km[s]]).values
            PR = {k: np.full(len(d), np.nan) for k in ["M0 direct", "REL only", "ABSREL lam=1", "ABSREL lam=4", "RANK pairwise", "MEGB mixed effects"]}
            for k in range(5):
                tr, te = fold != k, fold == k; Xtr, ytr, gtr, ptr = X[tr], y[tr], grp[tr], d.SID.values[tr]
                PR["M0 direct"][te] = mk(rep).fit(Xtr, ytr).predict(X[te])
                b = fit_custom(Xtr, ytr, gtr, ptr, 1.0, False, rep); ptr_ = b.predict(xgb.DMatrix(Xtr)); pte = b.predict(xgb.DMatrix(X[te]))
                lev = pd.Series(ytr - ptr_).groupby(Tv[tr]).mean(); PR["REL only"][te] = pte + pd.Series(Tv[te]).map(lev).fillna(lev.mean()).values
                for lam in [1, 4]: PR[f"ABSREL lam={lam}"][te] = fit_custom(Xtr, ytr, gtr, ptr, float(lam), True, rep).predict(xgb.DMatrix(X[te]))
                o = np.argsort(gtr, kind="stable"); _, cnt = np.unique(gtr[o], return_counts=True)
                dr = xgb.DMatrix(Xtr[o], label=ytr[o]); dr.set_group(cnt)
                rk = xgb.train(dict(P, seed=rep, objective="rank:pairwise"), dr, num_boost_round=400); PR["RANK pairwise"][te] = rk.predict(xgb.DMatrix(X[te]))
                bvec = np.zeros(tr.sum()); _, ginv, gcnt = np.unique(gtr, return_inverse=True, return_counts=True)
                for it in range(5):
                    mdl = mk(rep).fit(Xtr, ytr - bvec); r = ytr - mdl.predict(Xtr); rbar = np.bincount(ginv, r) / gcnt
                    se2 = np.sum((r - rbar[ginv]) ** 2) / max(len(r) - len(gcnt), 1); sb2 = max(np.var(rbar) - np.mean(se2 / gcnt), 1e-6)
                    bvec = (gcnt * sb2 / (gcnt * sb2 + se2) * rbar)[ginv]
                PR["MEGB mixed effects"][te] = mdl.predict(X[te])
            np.savez_compressed(O + f"pred_{fam}_{sn}_{rep}.npz", **{k.replace(" ", "_").replace("=", ""): v for k, v in PR.items()})
            for name, p in PR.items():
                r = evaluate(y, p, Tv, grp, dop, np.random.default_rng(1000 + rep)); r.update(dataset=fam, scheme=sn, rep=rep, model=name)
                if name == "RANK pairwise": r["R2_withinT"] = np.nan; r["k1_MAE"] = np.nan; r["dev_MAE"] = np.nan
                rows.append(r)
            print(fam, sn, rep, "%.0f s" % (time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv(O + f"relative_{fam}.csv", index=False)
    R = pd.DataFrame(rows); S = R.groupby(["scheme", "model"])[["R2_withinT", "pair_acc", "rho_wp", "rho_pos", "top1", "dev_MAE", "k1_MAE"]].mean().round(3)
    print(S.to_string(), flush=True); S.to_csv(O + f"relative_summary_{fam}.csv")
if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","))
