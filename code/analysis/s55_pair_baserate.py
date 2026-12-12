"""Base rate for the 96% same-paper sign agreement (s26c): rebuild the 342 doped-minus-pristine pairs
with the same folds/bootstraps (ZT only), then report how many measured differences are positive,
sign agreement for negative/small differences, and sign agreement for doped-vs-doped pairs.
Tie rule as in s57_rank_baseline.py: a pair with identical predictions counts as half correct
(24 of the 1,729 doped-vs-doped pairs; none of the 342 doped-minus-pristine pairs)."""
import json, itertools, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers, ghost_elements
from pymatgen.core import Composition
A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl").reset_index(drop=True)
FR = {}
def fr(f):
    if f not in FR: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
    return FR[f]
CL = ["Cu", "Ag", "M2+", "M3+", "other"]; ELS = sorted({e for f in A.comp for e in fr(f)} | ghost_elements(A)); Tv = A["T"].values; rev = (A.src == "review").values
XE = np.array([[fr(f).get(e, 0) for e in ELS] for f in A.comp]); PHF = np.c_[A.ph_frac.values, np.array([(A.ph_class == c).values for c in CL]).T.astype(float)]
X = np.c_[XE, Tv, rev, PHF]; y = A.ZT.values
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
ev = (A.nd.values > 0) & ~rev
pid = arch(A.SID.unique()); gmap = dict(zip(sorted(pid), np.random.default_rng(0).permutation(len(pid)) % 5)); g = A.SID.map(gmap).values
mT = (Tv >= 850) & ev; PP = {}
for k in range(5):
    te = g == k; trp = train_papers(pid, gmap, k); sel = np.where(te & (Tv >= 800))[0]; Pk = []
    for b in range(30):
        bs = np.random.default_rng(1000 + 30 * k + b).choice(trp, len(trp), replace=True); w = pd.Series(bs).value_counts()
        idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
        Pk.append(mk(b).fit(X[idx], y[idx], sample_weight=sw).predict(X[sel]))
    Pk = np.array(Pk)
    for j, i in enumerate(sel): PP[i] = Pk[:, j]
DIFF = []; DD = []
for sid in A.SID[mT].unique():
    for T in [800, 850, 900]:
        mp_ = np.where((A.SID.values == sid) & (Tv == T) & (A.nd.values == 0) & ~rev & (A.ph_frac.values == 0))[0]
        md_ = np.where((A.SID.values == sid) & (Tv == T) & (A.nd.values > 0) & ~rev)[0]
        md_ = [i for i in md_ if i in PP]
        for a, b in itertools.combinations(md_, 2):          # doped vs doped, same paper and T
            DD.append(dict(SID=sid, T=T, meas=y[a] - y[b], mean=(PP[a] - PP[b]).mean()))
        if len(mp_) == 0 or mp_[0] not in PP: continue
        pp = np.mean([PP[i] for i in mp_ if i in PP], 0); yp = y[mp_].mean()
        for i in md_:
            DIFF.append(dict(SID=sid, T=T, meas=y[i] - yp, mean=(PP[i] - pp).mean()))
DF = pd.DataFrame(DIFF); D2 = pd.DataFrame(DD); DF.to_csv("paper/results/v38/pairs_doped_pristine.csv", index=False); D2.to_csv("paper/results/v38/pairs_doped_doped.csv", index=False)
def ag(d):   # sign agreement; identical predictions (zero predicted difference) count as half correct, as in s57
    s = np.sign(d["mean"]); return float(((s == np.sign(d.meas)) + 0.5 * (s == 0)).mean())
out = dict(pairs=len(DF), papers=int(DF.SID.nunique()), sign_agree=ag(DF), meas_positive=float((DF.meas > 0).mean()),
           pred_positive=float((DF["mean"] > 0).mean()), n_meas_negative=int((DF.meas < 0).sum()),
           agree_meas_negative=ag(DF[DF.meas < 0]) if (DF.meas < 0).any() else None,
           agree_abs_meas_ge_0p3=ag(DF[DF.meas.abs() >= 0.3]), agree_abs_meas_lt_0p3=ag(DF[DF.meas.abs() < 0.3]),
           dd_pairs=len(D2), dd_papers=int(D2.SID.nunique()), dd_sign_agree=ag(D2),
           dd_sign_agree_abs_ge_0p1=ag(D2[D2.meas.abs() >= 0.1]), dd_n_abs_ge_0p1=int((D2.meas.abs() >= 0.1).sum()))
# paper-cluster bootstrap CI for the doped-vs-doped agreement
r = np.random.default_rng(1); S = D2.SID.unique(); bt = []
for _ in range(2000):
    s = r.choice(S, len(S)); bt.append(ag(pd.concat([D2[D2.SID == x] for x in s])))
out["dd_sign_agree_ci95"] = [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))]
json.dump(out, open("paper/results/v38/pair_sign_baserate.json", "w"), indent=1); print(json.dumps(out, indent=1))
