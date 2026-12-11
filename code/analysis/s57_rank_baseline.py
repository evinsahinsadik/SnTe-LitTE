"""Within-paper ranking of the model vs a 'more dopant -> higher ZT' rule.
(a) 600 K, 39 independent papers, core models applied unchanged (three seeds), as in s43;
(b) 800-900 K doped-doped pairs of the paper-grouped extended models (pairs of s55)."""
import os, json, itertools, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.stats import spearmanr
O = "paper/results/v41/"; os.makedirs(O, exist_ok=True)
mk = lambda seed=0: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=seed)
Oa = pd.read_pickle("work/extend/all_hosts.pkl"); Oa = Oa[Oa.host == "SnTe"].copy(); Oa["new"] = False
N = pd.read_pickle("work/extend/new_rows.pkl"); N = N[~N.anomalous].copy(); N["new"] = True
S = pd.concat([Oa.reset_index(drop=True), N[Oa.columns.tolist()].reset_index(drop=True)], ignore_index=True)
S.loc[S.SID.astype(str) == "51254", "formula"] = S.loc[S.SID.astype(str) == "51254", "formula"].str.replace("Gd", "Ge")
FR = {f: {str(k): v for k, v in Composition(f).fractional_composition.items()} for f in S.formula.unique()}
ELS = sorted({e for f in S.formula for e in FR[f]})
XS = np.c_[np.array([[FR[f].get(e, 0) for e in ELS] for f in S.formula]), S["T"].values]
S["dop"] = [sum(v for k, v in FR[f].items() if k not in ("Sn", "Te")) for f in S.formula]
S["doped"] = S.dop > 0
full = S[["S", "logsig", "kappa", "ZT"]].notna().all(1).values
old = (~S.new.values) & (S.kind == "orig").values & full; new = S.new.values & full; Tv = S["T"].values
y = S.ZT.values; p = np.full(len(S), np.nan); p[new] = np.mean([mk(s).fit(XS[old], y[old]).predict(XS[new]) for s in range(3)], 0)
D = pd.DataFrame(dict(sid=S.SID.values, y=y, p=p, dop=S.dop.values))[new & S.doped.values & (Tv == 600)]
rows, skipped = [], []
for sid, g in D.groupby("sid"):
    if len(g) >= 3 and g.y.nunique() > 2:
        rb = spearmanr(g.y, g.dop)[0] if g.dop.nunique() > 1 else np.nan
        rows.append(dict(SID=sid, n=len(g), rho_model=spearmanr(g.y, g.p)[0], rho_rule=rb, n_dop_levels=g.dop.nunique()))
    else: skipped.append(dict(SID=sid, n=len(g), distinct_ZT=g.y.nunique()))
R = pd.DataFrame(rows); R.to_csv(O + "rank_600K_model_vs_rule.csv", index=False)
allnew = pd.unique(S.SID[new]); sk = [s for s in allnew if s not in set(R.SID)]
pos = lambda v: int((v > 0).sum())
out = {"600K": dict(papers=len(R), model_median=float(R.rho_model.median()), model_pos=pos(R.rho_model), model_zero=int((R.rho_model == 0).sum()), model_neg=int((R.rho_model < 0).sum()),
                    rule_median=float(R.rho_rule.median()), rule_pos=pos(R.rho_rule), rule_undefined=int(R.rho_rule.isna().sum()), rule_neg=int((R.rho_rule < 0).sum()),
                    model_better=int((R.rho_model > R.rho_rule).sum()), rule_better=int((R.rho_rule > R.rho_model).sum()), equal=int((R.rho_rule == R.rho_model).sum()),
                    excluded_papers=len(sk), excluded_detail=[dict(SID=str(s), doped_600K=int(((D.sid == s)).sum())) for s in sk])}
# (b) doped-doped pairs at 800-900 K (same construction as s55)
A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl").reset_index(drop=True)
Tv2 = A["T"].values; rev = (A.src == "review").values; y2 = A.ZT.values
F2 = {}
def fr(f):
    if f not in F2: F2[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
    return F2[f]
dop2 = np.array([sum(v for k, v in fr(f).items() if k not in ("Sn", "Te")) for f in A.comp])
ev = (A.nd.values > 0) & ~rev; mT = (Tv2 >= 850) & ev
pr = []
for sid in A.SID[mT].unique():
    for T in [800, 850, 900]:
        md_ = [i for i in np.where((A.SID.values == sid) & (Tv2 == T) & (A.nd.values > 0) & ~rev)[0] if Tv2[i] >= 800]
        for a, b in itertools.combinations(md_, 2): pr.append(dict(SID=sid, T=T, meas=y2[a] - y2[b], ddop=dop2[a] - dop2[b]))
P = pd.DataFrame(pr); M = pd.read_csv("paper/results/v38/pairs_doped_doped.csv"); assert len(P) == len(M) and np.allclose(P.meas, M.meas)
P["model"] = M["mean"].values; P = P[np.sign(P.meas) != 0]                       # pairs with a measured tie removed (none in these data): 1,729 pairs; the 24 with identical predictions count as half correct
def score(d, c):   # ties of the rule count as half
    s = np.sign(d[c]); return float(((s == np.sign(d.meas)) + 0.5 * (s == 0)).mean())
r = np.random.default_rng(1); Sids = P.SID.unique(); bt = []
for _ in range(2000):
    d = pd.concat([P[P.SID == x] for x in r.choice(Sids, len(Sids))]); bt.append(score(d, "model") - score(d, "ddop"))
out["pairs_800_900K"] = dict(pairs=len(P), papers=int(P.SID.nunique()), model=score(P, "model"), rule=score(P, "ddop"), rule_ties=int((np.sign(P.ddop) == 0).sum()),
    model_minus_rule_ci95=[float(np.quantile(bt, .025)), float(np.quantile(bt, .975))],
    model_ge01=score(P[P.meas.abs() >= .1], "model"), rule_ge01=score(P[P.meas.abs() >= .1], "ddop"),
    paper_weighted_model=float(P.groupby("SID").apply(lambda d: score(d, "model")).mean()), paper_weighted_rule=float(P.groupby("SID").apply(lambda d: score(d, "ddop")).mean()))
json.dump(out, open(O + "rank_baseline.json", "w"), indent=1); print(json.dumps(out, indent=1))
