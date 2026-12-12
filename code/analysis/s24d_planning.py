"""Planning analyses with the extended model of the manuscript (X3 features, typical laboratory, no second phase unless stated):
ranking by number of dopant elements at 873 K, temperature curves, interval coverage, pair interactions."""
import numpy as np, pandas as pd, json
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers
src = open("paper/code/s24c_extended.py").read().split("# ------------------------------------------------------------------ 2. candidate search")[0]
exec(compile(src, "s24c_setup", "exec"))
M30 = boot(30, targets=("ZT", "S", "logsig", "kappa"), seed0=300)
CAL = json.load(open(O + "x3_calibration.json"))
def fx(comp, T, rev=0):
    d = fr(comp); return [d.get(e, 0) for e in ELS] + [T, rev, 0.0, 0, 0, 0, 0, 0]
def pred(F, t): return np.array([m_[t].predict(F) for m_ in M30])
# ---------------- 1. ranking by number of dopant elements (package candidate list: k=1 >=3 papers, k=2 >=2, k>=3 >=1; percentiles of reported ranges)
C = pd.read_pickle("paper/results/planning/candidates_873K.pkl")[["k", "set", "papers_set", "comp"]].copy()
F = np.array([fx(c, 873) for c in C.comp]); out = {}
for t in ["ZT", "S", "logsig", "kappa"]:
    P = pred(F, t); C[t] = P.mean(0); C[t + "_cal10"] = C[t] + CAL[t][0]; C[t + "_cal90"] = C[t] + CAL[t][1]
C.to_csv(O + "ndop_candidates_873K.csv", index=False)
best = C.loc[C.groupby("set").ZT.idxmax()].sort_values(["k", "ZT"], ascending=[True, False]); top = best.groupby("k").head(5)
top.to_csv(O + "ndop_top5.csv", index=False); print(top[["k", "comp", "papers_set", "ZT", "ZT_cal10", "ZT_cal90", "S", "kappa"]].round(3).to_string(index=False))
# ---------------- 2. temperature curves for the leader of each k
TT = [300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 873]; rows = []
for k, g in top.groupby("k"):
    comp = g.iloc[0].comp; F = np.array([fx(comp, T) for T in TT])
    P = {t: pred(F, t).mean(0) for t in ["ZT", "S", "logsig", "kappa"]}
    for i, T in enumerate(TT): rows.append(dict(k=k, comp=comp, T=T, ZT=P["ZT"][i], S=P["S"][i], sigma=10 ** P["logsig"][i], kappa=P["kappa"][i]))
TC = pd.DataFrame(rows); avg = TC.groupby(["k", "comp"]).apply(lambda g: np.trapezoid(g.ZT, g["T"]) / (g["T"].max() - g["T"].min())).rename("ZT_avg").reset_index()
TC.to_csv(O + "ndop_Tcurves.csv", index=False); avg.to_csv(O + "ndop_avgZT.csv", index=False); print(avg.round(3).to_string(index=False))
# ---------------- 3. coverage of raw bootstrap and residual-calibrated intervals (paper-grouped 5-fold, 10 bootstrap models per fold, 850-900 K doped)
mT = (Tv >= 850) & (A.nd.values > 0); gmap = dict(zip(pid, np.random.default_rng(0).permutation(len(pid)) % 5)); g = A.SID.map(gmap).values
COV = []
for t in ["ZT", "S", "logsig", "kappa"]:
    mean = np.full(len(A), np.nan); lo = np.full(len(A), np.nan); hi = np.full(len(A), np.nan)
    for k in range(5):
        te = g == k; trp = train_papers(pid, gmap, k); Pk = []
        for b in range(10):
            bs = np.random.default_rng(1000 + 10 * k + b).choice(trp, len(trp), replace=True); w = pd.Series(bs).value_counts()
            idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
            Pk.append(mk(b).fit(X3[idx], Y[t][idx], sample_weight=sw).predict(X3[te & mT]))
        Pk = np.array(Pk); sel = np.where(te & mT)[0]; mean[sel] = Pk.mean(0); lo[sel] = np.quantile(Pk, .1, 0); hi[sel] = np.quantile(Pk, .9, 0)
    y = Y[t]; s = np.where(mT)[0]; res = y - mean; raw = np.mean((y[s] >= lo[s]) & (y[s] <= hi[s])); inside = []
    for k in range(5):
        tr = s[g[s] != k]; te_ = s[g[s] == k]; q10, q90 = np.quantile(res[tr], [.1, .9]); inside += list((res[te_] >= q10) & (res[te_] <= q90))
    COV.append(dict(target=t, n=len(s), papers=A.SID.values[s].tolist(), raw_coverage=raw, calibrated_coverage=np.mean(inside), q10=np.quantile(res[s], .1), q90=np.quantile(res[s], .9)))
COV = pd.DataFrame(COV); COV["papers"] = COV.papers.map(lambda v: len(set(v))); COV.to_csv(O + "interval_coverage.csv", index=False); print(COV.round(3).to_string(index=False))
# ---------------- 4. pair interactions at 873 K: ZT(A+B) - ZT(A) - ZT(B) + ZT(0) per bootstrap model, at the median reported amounts
PI = pd.read_csv("paper/results/planning/pair_interactions.csv"); G2 = pd.read_csv("paper/results/planning/pdp2d_pairs_873K.csv"); out = []; grid = []
def comp_of(d):
    tot = sum(d.values()); return "".join([f"Sn{1 - tot:.6f}"] + [f"{e}{v:.6f}" for e, v in d.items() if v > 0] + ["Te"])
for r in PI.itertuples():
    a, b = r.pair.split("+"); cs = [comp_of({a: r.x_a, b: r.x_b}), comp_of({a: r.x_a}), comp_of({b: r.x_b}), "SnTe"]
    P = pred(np.array([fx(c, 873) for c in cs]), "ZT"); I_ = P[:, 0] - P[:, 1] - P[:, 2] + P[:, 3]
    nb = sum(1 for d in A[(A["T"] >= 800)].ex if a in d and b in d); npap = A[(A["T"] >= 800) & A.ex.map(lambda d: a in d and b in d).values].SID.nunique()
    out.append(dict(pair=r.pair, x_a=r.x_a, x_b=r.x_b, ZT_both=P[:, 0].mean(), ZT_a=P[:, 1].mean(), ZT_b=P[:, 2].mean(), ZT_0=P[:, 3].mean(), interaction=I_.mean(),
                    q10=np.quantile(I_, .1), q90=np.quantile(I_, .9), samples_800=nb, papers_800=npap))
    gg = G2[G2.pair == r.pair]; xa = np.sort(gg.xa.unique()); xb = np.sort(gg.xb.unique())
    Fg = np.array([fx(comp_of({a: u, b: v}), 873) for v in xb for u in xa]); Pg = pred(Fg, "ZT").mean(0)
    grid += [dict(pair=r.pair, xa=u, xb=v, ZT=z) for (v, u), z in zip([(v, u) for v in xb for u in xa], Pg)]
PO_ = pd.DataFrame(out); PO_.to_csv(O + "pair_interactions_x3.csv", index=False); pd.DataFrame(grid).to_csv(O + "pair_grid_x3.csv", index=False)
print(PO_.round(3).to_string(index=False))
