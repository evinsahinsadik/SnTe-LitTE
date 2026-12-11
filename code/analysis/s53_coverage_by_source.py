"""Coverage of the calibrated 80% ZT intervals at 850-900 K split by data source (Starrydata2 core vs the independent sources ESTM, teMatDb and the
digitized papers). Reproduces the ZT part of the coverage block of s26c (same folds, seeds and 30 bootstrap models per fold); the cross-fitted
calibrated coverage uses the 10th/90th residual percentiles of the other folds, as in s26c."""
import json, numpy as np, pandas as pd
src = open("paper/code/s26c_extended_validation.py").read()
setup = src.split("dsets = A.ex.map")[0]; ns = {}; exec(compile(setup, "s26c_setup", "exec"), ns)
A, X, Y, Tv, ev, rev, mk = ns["A"], ns["XV"]["extended (flag + phase)"], ns["Y"], ns["Tv"], ns["ev"], ns["rev"], ns["mk"]
pid = A.SID.unique(); g = A.SID.map(dict(zip(sorted(pid), np.random.default_rng(0).permutation(len(pid)) % 5))).values
mT = (Tv >= 850) & ev; mean = np.full(len(A), np.nan)
for k in range(5):
    te = g == k; trp = pd.unique(A.SID[~te]); sel = np.where(te & (Tv >= 800))[0]; Pk = []
    for b in range(30):
        bs = np.random.default_rng(1000 + 30 * k + b).choice(trp, len(trp), replace=True); w = pd.Series(bs).value_counts()
        idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
        Pk.append(mk(b).fit(X[idx], Y["ZT"][idx], sample_weight=sw).predict(X[sel]))
    mean[sel] = np.array(Pk).mean(0)
res = Y["ZT"] - mean; s = np.where(mT)[0]
print("check: n=%d, q10=%.3f, q90=%.3f (s26c: 273, -0.243, 0.262)" % (len(s), *np.quantile(res[s], [.1, .9])))
ins = np.zeros(len(A), bool); done = np.zeros(len(A), bool)
for k in range(5):
    tr = s[g[s] != k]; te_ = s[g[s] == k]; q10, q90 = np.quantile(res[tr], [.1, .9]); ins[te_] = (res[te_] >= q10) & (res[te_] <= q90); done[te_] = True
indep = A.src.isin(["ESTM", "teMatDb", "digitized"]).values
out = {}
for name, m in [("all", np.ones(len(A), bool)), ("Starrydata2", ~indep), ("independent sources", indep)]:
    mm = done & m; n = int(mm.sum()); c = float(ins[mm].mean()) if n else float("nan"); se = np.sqrt(c * (1 - c) / n) if n else float("nan")
    out[name] = dict(records=n, papers=int(A.SID[mm].nunique()), coverage=c, lo95=c - 1.96 * se, hi95=c + 1.96 * se)
    print(name, out[name])
json.dump(out, open("paper/results/v38/coverage_by_source.json", "w"), indent=1)
