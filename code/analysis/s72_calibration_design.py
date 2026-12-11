"""Calibration of the paper-grouped direct ZT model with k = 2 or 3 samples of the new paper, chosen at random or by design (lowest,
middle and highest total dopant content), on the current core data (SnTe, 300-800 K; out-of-fold predictions of s34, 20 paper-grouped
fold assignments averaged). Papers with at least five samples; an additive offset per temperature from the calibration samples;
errors on the samples outside both calibration sets."""
import json, numpy as np, pandas as pd
from itertools import combinations
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def folds_by")]
ns = {}; exec(compile(src.replace('O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/v21/"'), "s34", "exec"), ns)
d, EL = ns["load"]("SnTe800"); z = np.load("paper/results/v21/oof_SnTe800.npz", allow_pickle=True)
P = {"ZT": np.mean([z[f"paper|{r}|ZT"] for r in range(20)], 0)}
d["key"] = d.SID.astype(str) + "|" + d.sample_id.astype(str); y = {"ZT": d.ZT.values}; Tv = d["T"].values
rng = np.random.default_rng(72); rows = []
for sid, g in d.groupby("SID"):
    samp = g.groupby("key").x_total.first().sort_values()
    if len(samp) < 5: continue
    keys = samp.index.values; n = len(keys); D = {2: [keys[0], keys[-1]], 3: [keys[0], keys[n // 2], keys[-1]]}
    gi = g.index.values; kk = d.key.values[gi]; T = Tv[gi]
    for c in ["ZT"]:
        yy = y[c][gi]; p = P[c][gi]
        def err(cal, excl):
            test = ~np.isin(kk, list(excl)); q = p.copy()
            for t in np.unique(T):
                m = T == t; mc = m & np.isin(kk, cal)
                if mc.sum(): q[m] = p[m] + (yy[mc] - p[mc]).mean()
            return np.abs(q[test] - yy[test]), test.sum()
        for k in [2, 3]:
            combs = list(combinations(keys, k)); combs = combs if len(combs) <= 40 else [tuple(rng.choice(keys, k, replace=False)) for _ in range(40)]
            for cb in combs:
                ex = set(cb) | set(D[k])
                e0, n0 = err([], ex); er, _ = err(list(cb), ex); ed, _ = err(D[k], ex)
                if n0: rows.append(dict(sid=sid, c=c, k=k, none=e0.mean(), rand=er.mean(), doe=ed.mean(), n=n0))
R = pd.DataFrame(rows).groupby(["sid", "c", "k"]).mean().reset_index()
out = {}
for k, g in R.groupby("k"):
    out[str(k)] = dict(papers=int(g.sid.nunique()), mean_rel_reduction_random=round(float((1 - g.rand / g.none).mean()), 3),
                       mean_rel_reduction_design=round(float((1 - g.doe / g.none).mean()), 3),
                       pooled_reduction_random=round(float(1 - g.rand.mean() / g.none.mean()), 3), pooled_reduction_design=round(float(1 - g.doe.mean() / g.none.mean()), 3))
R.to_csv("paper/results/v42/calibration_design.csv", index=False); json.dump(out, open("paper/results/v42/calibration_design.json", "w"), indent=1); print(json.dumps(out, indent=1))
