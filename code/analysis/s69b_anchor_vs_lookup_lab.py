"""Laboratory-grouped variant of s69: the model predictions are laboratory-grouped out-of-fold (last author), the look-ups use only
the other laboratories, and the bootstrap resamples laboratories. Otherwise as s69:
Absolute prediction for a new laboratory, anchored on its own pristine sample: ML (out-of-fold ZT + offset from the
pristine residual of the same paper and temperature) against literature look-up baselines that need no ML:
  look-up (element): pristine ZT x median same-paper ratio of samples with the same main added element (other papers only),
  look-up (content): pristine ZT x median ratio of doped samples in the same dopant-content quintile (other papers),
  look-up (all): pristine ZT x median ratio of all doped samples (other papers). Doped records of papers with a pristine sample.
Also reports the MAE by temperature and the number of papers in which the anchored model is better than each look-up;
the SnTe record-level table is written to anchor_vs_lookup_SnTe.csv."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import r2_score
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def folds_by")]
ns = {}; exec(compile(src.replace('O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/v21/"'), "s34", "exec"), ns)
HOST = {"SnTe800": {"Sn", "Te"}, "GeTe": {"Ge", "Te"}, "PbTe": {"Pb", "Te"}, "Bi2Te3": {"Bi", "Sb", "Te", "Se"}, "CoSb3": {"Co", "Sb"}}
out = {}
for fam in HOST:
    d, EL = ns["load"](fam); z = np.load(f"paper/results/v21/oof_{fam}.npz", allow_pickle=True)
    P = np.mean([z[f"laboratory|{r}|ZT"] for r in range(20)], 0); y = d.ZT.values; Tv = d["T"].values; sid = d.SID.values
    lab = np.array([ns["AU"][s][-1] if ns["AU"].get(s) else s for s in sid])
    names = [e.replace("frac_", "") for e in EL]; E = d[EL].values
    main = np.array([max(((v, n) for n, v in zip(names, row) if n not in HOST[fam] and v > 1e-9), default=(0, ""))[1] for row in E])
    pr = d.n_extra.values == 0
    P0 = pd.DataFrame(dict(sid=sid[pr], T=Tv[pr], y=y[pr], p=P[pr])).groupby(["sid", "T"]).median()
    rows = []
    for i in np.where(~pr)[0]:
        k = (sid[i], Tv[i])
        if k in P0.index and P0.loc[k, "y"] > 0: rows.append(dict(i=i, sid=sid[i], lab=lab[i], T=Tv[i], el=main[i], x=d.x_total.values[i], y=y[i], y0=P0.loc[k, "y"], p0=P0.loc[k, "p"], p=P[i]))
    D = pd.DataFrame(rows); D["ratio"] = D.y / D.y0; D["xb"] = pd.qcut(D.x.rank(method="first"), 5, labels=False)
    D["ml_raw"] = D.p; D["ml_anchor"] = D.p + (D.y0 - D.p0)
    # leave-one-paper-out look-up tables
    le, la, lc = [], [], []
    for _, r in D.iterrows():
        o = D[(D.lab != r.lab) & (D["T"] == r["T"])]; oe = o[o.el == r.el]
        oc = o[o.xb == r.xb]; lc.append(r.y0 * (oc.ratio.median() if len(oc) >= 5 else o.ratio.median()))
        la.append(r.y0 * o.ratio.median()); le.append(r.y0 * (oe.ratio.median() if len(oe) >= 3 and oe.sid.nunique() >= 2 else o.ratio.median()))
    D["lookup_elem"] = le; D["lookup_all"] = la; D["lookup_content"] = lc; D["pristine"] = D.y0
    M = ["ml_raw", "ml_anchor", "lookup_elem", "lookup_content", "lookup_all", "pristine"]
    def stats(X):
        r = {}
        for m in M:
            r2 = [r2_score(g.y, g[m]) for _, g in X.groupby("T") if len(g) > 10]
            r[m] = dict(MAE=round(float((X[m] - X.y).abs().mean()), 4), withinT_R2=round(float(np.mean(r2)), 3))
        return r
    res = dict(records=len(D), papers=int(D.sid.nunique()), laboratories=int(D.lab.nunique()), **stats(D))
    rng = np.random.default_rng(5); S = D.lab.unique(); G = {s: D[D.lab == s] for s in S}; bt = []
    for _ in range(2000):
        X = pd.concat([G[s] for s in rng.choice(S, len(S))]); mm = (X.ml_anchor - X.y).abs().mean()
        bt.append([mm - min((X[b] - X.y).abs().mean() for b in ["lookup_elem", "lookup_content", "lookup_all"]), (mm / min((X[b] - X.y).abs().mean() for b in ["lookup_elem", "lookup_content", "lookup_all"])) - 1])
    bt = np.array(bt); res["MAE_ml_anchor_minus_best_lookup"] = [round(float(np.quantile(bt[:, 0], q)), 4) for q in (.5, .025, .975)]; res["rel_change_vs_best_lookup"] = [round(float(np.quantile(bt[:, 1], q)), 3) for q in (.5, .025, .975)]
    # by temperature, and number of papers in which the anchored model has the lower per-paper MAE than each look-up
    res["MAE_by_T"] = {int(T): {m: round(float((g[m] - g.y).abs().mean()), 4) for m in ["ml_anchor", "lookup_elem", "lookup_content", "lookup_all"]} for T, g in D.groupby("T")}
    pe = D.assign(**{m: (D[m] - D.y).abs() for m in M}).groupby("sid")[M].mean()
    res["papers_anchor_better"] = {b: int((pe.ml_anchor < pe[b]).sum()) for b in ["lookup_elem", "lookup_content", "lookup_all"]}
    pl = D.assign(**{m: (D[m] - D.y).abs() for m in M}).groupby("lab")[M].mean()
    res["labs_anchor_better"] = {b: int((pl.ml_anchor < pl[b]).sum()) for b in ["lookup_elem", "lookup_content", "lookup_all"]}
    out[fam] = res; print(fam, json.dumps(res), flush=True)
json.dump(out, open("paper/results/v42/anchor_vs_lookup_lab.json", "w"), indent=1)
