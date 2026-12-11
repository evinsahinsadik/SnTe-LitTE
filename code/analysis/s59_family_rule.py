"""Does literature ML rank samples within a held-out paper better than a one-line rule
('more added elements -> higher ZT') in the five families? Uses the saved paper-grouped out-of-fold ZT predictions of s34
(20 fold assignments, averaged per record); rule = x_total (total fraction of non-host elements) of the same records."""
import json, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr, wilcoxon
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def folds_by")]
ns = {}; exec(compile(src.replace('O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/v21/"'), "s34", "exec"), ns)
O = "paper/results/v41/"; out = {}; rows_all = []
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, EL = ns["load"](fam); z = np.load(f"paper/results/v21/oof_{fam}.npz", allow_pickle=True)
    assert len(z["ZT"]) == len(d) and np.allclose(z["ZT"], d.ZT.values) and (z["SID"] == d.SID.values).all()
    P = np.mean([z[f"paper|{r}|ZT"] for r in range(20)], 0); y = d.ZT.values; Tv = d["T"].values; rule = d.x_total.values; dop = d.n_extra.values > 0
    rho, pairs = [], []
    for (sid, T), g in pd.DataFrame(dict(sid=d.SID.values, T=Tv, y=y, p=P, r=rule))[dop].groupby(["sid", "T"]):
        if len(g) >= 3 and g.y.nunique() > 2:
            rho.append(dict(sid=sid, T=T, model=spearmanr(g.y, g.p)[0], rule=spearmanr(g.y, g.r)[0] if g.r.nunique() > 1 else np.nan))
        v = g.values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                dy = v[i][2] - v[j][2]
                if dy != 0: pairs.append(dict(sid=sid, meas=np.sign(dy), model=np.sign(v[i][3] - v[j][3]), rule=np.sign(v[i][4] - v[j][4])))
    R = pd.DataFrame(rho).groupby("sid")[["model", "rule"]].mean(); Pp = pd.DataFrame(pairs)
    sc = lambda d_, c: float(((d_[c] == d_.meas) + 0.5 * (d_[c] == 0)).mean())
    rng = np.random.default_rng(1); S = Pp.sid.unique(); G = {s: Pp[Pp.sid == s] for s in S}; bt = []
    for _ in range(2000):
        dd = pd.concat([G[s] for s in rng.choice(S, len(S))]); bt.append(sc(dd, "model") - sc(dd, "rule"))
    RR = R.dropna()
    res = dict(papers_rank=len(R), model_median_rho=float(R.model.median()), rule_median_rho=float(R.rule.median()), model_pos=float((R.model > 0).mean()), rule_pos=float((R.rule > 0).mean()),
               model_better=int((RR.model > RR.rule).sum()), rule_better=int((RR.rule > RR.model).sum()), wilcoxon_p=float(wilcoxon(RR.model, RR.rule).pvalue) if len(RR) > 5 else None,
               pairs=len(Pp), pair_papers=int(Pp.sid.nunique()), pair_model=sc(Pp, "model"), pair_rule=sc(Pp, "rule"), pair_diff=float(np.mean(bt)) if False else sc(Pp, "model") - sc(Pp, "rule"),
               pair_diff_ci95=[float(np.quantile(bt, .025)), float(np.quantile(bt, .975))], rule_ties=float((Pp.rule == 0).mean()))
    out[fam] = res; print(fam, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
json.dump(out, open(O + "family_rule_vs_model.json", "w"), indent=1)
