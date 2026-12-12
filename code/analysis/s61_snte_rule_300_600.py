"""SnTe core data restricted to 300-600 K and to 300-800 K: model against the dopant-content rule on pairs of doped samples (as in s60)
and per-paper Spearman rho with a Wilcoxon test (Table S28, SnTe rows); also the Holm-adjusted p values of Table S28 from the five-family
results of s59/s60. Writes paper/results/v41/snte_rule_by_T.json."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr, wilcoxon
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def folds_by")]
ns = {}; exec(compile(src.replace('O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/v21/"'), "s34", "exec"), ns)
res = {}
for fam, Tmax in [("SnTe800", 600), ("SnTe800", 800)]:
    d, EL = ns["load"](fam); z = np.load(f"paper/results/v21/oof_{fam}.npz", allow_pickle=True)
    P = np.mean([z[f"paper|{r}|ZT"] for r in range(20)], 0); y = d.ZT.values; Tv = d["T"].values; rule = d.x_total.values; dop = (d.n_extra.values > 0) & (Tv <= Tmax)
    rho, pairs = [], []
    for (sid, T), g in pd.DataFrame(dict(sid=d.SID.values, T=Tv, y=y, p=P, r=rule))[dop].groupby(["sid", "T"]):
        if len(g) >= 3 and g.y.nunique() > 2:
            rho.append(dict(sid=sid, model=spearmanr(g.y, g.p)[0], rule=spearmanr(g.y, g.r)[0] if g.r.nunique() > 1 else np.nan))
        v = g.values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                dy = v[i][2] - v[j][2]
                if dy != 0: pairs.append(dict(sid=sid, meas=np.sign(dy), model=np.sign(v[i][3] - v[j][3]), rule=np.sign(v[i][4] - v[j][4])))
    R = pd.DataFrame(rho).groupby("sid")[["model", "rule"]].mean().dropna(); Pp = pd.DataFrame(pairs)
    sc = lambda d_, c: float(((d_[c] == d_.meas) + 0.5 * (d_[c] == 0)).mean())
    rng = np.random.default_rng(1); S = Pp.sid.unique(); G = {s: Pp[Pp.sid == s] for s in S}; bt = []
    for _ in range(2000):
        dd = pd.concat([G[s] for s in rng.choice(S, len(S))]); bt.append(sc(dd, "model") - sc(dd, "rule"))
    print(fam, "T<=", Tmax, "pairs", len(Pp), "papers", Pp.sid.nunique(), "model", round(sc(Pp,"model"),3), "rule", round(sc(Pp,"rule"),3),
          "diff", round(sc(Pp,"model")-sc(Pp,"rule"),3), "CI", np.round(np.quantile(bt,[.025,.975]),3), "rho model/rule", round(R.model.median(),2), round(R.rule.median(),2), "wilcoxon p", round(wilcoxon(R.model,R.rule).pvalue,4), int((R.model>R.rule).sum()), int((R.rule>R.model).sum()))
    res[f"SnTe_{300}_{Tmax}K"] = dict(pairs=len(Pp), papers=int(Pp.sid.nunique()), model=sc(Pp, "model"), rule=sc(Pp, "rule"), diff=sc(Pp, "model") - sc(Pp, "rule"),
                                     ci95=[float(x) for x in np.quantile(bt, [.025, .975])], rho_model_median=float(R.model.median()), rho_rule_median=float(R.rule.median()),
                                     wilcoxon_p=float(wilcoxon(R.model, R.rule).pvalue), model_better=int((R.model > R.rule).sum()), rule_better=int((R.rule > R.model).sum()))
def holm(p):
    k = sorted(p, key=p.get); m = len(k); out, run = {}, 0.0
    for i, f in enumerate(k): run = max(run, min(1.0, (m - i) * p[f])); out[f] = run
    return out
FP = json.load(open("paper/results/v41/family_rule_pvals.json")); FW = json.load(open("paper/results/v41/family_rule_vs_model.json"))
res["holm_pairs_p_boot"] = holm({f: FP[f]["p_boot"] for f in FP}); res["holm_wilcoxon_p"] = holm({f: FW[f]["wilcoxon_p"] for f in FW})
json.dump(res, open("paper/results/v41/snte_rule_by_T.json", "w"), indent=1); print(json.dumps(res, indent=1))
