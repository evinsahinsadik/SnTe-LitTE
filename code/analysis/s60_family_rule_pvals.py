"""Model against the dopant-content rule in five families (Table S28): share of correctly signed ZT differences over all pairs of
doped samples of a held-out paper (ties counted as half), with a paper-cluster bootstrap interval and p value of the difference.
Uses the paper-grouped out-of-fold predictions of s34 (20 fold assignments averaged)."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def folds_by")]
ns = {}; exec(compile(src.replace('O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/v21/"'), "s34", "exec"), ns)
out = {}
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, EL = ns["load"](fam); z = np.load(f"paper/results/v21/oof_{fam}.npz", allow_pickle=True)
    P = np.mean([z[f"paper|{r}|ZT"] for r in range(20)], 0); y = d.ZT.values; Tv = d["T"].values; rule = d.x_total.values; dop = d.n_extra.values > 0
    rows = []
    for (sid, T), g in pd.DataFrame(dict(sid=d.SID.values, T=Tv, y=y, p=P, r=rule))[dop].groupby(["sid", "T"]):
        v = g[["y", "p", "r"]].values
        i, j = np.triu_indices(len(v), 1); dy = v[i, 0] - v[j, 0]; k = dy != 0
        m = np.sign(v[i, 1] - v[j, 1])[k]; r = np.sign(v[i, 2] - v[j, 2])[k]; s = np.sign(dy[k])
        sm = (m == s) + 0.5 * (m == 0); sr = (r == s) + 0.5 * (r == 0)
        if k.sum(): rows.append((sid, sm.sum(), sr.sum(), k.sum(), (r == 0).sum(), sm[r == 0].sum()))
    R = pd.DataFrame(rows, columns=["sid", "m", "r", "n", "rt", "m_at_rt"]).groupby("sid").sum()
    rng = np.random.default_rng(1); A = R.values; bt = []
    for _ in range(4000):
        s = A[rng.integers(0, len(A), len(A))]; bt.append(s[:, 0].sum() / s[:, 2].sum() - s[:, 1].sum() / s[:, 2].sum())
    bt = np.array(bt); diff = A[:, 0].sum() / A[:, 2].sum() - A[:, 1].sum() / A[:, 2].sum()
    p = 2 * min((bt <= 0).mean(), (bt >= 0).mean())
    out[fam] = dict(model=A[:, 0].sum() / A[:, 2].sum(), rule=A[:, 1].sum() / A[:, 2].sum(), diff=diff, ci=list(np.quantile(bt, [.025, .975])), p_boot=p,
                    model_at_rule_ties=A[:, 4].sum() / max(A[:, 3].sum(), 1), rule_tie_share=A[:, 3].sum() / A[:, 2].sum())
    print(fam, {k: (np.round(v, 4).tolist() if not isinstance(v, float) else round(v, 4)) for k, v in out[fam].items()}, flush=True)
json.dump(out, open("paper/results/v41/family_rule_pvals.json", "w"), indent=1)
