"""Does ranking by the physics route (predicted eta with B at its training mean, or predicted eta and B) order the samples of a
held-out paper better than the direct ZT model and the dopant-content rule? Same pairs as s59/s66, records with a valid B."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def folds_by")]
ns = {}; exec(compile(src.replace('O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/v21/"'), "s34", "exec"), ns); zt = ns["zt"]
sc = lambda d_, c: float(((d_[c] == d_.meas) + 0.5 * (d_[c] == 0)).mean())
out = {}
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, EL = ns["load"](fam); z = np.load(f"paper/results/v21/oof_{fam}.npz", allow_pickle=True)
    m = lambda k: np.mean([z[f"paper|{r}|{k}"] for r in range(20)], 0)
    S = dict(direct=m("ZT"), physics=np.mean([zt(z[f"paper|{r}|eta"], np.exp(z[f"paper|{r}|lB"])) for r in range(20)], 0),
             eta_only=np.mean([zt(z[f"paper|{r}|eta"], np.exp(z[f"paper|{r}|lB_bar"])) for r in range(20)], 0), rule=d.x_total.values)
    y = d.ZT.values; ok = (d.n_extra.values > 0) & z["okB"].astype(bool)
    rows = []
    for (sid, T), g in pd.DataFrame(dict(sid=d.SID.values, T=d["T"].values, i=np.arange(len(d))))[ok].groupby(["sid", "T"]):
        ix = g.i.values
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                i, j = ix[a], ix[b]
                if y[i] == y[j]: continue
                r = dict(sid=sid, meas=np.sign(y[i] - y[j])); r.update({k: np.sign(v[i] - v[j]) for k, v in S.items()}); rows.append(r)
    D = pd.DataFrame(rows); res = dict(pairs=len(D), papers=int(D.sid.nunique()), **{k: round(sc(D, k), 3) for k in S})
    rng = np.random.default_rng(2); Ss = D.sid.unique(); G = {s: D[D.sid == s] for s in Ss}; bt = {k: [] for k in ["direct", "physics", "eta_only"]}
    for _ in range(2000):
        dd = pd.concat([G[s] for s in rng.choice(Ss, len(Ss))]); r0 = sc(dd, "rule")
        for k in bt: bt[k].append(sc(dd, k) - r0)
    for k in bt: res[k + "_minus_rule_ci"] = [round(float(np.quantile(bt[k], q)), 3) for q in (.025, .975)]
    out[fam] = res; print(fam, json.dumps(res), flush=True)
json.dump(out, open("paper/results/v42/eta_rank_pairs.json", "w"), indent=1)
