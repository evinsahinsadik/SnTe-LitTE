"""Rule + model: within each held-out paper and temperature, rank-normalized dopant content plus w x rank-normalized model
prediction (direct ZT or physics route). w is chosen on the other papers (5-fold over papers, nested) -> honest estimate of whether
the model adds ordering information beyond the rule. Pairs as in s59 (ties = half)."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def folds_by")]
ns = {}; exec(compile(src.replace('O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/v21/"'), "s34", "exec"), ns); zt = ns["zt"]
W = [0, 0.1, 0.25, 0.5, 1, 2, 4, 1e6]
out = {}
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, EL = ns["load"](fam); z = np.load(f"paper/results/v21/oof_{fam}.npz", allow_pickle=True)
    direct = np.mean([z[f"paper|{r}|ZT"] for r in range(20)], 0)
    phys = np.mean([zt(z[f"paper|{r}|eta"], np.exp(z[f"paper|{r}|lB"])) for r in range(20)], 0)
    y = d.ZT.values; rule = d.x_total.values; ok = d.n_extra.values > 0
    G = []
    for (sid, T), g in pd.DataFrame(dict(sid=d.SID.values, T=d["T"].values, i=np.arange(len(d))))[ok].groupby(["sid", "T"]):
        ix = g.i.values
        if len(ix) < 2: continue
        rk = lambda v: (pd.Series(v).rank().values - 1) / max(len(v) - 1, 1)
        G.append((sid, y[ix], rk(rule[ix]), rk(direct[ix]), rk(np.nan_to_num(phys[ix], nan=np.nanmean(phys[ix]) if np.isfinite(phys[ix]).any() else 0))))
    sids = np.array(sorted(set(g[0] for g in G)))
    def acc(groups, w, which):
        c = n = 0.0
        for sid, yy, r, dm, ph in groups:
            s = r + w * (dm if which == "direct" else ph) if w < 1e5 else (dm if which == "direct" else ph)
            a, b = np.triu_indices(len(yy), 1); dy = np.sign(yy[a] - yy[b]); ds = np.sign(s[a] - s[b]); k = dy != 0
            c += ((ds[k] == dy[k]) + 0.5 * (ds[k] == 0)).sum(); n += k.sum()
        return c / n if n else np.nan
    res = {}
    for which in ["direct", "physics"]:
        rng = np.random.default_rng(3); fold = dict(zip(sids, rng.permutation(len(sids)) % 5)); chosen = []; per = {}
        for f in range(5):
            tr = [g for g in G if fold[g[0]] != f]; te = [g for g in G if fold[g[0]] == f]
            wb = max(W, key=lambda w: acc(tr, w, which)); chosen.append(wb)
            for g in te: per[g[0]] = per.get(g[0], []) + [(g, wb)]
        # paper-level pooled accuracy for rule alone and nested combination + bootstrap over papers
        def pooled(sel, use_w):
            c = n = 0.0
            for s in sel:
                for g, wb in per[s]:
                    sid, yy, r, dm, ph = g; w = wb if use_w else 0
                    sc_ = r + w * (dm if which == "direct" else ph) if w < 1e5 else (dm if which == "direct" else ph)
                    a, b = np.triu_indices(len(yy), 1); dy = np.sign(yy[a] - yy[b]); ds = np.sign(sc_[a] - sc_[b]); k = dy != 0
                    c += ((ds[k] == dy[k]) + 0.5 * (ds[k] == 0)).sum(); n += k.sum()
            return c / n
        base, comb = pooled(per.keys(), False), pooled(per.keys(), True)
        bt = []; keys = np.array(list(per.keys())); rr = np.random.default_rng(4)
        for _ in range(1000):
            s = rr.choice(keys, len(keys)); bt.append(pooled(s, True) - pooled(s, False))
        res[which] = dict(rule=round(base, 3), rule_plus_model=round(comb, 3), diff=round(comb - base, 3),
                          ci95=[round(float(np.quantile(bt, .025)), 3), round(float(np.quantile(bt, .975)), 3)], w_chosen=chosen)
    out[fam] = res; print(fam, json.dumps(res), flush=True)
json.dump(out, open("paper/results/v42/rule_plus_model.json", "w"), indent=1)
