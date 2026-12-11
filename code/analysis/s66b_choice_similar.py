"""Where does literature ML add information beyond the dopant-content rule?
Within-paper pairs of doped samples (same paper and temperature, paper-grouped out-of-fold predictions of s34, 20 assignments
averaged) are split into 'amount' pairs (same set of added elements; the rule's domain) and 'choice' pairs (different added
elements). Model and rule sign agreement (ties of a ranking = half correct), with paper-bootstrap intervals of model - rule."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def folds_by")]
ns = {}; exec(compile(src.replace('O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)', 'O = "paper/results/v21/"'), "s34", "exec"), ns)
HOST = {"SnTe800": {"Sn", "Te"}, "GeTe": {"Ge", "Te"}, "PbTe": {"Pb", "Te"}, "Bi2Te3": {"Bi", "Sb", "Te", "Se"}, "CoSb3": {"Co", "Sb"}}
sc = lambda d_, c: float(((d_[c] == d_.meas) + 0.5 * (d_[c] == 0)).mean())
out = {}
for fam in HOST:
    d, EL = ns["load"](fam); z = np.load(f"paper/results/v21/oof_{fam}.npz", allow_pickle=True)
    assert len(z["ZT"]) == len(d) and (z["SID"] == d.SID.values).all()
    P = np.mean([z[f"paper|{r}|ZT"] for r in range(20)], 0); y = d.ZT.values; Tv = d["T"].values; rule = d.x_total.values; dop = d.n_extra.values > 0
    E = d[EL].values; names = [e.replace("frac_", "") for e in EL]
    eset = [frozenset(n for n, v in zip(names, row) if v > 1e-9 and n not in HOST[fam]) for row in E]
    rows = []
    for (sid, T), g in pd.DataFrame(dict(sid=d.SID.values, T=Tv, i=np.arange(len(d))))[dop].groupby(["sid", "T"]):
        ix = g.i.values
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                i, j = ix[a], ix[b]; dy = y[i] - y[j]
                if dy == 0: continue
                rows.append(dict(sid=sid, T=T, meas=np.sign(dy), model=np.sign(P[i] - P[j]), rule=np.sign(rule[i] - rule[j]),
                                 kind="amount" if eset[i] == eset[j] else ("choice_similar" if abs(rule[i]-rule[j]) <= 0.25*max(rule[i], rule[j]) else "choice_other"), big=abs(dy) > 0.1))
    D = pd.DataFrame(rows); res = {}
    for kind in ["choice_similar", "choice_other"]:
        Dk = D[D.kind == kind]
        if Dk.sid.nunique() < 3: continue
        rng = np.random.default_rng(1); S = Dk.sid.unique(); G = {s: Dk[Dk.sid == s] for s in S}; bt = []
        for _ in range(2000):
            dd = pd.concat([G[s] for s in rng.choice(S, len(S))]); bt.append(sc(dd, "model") - sc(dd, "rule"))
        res[kind] = dict(pairs=len(Dk), papers=int(Dk.sid.nunique()), model=round(sc(Dk, "model"), 3), rule=round(sc(Dk, "rule"), 3),
                         diff=round(sc(Dk, "model") - sc(Dk, "rule"), 3), ci95=[round(float(np.quantile(bt, .025)), 3), round(float(np.quantile(bt, .975)), 3)],
                         p_two=round(float(2 * min(np.mean(np.array(bt) <= 0), np.mean(np.array(bt) >= 0))), 4), rule_ties=round(float((Dk.rule == 0).mean()), 3),
                         model_big=round(sc(Dk[Dk.big], "model"), 3), rule_big=round(sc(Dk[Dk.big], "rule"), 3))
    out[fam] = res; print(fam, json.dumps(res), flush=True)
json.dump(out, open("paper/results/v42/choice_pairs_similar.json", "w"), indent=1)
