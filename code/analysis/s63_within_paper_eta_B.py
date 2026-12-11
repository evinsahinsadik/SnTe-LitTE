"""Eta and log B transfer measured (a) as in the paper (within-temperature Spearman rho over all held-out doped
records at each temperature, i.e. pooled across papers) and (b) strictly within each held-out paper at fixed temperature;
paper- and laboratory-grouped OOF predictions (s34, averaged over 20 fold assignments); SnTe also at 300-600 K."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
out = {}
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    z = np.load(f"paper/results/v21/oof_{fam}.npz", allow_pickle=True)
    T, dop, okB, SID = z["T"], z["dop"].astype(bool), z["okB"].astype(bool), z["SID"]
    for Tmax in ([800, 600] if fam == "SnTe800" else [600]):
        for sn in ["paper", "laboratory"]:
            reps = sorted({int(k.split("|")[1]) for k in z.files if k.startswith(sn + "|")})
            r = {}
            for q, y in [("eta", z["eta"]), ("lB", z["logB"])]:
                P = np.mean([z[f"{sn}|{i}|{q}"] for i in reps], 0); m = dop & okB & (T <= Tmax) & np.isfinite(y)
                pooled = np.mean([spearmanr(y[m & (T == t)], P[m & (T == t)])[0] for t in np.unique(T[m]) if (m & (T == t)).sum() > 10])
                per = []
                for (s, t), g in pd.DataFrame(dict(s=SID[m], t=T[m], y=y[m], p=P[m])).groupby(["s", "t"]):
                    if len(g) >= 3 and g.y.nunique() > 2 and g.p.nunique() > 1: per.append(dict(s=s, rho=spearmanr(g.y, g.p)[0]))
                per = pd.DataFrame(per).groupby("s").rho.mean()
                rng = np.random.default_rng(3); bt = [np.mean(rng.choice(per.values, len(per))) for _ in range(2000)]
                r[q] = dict(pooled=float(pooled), within_mean=float(per.mean()), within_median=float(per.median()), within_lo=float(np.quantile(bt, .025)), within_hi=float(np.quantile(bt, .975)),
                            papers=int(len(per)), pos=float((per > 0).mean()))
            key = f"{fam.replace('800','')}|{sn}|<= {Tmax} K"; out[key] = r
            print(key, {q: {k: round(v, 2) if isinstance(v, float) else v for k, v in d.items()} for q, d in r.items()}, flush=True)
json.dump(out, open("paper/results/v42/eta_B_within_paper.json", "w"), indent=1)
