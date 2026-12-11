"""SI Section S9: metrics of the relative-learning benchmark (s41) per model and dataset, and paper-level cluster-bootstrap
95% intervals for the difference of each model from the direct model M0 (1000 resamples of held-out papers, random fold assignment
per resample). Group = paper x temperature, doped records."""
import sys, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, "paper/code")
from s34_physics_general import load, withinT
O = "paper/results/v25/"
MODELS = {"M0_direct": "Direct (M0)", "REL_only": "Within-paper differences (REL)", "ABSREL_lam1": "Absolute + relative, $\\lambda = 1$", "ABSREL_lam4": "Absolute + relative, $\\lambda = 4$",
          "RANK_pairwise": "Pairwise ranking (RANK)", "MEGB_mixed_effects": "Mixed-effects boosting (MEGB)"}
def group_metrics(y, p, grp, sid, m, rep):
    rng = np.random.default_rng(1000 + rep); df = pd.DataFrame(dict(y=y, p=p, g=grp, s=sid))[m]; out = []
    for g, h in df.groupby("g"):
        if len(h) < 2: continue
        yy, pp = h.y.values, h.p.values; i, j = np.triu_indices(len(h), 1); dy = yy[i] - yy[j]; ok = dy != 0
        acc = np.mean(np.sign(pp[i] - pp[j])[ok] == np.sign(dy[ok])) if ok.any() else np.nan
        dev = np.mean(np.abs((pp - pp.mean()) - (yy - yy.mean())))
        c0 = rng.integers(len(h)); rest = np.arange(len(h)) != c0; k1 = np.mean(np.abs(pp[rest] + (yy[c0] - pp[c0]) - yy[rest]))
        rho = top = chance = np.nan
        if len(h) >= 3 and np.unique(yy).size > 1: rho = spearmanr(yy, pp)[0]; top = float(np.argmax(pp) == np.argmax(yy)); chance = 1 / len(h)
        out.append(dict(g=g, paper=h.s.iloc[0], acc=acc, dev=dev, k1=k1, rho=rho, top=top, chance=chance))
    return pd.DataFrame(out)
rows, brow = [], []
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, _ = load(fam); y = d.ZT.values; Tv = d["T"].values; dop = d.n_extra.values > 0; grp = (d.SID.astype(str) + "|" + d["T"].astype(str)).values; sid = d.SID.astype(str).values
    for sn in ["paper", "laboratory"]:
        files = sorted(glob.glob(O + f"pred_{fam}_{sn}_*.npz"))
        if not files: continue
        GM, PRD = {}, {}
        for f in files:
            rep = int(f.rsplit("_", 1)[1].split(".")[0]); Z = np.load(f)
            for k in MODELS:
                PRD[(k, rep)] = Z[k]; GM[(k, rep)] = group_metrics(y, Z[k], grp, sid, dop, rep)
        reps = sorted({r for _, r in GM}); TS = sorted(np.unique(Tv[dop]))
        for k, nm in MODELS.items():
            r2 = np.mean([withinT(y, PRD[(k, r)], Tv, dop, TS)[0] for r in reps]) if k != "RANK_pairwise" else np.nan
            g = pd.concat([GM[(k, r)] for r in reps])
            rows.append(dict(dataset=fam, scheme=sn, model=nm, reps=len(reps), R2=r2, pair_acc=g.acc.mean() * 1, rho_wp=g.rho.mean(), top1=g.top.mean(), chance_top1=g.chance.mean(),
                             k1_MAE=g.k1.mean() if k != "RANK_pairwise" else np.nan, groups=len(GM[(k, reps[0])])))
        # paper-level cluster bootstrap of differences from M0
        papers = np.unique(sid[dop]); rng = np.random.default_rng(25); B = 1000
        idx_paper = {p: np.where(dop & (sid == p))[0] for p in papers}
        for k, nm in MODELS.items():
            if k == "M0_direct": continue
            D = []
            for b in range(B):
                r = reps[int(rng.integers(len(reps)))]; pb = rng.choice(papers, len(papers), replace=True); cnt = pd.Series(pb).value_counts()
                g0 = GM[("M0_direct", r)].set_index("paper"); g1 = GM[(k, r)].set_index("paper")
                w0 = g0.index.map(cnt).fillna(0).values; w1 = g1.index.map(cnt).fillna(0).values
                def wm(g, w, c):
                    v = g[c].values; ok = np.isfinite(v) & (w > 0); return np.sum(v[ok] * w[ok]) / np.sum(w[ok]) if ok.any() else np.nan
                row = {c: wm(g1, w1, c) - wm(g0, w0, c) for c in ["acc", "rho", "top", "k1"]}
                if k != "RANK_pairwise":
                    ix = np.concatenate([idx_paper[p] for p in pb]); mm = np.ones(len(ix), bool)
                    row["R2"] = withinT(y[ix], PRD[(k, r)][ix], Tv[ix], mm, TS)[0] - withinT(y[ix], PRD[("M0_direct", r)][ix], Tv[ix], mm, TS)[0]
                D.append(row)
            D = pd.DataFrame(D)
            for c in D.columns:
                if k == "RANK_pairwise" and c == "k1": continue
                v = D[c].dropna(); better = (v < 0).mean() if c == "k1" else (v > 0).mean()
                brow.append(dict(dataset=fam, scheme=sn, model=nm, metric=c, lo=v.quantile(.025), hi=v.quantile(.975), P_better=better))
        print(fam, sn, "done", flush=True)
T = pd.DataFrame(rows); T.to_csv(O + "relative_table.csv", index=False); Bt = pd.DataFrame(brow); Bt.to_csv(O + "relative_boot.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string(index=False)); print(Bt.round(3).to_string(index=False))
