"""Five-family benchmark tables (300-600 K), paper-level Wilcoxon tests between models (SnTe, paper-grouped split),
temporal and strict leave-one-element-out results, Magpie and physical descriptors."""
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import r2_score
O = "paper/results/v18/"; F = "paper/results/families/"
rows = []
for fam in ["SnTe", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    st = json.load(open(F + fam + "/prep_stats.json")); b = pd.read_csv(F + fam + "/bench.csv"); mg = pd.read_csv(F + fam + "/magpie.csv"); dn = pd.read_csv(F + fam + "/dopnet.csv")
    lo = pd.read_csv(F + fam + "/loeo.csv"); lo = lo[(lo.model == "XGBoost") & (lo.features == "element fractions")]
    for sp in ["random", "paper", "dopant", "temporal"]:
        def g(df, feat, model):
            x = df[(df.split == sp) & (df.features == feat) & (df.model == model)]
            return x.iloc[0] if len(x) else None
        for lab, x in [("XGBoost, element fractions", g(b, "element fractions", "XGBoost")), ("Random forest, element fractions", g(b, "element fractions", "Random forest")),
                       ("XGBoost, physical descriptors", g(b, "physical descriptors", "XGBoost")), ("XGBoost, Magpie", mg[mg.split == sp].iloc[0] if (mg.split == sp).any() else None),
                       ("DopNet", dn[dn.split == sp].iloc[0] if (dn.split == sp).any() else None)]:
            if x is not None: rows.append(dict(family=fam, split=sp, model=lab, n=x.n, R2=x.R2, R2_perT=x.R2_perT, rho_perT=x.Spearman_perT, MAE=x.MAE, papers=st["clean_papers"], records=st["clean_rows"]))
    if len(lo): x = lo.iloc[0]; rows.append(dict(family=fam, split="leave-one-element-out", model="XGBoost, element fractions", n=x.n_pairs, R2=x.R2_all, R2_perT=x.R2_perT, rho_perT=x.Spearman_perT, MAE=x.MAE, papers=st["clean_papers"], records=st["clean_rows"]))
g = pd.read_csv("paper/results/gpu_summary.csv")
for _, x in g[g.model == "crabnet"].iterrows(): rows.append(dict(family=x.family, split=x.split, model="CrabNet", n=x.n, R2=x.R2, R2_perT=x.R2_perT, rho_perT=x.Spearman_perT, MAE=x.MAE))
B = pd.DataFrame(rows); B.to_csv(O + "benchmark_table.csv", index=False)
pd.set_option("display.width", 220); print(B[B.family == "SnTe"].round(3).to_string(index=False))
# temporal cut-offs
cut = {}
for fam in ["SnTe", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d = pd.read_pickle(F + fam + "/feats.pkl"); c = int(np.floor(np.quantile(d.year, 0.70))); cut[fam] = dict(cut=c, test_rows=int((d.year > c).sum()), test_papers=int(d[d.year > c].SID.nunique()), train_papers=int(d[d.year <= c].SID.nunique()))
json.dump(cut, open(O + "temporal_cuts.json", "w"), indent=1); print(cut)
# paired paper-level Wilcoxon tests, SnTe, paper-grouped split: absolute error averaged per paper (doped samples)
d = pd.read_pickle(F + "SnTe/feats.pkl"); y = d.ZT.values; dop = d.n_extra.values > 0
P = pd.read_pickle(F + "SnTe/preds.pkl"); DN = pd.read_pickle(F + "SnTe/dopnet_preds.pkl")
base = P[("paper", "element fractions", "XGBoost")]
comps = {"Random forest, element fractions": P[("paper", "element fractions", "Random forest")], "1-NN, element fractions": P[("paper", "element fractions", "1-NN")],
         "XGBoost, physical descriptors": P[("paper", "physical descriptors", "XGBoost")], "XGBoost, physical + global prior": P[("paper", "physical + global prior", "XGBoost")],
         "XGBoost, temperature only": P[("paper", "temperature only", "XGBoost")], "DopNet": DN["paper"]}
def per_paper(p):
    df = pd.DataFrame(dict(sid=d.SID.values, e=np.abs(p - y)))[dop]; return df.groupby("sid").e.mean()
e0 = per_paper(base); W = []
for k, p in comps.items():
    e1 = per_paper(p); j = e0.index.intersection(e1.index); st_, pv = wilcoxon(e0[j], e1[j])
    W.append(dict(comparison="XGBoost (element fractions) vs " + k, papers=len(j), MAE_xgb=e0[j].mean(), MAE_other=e1[j].mean(), better_share=(e0[j] < e1[j]).mean(), p=pv))
W = pd.DataFrame(W); m = len(W); order = W.p.rank(method="first").astype(int)
W["p_holm"] = [min(1, pv * (m - r + 1)) for pv, r in zip(W.p, order)]                      # Holm step-down (monotonised below)
W = W.sort_values("p"); W["p_holm"] = np.maximum.accumulate(W.p_holm.values); W.to_csv(O + "wilcoxon_models.csv", index=False); print(W.round(4).to_string(index=False))
