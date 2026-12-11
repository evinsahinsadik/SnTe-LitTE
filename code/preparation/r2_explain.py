"""R2. Explainability (TreeSHAP, PDP/ICE, pair interactions) for the element-only ZT, S, log sigma, kappa models, and a retrospective
comparison of model choices with simple rules at 800-900 K."""
from r0_common import *
A = load(); ELS = elements(A); F = ELS + ["T", "best_sample_flag"]
X = X_of(A.comp, A["T"], A.rev, ELS)
M = {t: mk(0).fit(X, A[t].values) for t in TARGETS}
hi = ((A["T"] >= 800) & (A.rev == 0)).values; Xh = X[hi]; Ah = A[hi].reset_index(drop=True)
# ---------------- SHAP (xgboost TreeSHAP)
rows = []
for t in TARGETS:
    sv = M[t].get_booster().predict(xgb.DMatrix(Xh), pred_contribs=True)[:, :-1]
    for j, f in enumerate(ELS):
        has = Xh[:, j] > 0
        if has.sum() < 5: continue
        rows.append(dict(target=t, element=f, samples=int(has.sum()), papers=Ah[has].SID.nunique(), mean_shap_when_present=sv[has, j].mean(), mean_abs_shap_all=np.abs(sv[:, j]).mean()))
    rows.append(dict(target=t, element="T", samples=len(Xh), papers=Ah.SID.nunique(), mean_shap_when_present=np.nan, mean_abs_shap_all=np.abs(sv[:, len(ELS)]).mean()))
SH = pd.DataFrame(rows); SH.to_csv(OUT + "shap_summary.csv", index=False)
W = SH[SH.element != "T"].pivot(index="element", columns="target", values="mean_shap_when_present")
W = W[["ZT", "S", "logsig", "kappa"]].dropna(how="all"); W["papers"] = SH[SH.target == "ZT"].set_index("element").papers
W = W[W.papers >= 3].sort_values("ZT", ascending=False); W.to_csv(OUT + "shap_by_element.csv"); print(W.round(3).to_string())
# ---------------- PDP / ICE at 873 K
KEY = [e for e in ["Mn", "Bi", "Sb", "Zn", "In", "Cd", "Ag", "Cu", "Ge", "Ca", "Mg"] if e in ELS]
S1 = A[A.rev == 0].drop_duplicates("sample_id"); xmax = {e: np.quantile([2 * d[e] for d in S1.ex if e in d], 0.95) for e in KEY}
def base_pred(t, e, xs, base=None):
    rows = []
    for x in xs:
        d = dict(base or {}); d[e] = x; rows.append(comp_string(d))
    return M[t].predict(X_of(rows, [873] * len(rows), [0] * len(rows), ELS))
pdp = []
for e in KEY:
    xs = np.linspace(0, xmax[e], 25)
    for t in TARGETS:
        y = base_pred(t, e, xs)
        for x, v in zip(xs, y): pdp.append(dict(element=e, target=t, x=x, value=v))
PD = pd.DataFrame(pdp); PD.to_csv(OUT + "pdp_873K.csv", index=False)
# ICE for ZT: vary the element in compositions (doped, 850-900 K) that contain it
ice = []
H = A[(A["T"] >= 850) & (A.rev == 0) & (A.nd >= 1)].drop_duplicates("sample_id")
for e in KEY[:6]:
    hs = H[H.ex.map(lambda d: e in d)]
    for _, r in hs.head(25).iterrows():
        base = {k: v for k, v in per_fu(r.ex).items() if k != e}
        xs = np.linspace(0, xmax[e], 15); y = base_pred("ZT", e, xs, base)
        for x, v in zip(xs, y): ice.append(dict(element=e, sample=r.sample_id, x=x, ZT=v))
IC = pd.DataFrame(ice); IC.to_csv(OUT + "ice_ZT_873K.csv", index=False)
# joint (AgSbTe2-like) PDP: Ag and Sb together
xs = np.linspace(0, 0.1, 21); agsb = M["ZT"].predict(X_of([comp_string({"Ag": x, "Sb": x}) for x in xs], [873] * len(xs), [0] * len(xs), ELS))
pd.DataFrame(dict(x_Ag_eq_x_Sb=xs, ZT=agsb)).to_csv(OUT + "pdp_AgSb_joint.csv", index=False)
# ---------------- pair interactions: 2D PDP (ZT, 873 K) and SHAP interaction values
PAIRS = [("Bi", "Mn"), ("Sb", "Zn"), ("In", "Mn"), ("Bi", "Zn"), ("Ag", "Sb"), ("Cd", "Mn"), ("In", "Cd"), ("Bi", "In")]
PAIRS = [p for p in PAIRS if p[0] in ELS and p[1] in ELS]; grid2 = []
for a, b in PAIRS:
    xa = np.linspace(0, xmax.get(a, 0.1), 11); xb = np.linspace(0, xmax.get(b, 0.1), 11)
    comps = [comp_string({a: u, b: v}) for u in xa for v in xb]; y = M["ZT"].predict(X_of(comps, [873] * len(comps), [0] * len(comps), ELS))
    k = 0
    for u in xa:
        for v in xb: grid2.append(dict(pair=f"{a}+{b}", xa=u, xb=v, ZT=y[k])); k += 1
G2 = pd.DataFrame(grid2); G2.to_csv(OUT + "pdp2d_pairs_873K.csv", index=False)
# interaction strength: ZT(a,b) - ZT(a,0) - ZT(0,b) + ZT(0,0) at the median reported levels
inter = []
for a, b in PAIRS:
    g = G2[G2.pair == f"{a}+{b}"]; ua = g.xa.unique()[5]; vb = g.xb.unique()[5]
    f = lambda u, v: g[(np.isclose(g.xa, u)) & (np.isclose(g.xb, v))].ZT.iloc[0]
    both = Xh[:, ELS.index(a)] * Xh[:, ELS.index(b)] > 0
    si = M["ZT"].get_booster().predict(xgb.DMatrix(Xh[both]), pred_interactions=True)[:, ELS.index(a), ELS.index(b)] * 2 if both.sum() else np.array([np.nan])
    inter.append(dict(pair=f"{a}+{b}", x_a=ua, x_b=vb, ZT_both=f(ua, vb), ZT_a_only=f(ua, 0), ZT_b_only=f(0, vb), ZT_none=f(0, 0), interaction=f(ua, vb) - f(ua, 0) - f(0, vb) + f(0, 0),
                      shap_interaction_mean=np.nanmean(si), samples_with_both=int(both.sum()), papers_with_both=Ah[both].SID.nunique() if both.sum() else 0))
IN = pd.DataFrame(inter); IN.to_csv(OUT + "pair_interactions.csv", index=False); print(IN.round(3).to_string(index=False))
# ---------------- simple rules vs model at 800-900 K (paper-grouped CV predictions)
cv = pd.read_pickle(OUT + "cv_predictions.pkl"); A2 = A.copy(); A2["pred"] = cv.ZT_mean.values; A2["xtot"] = A2.ex.map(lambda d: 2 * sum(d.values()))
res = []
for T in [800, 850, 900]:
    g = A2[(A2["T"] == T) & (A2.rev == 0) & (A2.nd >= 1)]
    for sid, gp in g.groupby("SID"):
        if len(gp) < 3: continue
        best = gp.ZT.max(); others = g[g.SID != sid]; lit = others.loc[others.ZT.idxmax()]
        dl = gp.ex.map(lambda d: dist(per_fu(d), per_fu(lit.ex)) if False else np.sqrt(sum((2 * d.get(k, 0) - 2 * lit.ex.get(k, 0)) ** 2 for k in set(d) | set(lit.ex))))
        pick = {"model": gp.loc[gp.pred.idxmax()].ZT, "highest content": gp.loc[gp.xtot.idxmax()].ZT, "closest to literature best": gp.loc[dl.idxmin()].ZT}
        for k_, v in pick.items(): res.append(dict(T=T, SID=sid, n=len(gp), rule=k_, picked_best=float(v >= best - 1e-9), regret=float(best - v), rel=float(v / best)))
        res.append(dict(T=T, SID=sid, n=len(gp), rule="random", picked_best=1 / len(gp), regret=best - gp.ZT.mean(), rel=gp.ZT.mean() / best))
R = pd.DataFrame(res); RS = R.groupby(["T", "rule"]).agg(papers=("SID", "nunique"), hit_rate=("picked_best", "mean"), mean_regret=("regret", "mean"), median_rel=("rel", "median")).reset_index()
RS.to_csv(OUT + "rule_comparison.csv", index=False); print(RS.round(3).to_string(index=False))
