"""Pseudo-prospective (temporal) test of the design conclusions. Extended ZT models (same features and settings as the design
models of s24c) are trained only on papers published up to 2020 (10 paper-bootstrap models) and frozen; they are then confronted with the
papers published from 2021 on, which they never saw:
 T1 second phases: predicted vs measured gain of each composite over the best single-phase sample of the same paper and temperature;
 T2 the design contrast (Mn 0.12, Sb 0.06; AgSbTe2 0 -> 5 mol%, 873 K, typical laboratory) as it would have been stated in 2020;
 T3 within-paper ranking of doped samples (model vs dopant-content rule);
 T4 absolute prediction anchored on the paper's own pristine sample vs look-up of literature gains (look-up built from <=2020 papers)."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr, wilcoxon
src = open("paper/code/s24c_extended.py").read().split("# ------------------------------------------------------------------ 2. candidate search")[0]
src = src.replace('O = "paper/results/v16/"', 'O = "paper/results/v42/tmp_"')
ns = {}; exec(compile(src, "s24c_setup", "exec"), ns)
A, feat, X3, Y, mk, ELS, CL = ns["A"], ns["feat"], ns["X3"], ns["Y"], ns["mk"], ns["ELS"], ns["CL"]
sys.path.insert(0, "paper/code"); from r_year import year
A["year"] = A.SID.map(lambda s: year(s)); assert A.year.notna().all()
old = (A.year <= 2020).values; new = ~old; rev = (A.src == "review").values; Tv = A["T"].values; y = A.ZT.values
REVCOL = len(ELS) + 1; Xt = X3.copy(); Xt[:, REVCOL] = 0.0                      # typical-laboratory setting for all predictions
pid = A.SID[old].unique(); B = 10; P = []
for b in range(B):
    bs = np.random.default_rng(500 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
    idx = np.where(A.SID.isin(w.index).values & old)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
    m = mk(b).fit(X3[idx], Y["ZT"][idx], sample_weight=sw); P.append(m.predict(Xt)); globals().setdefault("MODELS", []).append(m)
P = np.array(P); p = P.mean(0)
out = dict(old_papers=int(A.SID[old].nunique()), old_records=int(old.sum()), new_papers=int(A.SID[new].nunique()), new_records=int(new.sum()),
           new_papers_nonreview=int(A.SID[new & ~rev].nunique()))
# ---------------- T2: the 2020 design contrast
c = {"Mn": 0.12, "Sb": 0.06}
f0 = np.array([feat(c, 873, 0)]); f5 = np.array([feat(c, 873, 0, "AgSbTe2", 0.05)]); f10 = np.array([feat(c, 873, 0, "AgSbTe2", 0.10)])
g5 = np.array([m.predict(f5)[0] - m.predict(f0)[0] for m in MODELS]); g10 = np.array([m.predict(f10)[0] - m.predict(f0)[0] for m in MODELS])
out["T2_design_contrast_2020"] = dict(base=round(float(np.mean([m.predict(f0)[0] for m in MODELS])), 3), gain_5mol=round(float(g5.mean()), 3),
                                      gain_5mol_p10_p90=[round(float(np.quantile(g5, q)), 3) for q in (.1, .9)], gain_10mol=round(float(g10.mean()), 3),
                                      positive_share=float((g5 > 0).mean()), Ag_class_papers_le2020=int(A[old & (A.ph_class == "Ag").values].SID.nunique()))
# ---------------- T1: composites of post-2020 papers against the best single-phase sample of the same paper and temperature
hasph = (A.ph_class != "none").values; rows = []
for (sid, T), g in A[new & ~rev].groupby(["SID", "T"]):
    ix = g.index.values; comp = ix[hasph[ix]]; single = ix[~hasph[ix]]
    if len(comp) == 0 or len(single) == 0: continue
    ref = single[np.argmax(y[single])]
    for i in comp: rows.append(dict(SID=sid, T=T, cls=A.ph_class[i], frac=A.ph_frac[i], meas=y[i] - y[ref], pred=p[i] - p[ref], pred_sd=float(np.std(P[:, i] - P[:, ref]))))
C = pd.DataFrame(rows)
# look-up baseline: median measured composite gain in <=2020 papers (same comparison), by phase class
lr = []
for (sid, T), g in A[old & ~rev].groupby(["SID", "T"]):
    ix = g.index.values; comp = ix[hasph[ix]]; single = ix[~hasph[ix]]
    if len(comp) and len(single):
        ref = single[np.argmax(y[single])]; lr += [dict(cls=A.ph_class[i], T=T, gain=y[i] - y[ref]) for i in comp]
L = pd.DataFrame(lr); Lc = L.groupby("cls").gain.median().to_dict(); La = L.gain.median()
C["lookup"] = C.cls.map(lambda k: Lc.get(k, La))
def t1(X):
    r = dict(composites=len(X), papers=int(X.SID.nunique()), meas_mean=round(float(X.meas.mean()), 3), pred_mean=round(float(X.pred.mean()), 3),
             meas_pos=round(float((X.meas > 0).mean()), 3), pred_pos=round(float((X.pred > 0).mean()), 3),
             sign_agree=round(float((np.sign(X.meas) == np.sign(X.pred)).mean()), 3), spearman=round(float(spearmanr(X.meas, X.pred)[0]), 3) if len(X) > 4 else None,
             MAE_model=round(float((X.pred - X.meas).abs().mean()), 3), MAE_lookup=round(float((X.lookup - X.meas).abs().mean()), 3),
             spearman_lookup=round(float(spearmanr(X.meas, X.lookup)[0]), 3) if len(X) > 4 and X.lookup.nunique() > 1 else None)
    return r
out["T1_composites_all_T"] = t1(C); out["T1_composites_800_850K"] = t1(C[C["T"].isin([800, 850])]); out["T1_composites_600_700K"] = t1(C[C["T"].isin([600, 700])])
out["T1_by_class_800_850K"] = {k: t1(g) for k, g in C[C["T"].isin([800, 850])].groupby("cls") if len(g) >= 3}
out["T1_lookup_le2020_median_gain"] = {k: round(float(v), 3) for k, v in Lc.items()}
# ---------------- T3: within-paper ranking of doped single-phase samples in post-2020 papers
dop = (A.nd.values > 0) & ~hasph; rule = np.array([2 * sum(d.values()) for d in A.ex]); rk = []; pr = []
for (sid, T), g in A[new & ~rev & dop].groupby(["SID", "T"]):
    ix = g.index.values
    if len(ix) >= 3 and len(np.unique(y[ix])) > 2:
        rk.append(dict(SID=sid, T=T, model=spearmanr(y[ix], p[ix])[0], rule=spearmanr(y[ix], rule[ix])[0] if len(np.unique(rule[ix])) > 1 else np.nan))
    for a in range(len(ix)):
        for b2 in range(a + 1, len(ix)):
            i, j = ix[a], ix[b2]
            if y[i] != y[j]: pr.append(dict(SID=sid, meas=np.sign(y[i] - y[j]), model=np.sign(p[i] - p[j]), rule=np.sign(rule[i] - rule[j])))
R = pd.DataFrame(rk); Rp = R.groupby("SID")[["model", "rule"]].mean(); Pp = pd.DataFrame(pr)
sc = lambda d_, c_: float(((d_[c_] == d_.meas) + 0.5 * (d_[c_] == 0)).mean())
out["T3_ranking"] = dict(papers=len(Rp), model_median_rho=round(float(Rp.model.median()), 3), rule_median_rho=round(float(Rp.rule.median()), 3),
                         model_pos=round(float((Rp.model > 0).mean()), 3), pairs=len(Pp), pair_model=round(sc(Pp, "model"), 3), pair_rule=round(sc(Pp, "rule"), 3))
# ---------------- T4: anchored absolute prediction vs look-up (both built from <=2020 papers only)
pris = (A.nd.values == 0) & ~hasph & ~rev
P0 = pd.DataFrame(dict(SID=A.SID[pris], T=Tv[pris], y=y[pris], p=p[pris])).groupby(["SID", "T"]).median()
def ratios(mask):
    r = []
    for i in np.where(mask & dop & ~rev)[0]:
        k = (A.SID[i], Tv[i])
        if k in P0.index and P0.loc[k, "y"] > 0: r.append(dict(T=Tv[i], x=rule[i], ratio=y[i] / P0.loc[k, "y"]))
    return pd.DataFrame(r)
Ro = ratios(old); medT = Ro.groupby("T").ratio.median().to_dict()
D = []
for i in np.where(new & dop & ~rev)[0]:
    k = (A.SID[i], Tv[i])
    if k in P0.index and P0.loc[k, "y"] > 0 and Tv[i] in medT:
        D.append(dict(SID=A.SID[i], T=Tv[i], y=y[i], ml_raw=p[i], ml_anchor=p[i] + P0.loc[k, "y"] - P0.loc[k, "p"], lookup=P0.loc[k, "y"] * medT[Tv[i]], pristine=P0.loc[k, "y"]))
D = pd.DataFrame(D); mae = lambda X, c_: float((X[c_] - X.y).abs().mean())
G = D.groupby("SID").apply(lambda X: pd.Series({c_: mae(X, c_) for c_ in ["ml_anchor", "lookup", "ml_raw", "pristine"]}))
out["T4_anchor"] = dict(records=len(D), papers=int(D.SID.nunique()), **{f"MAE_{c_}": round(mae(D, c_), 4) for c_ in ["ml_raw", "ml_anchor", "lookup", "pristine"]},
                        papers_ml_better=int((G.ml_anchor < G.lookup).sum()), wilcoxon_p=float(wilcoxon(G.ml_anchor, G.lookup).pvalue) if len(G) > 5 else None,
                        MAE_by_T={int(T): dict(ml_anchor=round(mae(g, "ml_anchor"), 3), lookup=round(mae(g, "lookup"), 3), n=len(g)) for T, g in D.groupby("T")})
json.dump(out, open("paper/results/v42/temporal_design.json", "w"), indent=1, default=float)
C.to_csv("paper/results/v42/temporal_composites.csv", index=False)
print(json.dumps(out, indent=1, default=float))
# ---------------- T5: post-2020 reported peak values (review points) against the 2020 model in the best-sample setting
Xb = X3.copy(); Xb[:, REVCOL] = 1.0; Pb = np.array([m.predict(Xb) for m in MODELS]).mean(0)
pk = new & rev; K = pd.DataFrame(dict(SID=A.SID[pk], T=Tv[pk], cls=A.ph_class[pk], y=y[pk], pred=Pb[pk], typ=p[pk]))
res5 = dict(peaks=len(K), papers=int(K.SID.nunique()), by_class=K.groupby("cls").agg(n=("y", "size"), meas=("y", "mean"), pred=("pred", "mean")).round(3).to_dict("index"),
            spearman=round(float(spearmanr(K.y, K.pred)[0]), 3), MAE=round(float((K.pred - K.y).abs().mean()), 3),
            coverage_best_sample_interval=round(float(((K.y >= K.pred - 0.26) & (K.y <= K.pred + 0.40)).mean()), 3), mean_resid=round(float((K.y - K.pred).mean()), 3))
ag = K[K.cls == "Ag"].y.values; no = K[K.cls == "none"].y.values
from scipy.stats import mannwhitneyu
res5["Ag_vs_none_measured"] = dict(Ag_mean=round(float(ag.mean()), 3), none_mean=round(float(no.mean()), 3), p_mannwhitney=round(float(mannwhitneyu(ag, no, alternative="greater").pvalue), 4) if len(ag) > 2 else None)
res5["Ag_vs_none_predicted_2020"] = dict(Ag_mean=round(float(K[K.cls == "Ag"].pred.mean()), 3), none_mean=round(float(K[K.cls == "none"].pred.mean()), 3))
out["T5_peaks"] = res5; json.dump(out, open("paper/results/v42/temporal_design.json", "w"), indent=1, default=float)
print(json.dumps(res5, indent=1, default=float)); K.to_csv("paper/results/v42/temporal_peaks.csv", index=False)
