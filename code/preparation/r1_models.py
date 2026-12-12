"""R1. Element-only models on the extended 300-900 K data; interval calibration under paper-grouped CV; candidates ranked by number of
dopant elements (1-5) at 873 K with S, sigma, kappa, ZT, calibrated intervals, single-band quantities, reliability and feasibility flags."""
import itertools
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers
from r0_common import *
A = load(); ELS = elements(A); X = X_of(A.comp, A["T"], A.rev, ELS); Y = {t: A[t].values for t in TARGETS}; sids = A.SID.values
print("records", len(A), "papers", A.SID.nunique(), "elements", len(ELS))
# ---------------- 1. paper-grouped CV with bootstrap ensembles inside each fold (interval calibration)
pid = arch(pd.unique(sids), "r0"); fold = pd.Series(np.random.default_rng(0).permutation(len(pid)) % 5, index=pid); g = A.SID.map(fold).values
CV = {t: np.zeros((len(A), 3)) for t in TARGETS}
for k in range(5):
    tr, te = g != k, g == k
    ens = boot_fit(X[tr], {t: Y[t][tr] for t in TARGETS}, sids[tr], B=10, seed0=1000 + 10 * k); P = boot_pred(ens, X[te])
    for t in TARGETS: CV[t][te] = np.c_[P[t].mean(0), np.quantile(P[t], 0.1, 0), np.quantile(P[t], 0.9, 0)]
    print("fold", k, "done", flush=True)
cv = A[["SID", "sample_id", "T", "nd", "rev"]].copy(); cv["fold"] = g
for t in TARGETS: cv[t] = Y[t]; cv[t + "_mean"], cv[t + "_p10"], cv[t + "_p90"] = CV[t].T
cv.to_pickle(OUT + "cv_predictions.pkl")
hi = (cv["T"] >= 850) & (cv.nd >= 1) & (cv.rev == 0)
cal = []; Q = {}
for t in TARGETS:
    r = cv[t] - cv[t + "_mean"]
    raw = ((cv[t] >= cv[t + "_p10"]) & (cv[t] <= cv[t + "_p90"]))[hi].mean()
    # cross-fitted additive (conformal-type) interval: residual quantiles from the other folds
    inside = []
    for k in range(5):
        o = hi & (cv.fold != k); i = hi & (cv.fold == k)
        q1, q9 = np.quantile(r[o], [0.1, 0.9]); inside.append(((r[i] >= q1) & (r[i] <= q9)).values)
    cf = np.concatenate(inside).mean(); Q[t] = tuple(np.quantile(r[hi], [0.1, 0.9]))
    # after a laboratory offset estimated from other samples of the same paper and temperature (calibration scenario)
    dd = cv[hi].assign(r=r[hi]); cnt = dd.groupby(["SID", "T"]).r.transform("count"); sm = dd.groupby(["SID", "T"]).r.transform("sum")
    ro = (dd.r - (sm - dd.r) / (cnt - 1)).where(cnt >= 2).dropna(); Q[t + "_lab"] = tuple(np.quantile(ro, [0.1, 0.9]))
    cal.append(dict(target=t, n=int(hi.sum()), papers=cv[hi].SID.nunique(), raw_bootstrap_coverage=raw, calibrated_coverage_crossfit=cf,
                    q10=Q[t][0], q90=Q[t][1], q10_after_lab_offset=Q[t + "_lab"][0], q90_after_lab_offset=Q[t + "_lab"][1],
                    raw_halfwidth=np.median((cv[t + "_p90"] - cv[t + "_p10"])[hi]) / 2, calibrated_halfwidth=(Q[t][1] - Q[t][0]) / 2, lab_halfwidth=(Q[t + "_lab"][1] - Q[t + "_lab"][0]) / 2))
CAL = pd.DataFrame(cal); CAL.to_csv(OUT + "interval_calibration.csv", index=False); print(CAL.round(3).to_string(index=False))
# ---------------- 2. final ensemble
ENS = boot_fit(X, Y, sids, B=20, seed0=100); import pickle; pickle.dump((ENS, ELS), open(OUT + "ensemble.pkl", "wb"))
# ---------------- 3. candidates by number of dopant elements
NR = A[A.rev == 0]; S1 = NR.drop_duplicates("sample_id")
papers_of = S1.groupby("set").SID.nunique(); xs_all = {}
for d in S1.ex:
    for k, v in per_fu(d).items(): xs_all.setdefault(k, []).append(v)
rng_all = {k: (min(v), max(v)) for k, v in xs_all.items()}
cands = []
for st, gset in S1[S1.nd >= 1].groupby("set"):
    els = st.split("+"); kk = len(els); npap = papers_of[st]
    if "Pb" in els: continue
    if (kk == 1 and npap < 3) or (kk == 2 and npap < 2): continue
    X_ = pd.DataFrame([per_fu(d) for d in gset.ex])
    if kk == 1: grids = [sorted(set(np.round(np.quantile(X_[els[0]], [0.1, 0.25, 0.5, 0.75, 0.9]), 3)))]; combos = [{els[0]: v} for v in grids[0]]
    elif kk <= 3: combos = [dict(zip(els, c)) for c in itertools.product(*[sorted(set(np.round(np.quantile(X_[e], [0.25, 0.5, 0.75]), 3))) for e in els])]
    else: combos = [{e: round(r[e], 3) for e in els} for _, r in X_.drop_duplicates().iterrows()]
    for c in combos: cands.append(dict(k=kk, set=st, papers_set=int(npap), comp=comp_string(c), x=c))
C = pd.DataFrame(cands).drop_duplicates("comp").reset_index(drop=True)
C = pd.concat([pd.DataFrame([dict(k=0, set="SnTe", papers_set=int(papers_of.get("SnTe", 0)), comp="SnTe", x={})]), C], ignore_index=True)
print("candidates per k:", C.groupby("k").size().to_dict(), "| sets:", C.groupby("k").set.nunique().to_dict())
def predict(comps, T, rev):
    Xc = X_of(comps, [T] * len(comps), [rev] * len(comps), ELS); return boot_pred(ENS, Xc)
P = predict(C.comp, 873, 0); Pb = predict(C.comp, 873, 1); P3 = predict(C.comp, 300, 0)
for t in TARGETS:
    C[t] = P[t].mean(0); C[t + "_p10"] = np.quantile(P[t], 0.1, 0); C[t + "_p90"] = np.quantile(P[t], 0.9, 0)
    C[t + "_cal10"] = C[t] + Q[t][0]; C[t + "_cal90"] = C[t] + Q[t][1]; C[t + "_lab10"] = C[t] + Q[t + "_lab"][0]; C[t + "_lab90"] = C[t] + Q[t + "_lab"][1]
C["ZT_best_sample"] = Pb["ZT"].mean(0); C["S_300K"] = P3["S"].mean(0)
C["sigma"] = 10 ** C.logsig
C["ZT_from_props"] = (C.S * 1e-6) ** 2 * C.sigma * 100 * 873 / C.kappa
C["eta"], C["mu_w"], C["kappa_L"], C["B"], C["zT_max_SPB"] = spb(C.S.values, C.sigma.values, C.kappa.values, 873.0)
C["p300_cm3"] = hall_p(C.S_300K.values, 300.0, 0.38); C["p300_lo"] = hall_p(C.S_300K.values, 300.0, 0.23); C["p300_hi"] = hall_p(C.S_300K.values, 300.0, 0.42)
# ---------------- 4. reliability: support at 850-900 K and nearest measured sample
H = A[(A["T"] >= 850) & (A["T"] <= 900)].copy(); H["xfu"] = H.ex.map(per_fu)
def dist(a, b): ks = set(a) | set(b); return float(np.sqrt(sum((a.get(k, 0) - b.get(k, 0)) ** 2 for k in ks)))
rel = []
for r in C.itertuples():
    same = H[H.set == r.set]
    near = same[same.xfu.map(lambda d: all(0.5 * r.x[k] <= d.get(k, 0) <= 1.5 * r.x[k] for k in r.x)).astype(bool).values] if (r.x and len(same)) else same
    dd = H.xfu.map(lambda d: dist(d, r.x)); j = dd.idxmin(); n = H.loc[j]
    rel.append(dict(papers_set_850_900=same.SID.nunique(), samples_set_850_900=same.sample_id.nunique(), papers_similar_x=near.SID.nunique(), samples_similar_x=near.sample_id.nunique(),
                    nearest_doi=n.doi, nearest_comp=n.comp, nearest_T=int(n["T"]), nearest_ZT=n.ZT, nearest_distance=dd[j], nearest_is_review=bool(n.rev)))
C = pd.concat([C, pd.DataFrame(rel)], axis=1)
# ---------------- 5. feasibility flags
SOL = {"Cd": (0.03, "Tan 2014"), "Hg": (0.03, "Tan 2015 EES"), "Mn": (0.13, "Tan 2015; Wu 2015 (9-13%)"), "Ag": (0.07, "Liu 2022 (0.5% alone, >7% with Sb)")}
TOX = {"Cd", "Hg", "Pb", "Tl", "As"}; COST = {"In", "Ag", "Ge", "Ga", "Au", "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Yb", "Y", "Sc"}
def flags(x):
    out = []
    for k_, v in x.items():
        lo, hi_ = rng_all.get(k_, (np.nan, np.nan))
        if v < lo - 1e-9 or v > hi_ + 1e-9: out.append(f"{k_} outside reported range")
        if k_ in SOL and v > SOL[k_][0]: out.append(f"{k_} above reported solubility (~{SOL[k_][0]:g}, {SOL[k_][1]}): second phase likely")
        elif k_ in SOL and v >= 0.8 * SOL[k_][0]: out.append(f"{k_} near solubility limit (~{SOL[k_][0]:g}, {SOL[k_][1]})")
    if any(k_ in TOX for k_ in x): out.append("toxic: " + ",".join(sorted(set(x) & TOX)))
    if any(k_ in COST for k_ in x): out.append("costly: " + ",".join(sorted(set(x) & COST)))
    if "Ag" in x and "Sb" not in x and x["Ag"] > 0.005: out.append("Ag above 0.5% needs Sb/Bi (AgSbTe2-type) for solubility")
    return "; ".join(out)
C["flags"] = C.x.map(flags); C["sol_unknown"] = C.x.map(lambda x: ",".join(k_ for k_ in x if k_ not in SOL and k_ not in ("Ge",)))
C.to_pickle(OUT + "candidates_873K.pkl")
TOP = C.sort_values("ZT", ascending=False).groupby("k").head(8).sort_values(["k", "ZT"], ascending=[True, False])
pd.set_option("display.width", 250)
print(TOP[["k", "comp", "papers_set", "ZT", "ZT_cal10", "ZT_cal90", "ZT_best_sample", "S", "sigma", "kappa", "samples_set_850_900", "nearest_ZT", "flags"]].round(2).to_string(index=False))
# ---------------- 6. temperature curves 300-873 K for the leading compositions (top 5 per k)
TT = [300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 873]; lead = C.sort_values("ZT", ascending=False).groupby("k").head(5)
cur = []
for r in lead.itertuples():
    PP = predict([r.comp] * len(TT), 0, 0) if False else boot_pred(ENS, X_of([r.comp] * len(TT), TT, [0] * len(TT), ELS))
    for i, T in enumerate(TT): cur.append(dict(k=r.k, comp=r.comp, T=T, ZT=PP["ZT"][:, i].mean(), ZT_p10=np.quantile(PP["ZT"][:, i], .1), ZT_p90=np.quantile(PP["ZT"][:, i], .9),
                                               S=PP["S"][:, i].mean(), sigma=10 ** PP["logsig"][:, i].mean(), kappa=PP["kappa"][:, i].mean()))
CU = pd.DataFrame(cur); avg = CU.groupby("comp").apply(lambda g: np.trapezoid(g.ZT, g["T"]) / (873 - 300)).rename("ZT_avg_300_873")
CU.to_csv(OUT + "temperature_curves.csv", index=False); avg.to_csv(OUT + "average_ZT.csv"); print(avg.sort_values(ascending=False).head(10).round(2))
