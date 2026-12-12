"""Extended 300-900 K model: grouped validation of the extended model and its ablations (best-sample flag, second-phase
features), errors by temperature and element, coverage of individual and same-paper-difference intervals (30 bootstrap models per fold),
probability of ZT > 2, temperature-dependent and grouped SHAP, correlation of element fractions."""
import json, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers, ghost_elements
from pymatgen.core import Composition
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
O = "paper/results/v18/"; V = "paper/results/v16/"
A = pd.read_pickle(V + "snte_300_900_corrected.pkl").reset_index(drop=True)
FR = {}
def fr(f):
    if f not in FR: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
    return FR[f]
CL = ["Cu", "Ag", "M2+", "M3+", "other"]; ELS = sorted({e for f in A.comp for e in fr(f)} | ghost_elements(A)); Tv = A["T"].values; rev = (A.src == "review").values
XE = np.array([[fr(f).get(e, 0) for e in ELS] for f in A.comp]); PHF = np.c_[A.ph_frac.values, np.array([(A.ph_class == c).values for c in CL]).T.astype(float)]
XV = {"extended (flag + phase)": np.c_[XE, Tv, rev, PHF], "no best-sample flag": np.c_[XE, Tv, PHF], "no second-phase features": np.c_[XE, Tv, rev], "element fractions + T only": np.c_[XE, Tv]}
Y = {"ZT": A.ZT.values, "S": A.S.values, "logsig": np.log10(A.sigma.clip(lower=1e-3)).values, "kappa": A.kappa.values}
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
ev = (A.nd.values > 0) & ~rev                                   # evaluation: doped, measured curves (not review peak points)
TG = [300, 400, 500, 600, 700, 800, 850, 900]
def met(y, p, m, Ts):
    r2, rho, mae, w = [], [], [], []
    for T in Ts:
        mm = m & (Tv == T) & np.isfinite(p)
        if mm.sum() >= 10: r2.append(r2_score(y[mm], p[mm])); rho.append(spearmanr(y[mm], p[mm])[0]); mae.append(np.mean(np.abs(p[mm] - y[mm]))); w.append(np.mean(np.abs(p[mm] - y[mm]) <= 0.1))
    return np.mean(r2), np.mean(rho), np.mean(mae), np.mean(w)
dsets = A.ex.map(lambda d: set(d))
def folds(kind, rep):
    if kind == "paper":
        u = np.array(sorted(arch(A.SID.unique()))); mp = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5)); g = A.SID.map(mp).values; return [(g != k, g == k) for k in range(5)]
    u = np.array(sorted({e for s in dsets for e in s})); mp = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5)); out = []
    for k in range(5):
        hit = dsets.map(lambda s: any(mp[e] == k for e in s)).values; out.append((~hit, hit))
    return out
rows = []; P0 = None
for name, X in XV.items():
    for kind in ["paper", "element (strict)"]:
        for rep in range(5):
            s_ = np.zeros(len(A)); c_ = np.zeros(len(A))
            for tr, te in folds(kind, rep): s_[te] += mk(rep).fit(X[tr], Y["ZT"][tr]).predict(X[te]); c_[te] += 1
            p = np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)
            a = met(Y["ZT"], p, ev, TG); h = met(Y["ZT"], p, ev, [800, 850, 900])
            rows.append(dict(model=name, split=kind, rep=rep, R2_perT=a[0], rho_perT=a[1], MAE=a[2], within01=a[3], R2_perT_800_900=h[0], rho_800_900=h[1], MAE_800_900=h[2], within01_800_900=h[3]))
            if name.startswith("extended") and kind == "paper" and rep == 0: P0 = p
        print(name, kind, pd.DataFrame(rows)[lambda x: (x.model == name) & (x.split == kind)][["R2_perT", "R2_perT_800_900", "rho_800_900"]].mean().round(3).to_dict(), flush=True)
EV = pd.DataFrame(rows); EV.to_csv(O + "extended_validation_reps.csv", index=False)
EVm = EV.groupby(["model", "split"], sort=False).agg(["mean", "std"]); EVm.columns = [f"{a}_{b}" for a, b in EVm.columns]; EVm.drop(columns=["rep_mean", "rep_std"]).to_csv(O + "extended_validation.csv")
# ---------------- errors by temperature and by element (extended model, paper-grouped, assignment 0)
y = Y["ZT"]; byT = []
for T in TG:
    m = ev & (Tv == T)
    if m.sum(): e = P0[m] - y[m]; byT.append(dict(T=T, records=int(m.sum()), papers=int(A.SID[m].nunique()), R2=r2_score(y[m], P0[m]) if m.sum() > 5 else np.nan, MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)),
                                                 NRMSE=np.sqrt(np.mean(e ** 2)) / y[m].std(), bias=np.mean(e), within01=np.mean(np.abs(e) <= 0.1), within02=np.mean(np.abs(e) <= 0.2)))
cnt873 = dict(records_T873=int((Tv == 873).sum()), papers_T873=int(A.SID[Tv == 873].nunique()), review_T873=int(((Tv == 873) & rev).sum()),
              records_850_900=int(((Tv >= 850) & (Tv <= 900)).sum()), papers_850_900=int(A.SID[(Tv >= 850) & (Tv <= 900)].nunique()), measured_850_900_doped=int((ev & (Tv >= 850)).sum()), papers_measured_850_900=int(A.SID[ev & (Tv >= 850)].nunique()))
pd.DataFrame(byT).to_csv(O + "error_by_T.csv", index=False); json.dump(cnt873, open(O + "counts_873.json", "w"), indent=1); print(pd.DataFrame(byT).round(3).to_string(index=False)); print(cnt873)
hi = ev & (Tv >= 800); byE = []
for e_ in sorted({e for s in dsets[hi] for e in s}):
    m = hi & dsets.map(lambda s: e_ in s).values
    if A.SID[m].nunique() >= 2: er = P0[m] - y[m]; byE.append(dict(element=e_, records=int(m.sum()), papers=int(A.SID[m].nunique()), MAE=np.mean(np.abs(er)), bias=np.mean(er), within01=np.mean(np.abs(er) <= 0.1)))
pd.DataFrame(byE).sort_values("MAE").to_csv(O + "error_by_element_800_900.csv", index=False); print(pd.DataFrame(byE).sort_values("MAE").round(3).to_string(index=False))
# ---------------- coverage with 30 bootstrap models per fold (four properties), and coverage of same-paper differences (ZT)
X = XV["extended (flag + phase)"]; pid = arch(A.SID.unique()); gmap = dict(zip(sorted(pid), np.random.default_rng(0).permutation(len(pid)) % 5)); g = A.SID.map(gmap).values
mT = (Tv >= 850) & ev; COV = []; DIFF = []; RESrev = []
def paper_boot(ind, sids, B=2000, seed=26):
    """95% interval of a coverage by resampling whole papers"""
    ind = np.asarray(ind, float); sids = np.asarray(sids); u = pd.unique(sids); grp = {p: ind[sids == p] for p in u}; rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        bs = rng.choice(u, len(u), replace=True); v.append(np.concatenate([grp[p] for p in bs]).mean())
    return float(np.quantile(v, .025)), float(np.quantile(v, .975))
for t in ["ZT", "S", "logsig", "kappa"]:
    mean = np.full(len(A), np.nan); lo = np.full(len(A), np.nan); hi_ = np.full(len(A), np.nan); PP = {}
    for k in range(5):
        te = g == k; trp = train_papers(pid, gmap, k); sel = np.where(te & ((Tv >= 800)))[0]; Pk = []
        for b in range(30):
            bs = np.random.default_rng(1000 + 30 * k + b).choice(trp, len(trp), replace=True); w = pd.Series(bs).value_counts()
            idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
            Pk.append(mk(b).fit(X[idx], Y[t][idx], sample_weight=sw).predict(X[sel]))
        Pk = np.array(Pk); mean[sel] = Pk.mean(0); lo[sel] = np.quantile(Pk, .1, 0); hi_[sel] = np.quantile(Pk, .9, 0)
        for j, i in enumerate(sel): PP[i] = Pk[:, j]
    yy = Y[t]; s = np.where(mT)[0]; res = yy - mean; raw = np.mean((yy[s] >= lo[s]) & (yy[s] <= hi_[s])); ins = []
    for k in range(5):
        tr = s[g[s] != k]; te_ = s[g[s] == k]; q10, q90 = np.quantile(res[tr], [.1, .9]); ins += list((res[te_] >= q10) & (res[te_] <= q90))
    sids_ins = np.concatenate([A.SID.values[s[g[s] == k]] for k in range(5)])
    ins = np.array(ins); n = len(ins); cc = ins.mean(); blo, bhi = paper_boot(ins, sids_ins)
    COV.append(dict(target=t, n=n, papers=int(A.SID[s].nunique()), raw_coverage=raw, calibrated_coverage=cc, cal_lo95=blo, cal_hi95=bhi, q10=np.quantile(res[s], .1), q90=np.quantile(res[s], .9),
                    raw_halfwidth=np.median((hi_[s] - lo[s]) / 2), cal_halfwidth=(np.quantile(res[s], .9) - np.quantile(res[s], .1)) / 2))
    if t == "ZT":
        # same-paper differences at 800-900 K: doped minus the paper's pristine (both held out together)
        for sid in A.SID[mT].unique():
            for T in [800, 850, 900]:
                mp_ = np.where((A.SID.values == sid) & (Tv == T) & (A.nd.values == 0) & ~rev & (A.ph_frac.values == 0))[0]
                md_ = np.where((A.SID.values == sid) & (Tv == T) & (A.nd.values > 0) & ~rev)[0]
                if len(mp_) == 0 or len(md_) == 0 or mp_[0] not in PP: continue
                pp = np.mean([PP[i] for i in mp_ if i in PP], 0); yp = yy[mp_].mean()
                for i in md_:
                    if i not in PP: continue
                    dpred = PP[i] - pp; DIFF.append(dict(SID=sid, T=T, meas=yy[i] - yp, mean=dpred.mean(), lo=np.quantile(dpred, .1), hi=np.quantile(dpred, .9)))
        # residuals of review peak points (best-sample predictions)
        sr = np.where(rev & (Tv >= 800) & np.isfinite(mean))[0]; RESrev = list(yy[sr] - mean[sr])
        json.dump(dict(typical_residuals_850_900=[float(v) for v in res[s]]), open(O + "typical_residuals.json", "w"))
CV = pd.DataFrame(COV); CV.to_csv(O + "interval_coverage.csv", index=False); print(CV.round(3).to_string(index=False))
DF = pd.DataFrame(DIFF); DF["res"] = DF.meas - DF["mean"]; DF["fold"] = DF.SID.map(dict(zip(A.SID, g))); DF.to_csv(O + "difference_pairs.csv", index=False)
def dstats(D):
    ins = np.zeros(len(D), bool)
    for k in range(5):
        tr = D.fold.values != k; te_ = D.fold.values == k; q10, q90 = np.quantile(D.res.values[tr], [.1, .9]); ins[te_] = (D.res.values[te_] >= q10) & (D.res.values[te_] <= q90)
    blo, bhi = paper_boot(ins, D.SID.values)
    return dict(pairs=len(D), papers=int(D.SID.nunique()), covered=int(ins.sum()), raw_coverage=float(((D.meas >= D.lo) & (D.meas <= D.hi)).mean()), calibrated_coverage=float(ins.mean()),
                cal_lo95=blo, cal_hi95=bhi, q10=float(D.res.quantile(.1)), q90=float(D.res.quantile(.9)), rho=float(spearmanr(D.meas, D["mean"])[0]),
                sign_agree=float((np.sign(D.meas) == np.sign(D["mean"])).mean()))
dcov = dstats(DF[DF["T"] >= 850].reset_index(drop=True)); dcov["temperatures"] = "850-900 K"; dcov["pooled_800_900"] = dstats(DF)
json.dump(dcov, open(O + "difference_coverage.json", "w"), indent=1); print("differences:", dcov)
res_typ = (Y["ZT"] - mean)                           # last 'mean' is kappa; recompute ZT residuals below
json.dump(dict(review_residuals=[float(v) for v in RESrev]), open(O + "review_residuals.json", "w"))
# ---------------- temperature-dependent and grouped SHAP (extended model trained on all records)
mdl = mk(0).fit(X, Y["ZT"]); names = ELS + ["T", "best-sample flag", "phase fraction"] + ["phase " + c for c in CL]
GROUPS = {"donors (Sb, Bi, I)": ["Sb", "Bi", "I"], "band convergers (Mn, Cd, Hg, Mg, Ca)": ["Mn", "Cd", "Hg", "Mg", "Ca"], "resonant (In)": ["In"], "Ag, Cu": ["Ag", "Cu"],
          "Ge, Pb": ["Ge", "Pb"], "Sn/Te stoichiometry": ["Sn", "Te"], "second phase": ["phase fraction"] + ["phase " + c for c in CL]}
sh = []; gsh = []
for T in TG:
    m = ev & (Tv == T)
    if m.sum() < 10: continue
    Xt = X[m].copy(); C = mdl.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
    for e_ in ["Mn", "Sb", "Bi", "In", "Cd", "Ag", "Cu", "Zn", "Ge", "Mg"]:
        j = ELS.index(e_); pres = Xt[:, j] > 0
        if pres.sum() >= 5: sh.append(dict(T=T, element=e_, shap=C[pres, j].mean(), n=int(pres.sum())))
    for gname, mem in GROUPS.items():
        idx = [names.index(x) for x in mem if x in names]; gsh.append(dict(T=T, group=gname, mean_abs=np.mean(np.abs(C[:, idx].sum(1))), mean=np.mean(C[:, idx].sum(1))))
pd.DataFrame(sh).to_csv(O + "shap_vs_T.csv", index=False); pd.DataFrame(gsh).to_csv(O + "shap_grouped_vs_T.csv", index=False)
print(pd.DataFrame(sh).pivot(index="element", columns="T", values="shap").round(3).to_string()); print(pd.DataFrame(gsh).pivot(index="group", columns="T", values="mean_abs").round(3).to_string())
# correlation of dopant fractions among doped samples
dd = A[ev].drop_duplicates("sample_id"); Ed = [e for e in ELS if e not in ("Sn", "Te") and (dd.ex.map(lambda d: e in d)).sum() >= 10]
Mx = pd.DataFrame([[d.get(e, 0) for e in Ed] for d in dd.ex], columns=Ed); cor = Mx.corr(method="spearman")
cm = cor.abs().where(~np.eye(len(Ed), dtype=bool)); a, b = cm.stack().idxmax()          # largest |rho| between two dopant fractions
pd.DataFrame([dict(max_abs_rho=cm.loc[a, b], pair=str((b, a)))]).to_csv(O + "fraction_correlations.csv", index=False)
print("largest |rho| between dopant fractions:", round(cm.loc[a, b], 3), (b, a))
