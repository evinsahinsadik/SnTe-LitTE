"""Laboratory (paper) offsets across five host families, and where they sit: Fermi level (eta) or quality factor (B).
For each family (300-600 K Starrydata2 records with S, sigma, kappa): paper-grouped 5-fold XGBoost on element fractions + T (3 group orders),
residual variance at each temperature split into between-paper and within-paper parts (one-way random-effects ANOVA),
and R2 after a leave-one-out paper offset (mean residual of the other samples of the same paper at the same temperature)."""
import json, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import r2_score
O = "paper/results/v10/"
# SPB helpers (re-implemented here to avoid re-running s17)
from scipy.integrate import quad
kB, e, me, h = 1.380649e-23, 1.602176634e-19, 9.1093837e-31, 6.62607015e-34; KE = kB / e * 1e6
ETA = np.linspace(-12, 60, 4321)
def Fj(j, eta): return quad(lambda x: x ** j / (1 + np.exp(np.clip(x - eta, -700, 700))), 0, max(60, eta + 60), limit=200)[0]
F0 = np.log1p(np.exp(ETA)); F1 = np.array([Fj(1, x) for x in ETA]); F2 = np.array([Fj(2, x) for x in ETA])
s_tab = 2 * F1 / F0 - ETA; l_tab = (3 * F0 * F2 - 4 * F1 ** 2) / F0 ** 2
def spb(S, sig_Scm, kap, T):
    eta = np.interp(-np.abs(S) / KE, -s_tab, ETA); f0 = np.log1p(np.exp(eta)); sig = sig_Scm * 100
    sE0 = sig / f0; L = np.interp(eta, ETA, l_tab) * (KE * 1e-6) ** 2; kL = kap - L * sig * T
    muw = sE0 / (8 * np.pi * e * (2 * me * kB * T) ** 1.5 / (3 * h ** 3)) * 1e4
    B = (KE * 1e-6) ** 2 * sE0 * T / kL
    return eta, muw, kL, B
t = pd.read_pickle("work/starry_tab.pkl")[["SID", "sample_id", "T", "S_uVK", "sigma_Scm", "kappa"]]
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
def icc(r, g):
    df = pd.DataFrame(dict(r=r, g=g)); k = df.groupby("g").r.agg(["mean", "count", "var"]); k = k[k["count"] >= 2]
    df = df[df.g.isin(k.index)]; a = len(k); N = len(df); gm = df.r.mean()
    msb = (k["count"] * (k["mean"] - gm) ** 2).sum() / (a - 1); msw = (k["count"] - 1).mul(k["var"]).sum() / (N - a)
    n0 = (N - (k["count"] ** 2).sum() / N) / (a - 1); sb = max((msb - msw) / n0, 0)
    return sb / (sb + msw)
rows = []; TT = [300, 400, 500, 600]
for fam in ["SnTe", "PbTe", "GeTe", "Bi2Te3", "CoSb3"]:
    R = f"paper/results/families/{fam}/"; d = pd.read_pickle(R + "feats.pkl"); fn = json.load(open(R + "feature_names.json"))
    d = d.merge(t, on=["SID", "sample_id", "T"], how="left")
    d = d[d[["S_uVK", "sigma_Scm", "kappa"]].notna().all(1) & (d.sigma_Scm > 0) & (d.kappa > 0)].reset_index(drop=True)
    d["eta"], d["mu_w"], d["kappa_L"], d["B"] = spb(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, d["T"].values.astype(float))
    d = d[d.kappa_L > 0.1].reset_index(drop=True)
    d["absS"] = d.S_uVK.abs(); d["logsig"] = np.log10(d.sigma_Scm); d["logB"] = np.log10(d.B); d["logmuw"] = np.log10(d.mu_w); d["logkL"] = np.log10(d.kappa_L)
    d["ZTc"] = (d.S_uVK * 1e-6) ** 2 * d.sigma_Scm * 100 * d["T"] / d.kappa
    X = d[fn["elem"] + ["T"]].values; pid = d.SID.unique(); Tv = d["T"].values
    for tgt in ["ZTc", "absS", "logsig", "kappa", "eta", "logB", "logmuw", "logkL"]:
        y = d[tgt].values; P = np.zeros(len(d))
        for rep in range(3):
            g = d.SID.map(dict(zip(pid, np.random.default_rng(rep).permutation(len(pid)) % 5))).values; q = np.zeros(len(d))
            for k in range(5):
                te = g == k; q[te] = mk(rep).fit(X[~te], y[~te]).predict(X[te])
            P += q / 3
        res = y - P
        for T in TT:
            m = Tv == T; dd = d[m].copy(); dd["res"] = res[m]; dd["y"] = y[m]; dd["p"] = P[m]
            cnt = dd.groupby("SID").res.transform("count"); sm = dd.groupby("SID").res.transform("sum")
            dd["off"] = np.where(cnt >= 2, (sm - dd.res) / (cnt - 1).clip(lower=1), np.nan)
            sub = dd[dd.off.notna()]
            rows.append(dict(family=fam, target=tgt, T=T, records=len(dd), papers=dd.SID.nunique(), R2_group=r2_score(dd.y, dd.p),
                             R2_sub=r2_score(sub.y, sub.p), R2_offset=r2_score(sub.y, sub.p + sub.off), icc_resid=icc(dd.res.values, dd.SID.values), icc_raw=icc(dd.y.values, dd.SID.values),
                             n_sub=len(sub)))
    print(fam, "done", len(d), "records", d.SID.nunique(), "papers", flush=True)
V = pd.DataFrame(rows); V.to_csv(O + "lab_variance_by_T.csv", index=False)
M = V.groupby(["family", "target"]).mean(numeric_only=True).reset_index()
M["share_comp"] = M.R2_group.clip(lower=0); M["share_lab"] = (1 - M.share_comp) * M.icc_resid; M["share_within"] = 1 - M.share_comp - M.share_lab
M.to_csv(O + "lab_variance.csv", index=False)
pd.set_option("display.width", 250)
print(M[["family", "target", "papers", "records", "R2_group", "R2_sub", "R2_offset", "icc_resid", "icc_raw", "share_comp", "share_lab", "share_within"]].round(2).to_string(index=False))
