"""SnTe: how dopants change Seebeck coefficient (S), electrical conductivity (sigma), thermal conductivity (kappa) and ZT.
1) same-paper relative changes vs. pristine SnTe of the same paper (600 K)
2) property models (XGBoost, element fractions + T) under random / paper / dopant splits
3) dose-response curves Sn(1-x)M(x)Te at 600 K with paper-bootstrap uncertainty; recommended x per dopant
4) leave-one-element-out check of the curves (does the model get the dopant's effect without having seen it?)
Writes paper/results/snte800/*"""
import os
TD = int(os.environ.get("TD", "600")); SUF = f"_{TD}"
import json, os, warnings, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
R = "paper/results/families/SnTe800/"; O = "paper/results/snte800/"; os.makedirs(O, exist_ok=True)
import sys; sys.path.insert(0, "paper/code"); from m0_corrections import fix_gd
d = fix_gd(pd.read_pickle(R + "feats.pkl")); fn = json.load(open(R + "feature_names.json"))   # Gd -> Ge in SID 51254
t = pd.read_pickle("work/starry_tab.pkl")[["SID", "sample_id", "T", "S_uVK", "sigma_Scm", "kappa"]]
d = d.merge(t, on=["SID", "sample_id", "T"], how="left")
d["logsig"] = np.log10(d.sigma_Scm.where(d.sigma_Scm > 0))
TARGETS = {"S": "S_uVK", "log sigma": "logsig", "kappa": "kappa", "ZT": "ZT"}
X_COLS = fn["elem"] + ["T"]; TS = [300, 400, 500, 600, 700, 800]
mk = lambda seed=0: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                                     min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=seed)
full = d[["S_uVK", "logsig", "kappa", "ZT"]].notna().all(1).values
print("rows with all four properties:", full.sum(), "papers:", d[full].SID.nunique())
zt_from = lambda S, ls, k, T: (S * 1e-6) ** 2 * (10 ** ls * 100) * T / k

# ---------- 1) same-paper relative changes (600 K, single-dopant samples)
m6 = d[(d["T"] == TD) & full].copy()
m6["x"] = [2 * r["frac_" + r.main_dop] if r.main_dop != "none" and "frac_" + r.main_dop in m6 else 0.0 for _, r in m6.iterrows()]
rows = []
for sid, g in m6.groupby("SID"):
    pr = g[g.main_dop == "none"]
    if len(pr) == 0: continue
    r0 = pr[["S_uVK", "sigma_Scm", "kappa", "ZT"]].median()  # median of the paper's pristine samples
    for _, r in g[(g.main_dop != "none") & (g.n_extra == 1)].iterrows():
        rows.append(dict(el=r.main_dop, SID=sid, x=r.x, dS=r.S_uVK / r0.S_uVK - 1, dsig=r.sigma_Scm / r0.sigma_Scm - 1,
                         dk=r.kappa / r0.kappa - 1, dPF=(r.S_uVK ** 2 * r.sigma_Scm) / (r0.S_uVK ** 2 * r0.sigma_Scm) - 1, dZT=r.ZT / r0.ZT - 1))
c = pd.DataFrame(rows); c.to_csv(O + f"same_paper_changes{SUF}.csv", index=False)
s = c.groupby("el").agg(papers=("SID", "nunique"), samples=("x", "size"), x_min=("x", "min"), x_max=("x", "max"),
                        dS=("dS", "median"), dsig=("dsig", "median"), dk=("dk", "median"), dPF=("dPF", "median"), dZT=("dZT", "median"),
                        frac_sig_down=("dsig", lambda v: (v < 0).mean()), frac_S_up=("dS", lambda v: (v > 0).mean()),
                        frac_k_down=("dk", lambda v: (v < 0).mean())).sort_values("papers", ascending=False)
s.to_csv(O + f"same_paper_summary{SUF}.csv"); print(s.round(2).to_string())
print("all single-doped pairs:", len(c), "sigma down:", (c.dsig < 0).mean().round(2), "S up:", (c.dS > 0).mean().round(2),
      "kappa down:", (c.dk < 0).mean().round(2), "S up AND sigma up:", ((c.dS > 0) & (c.dsig > 0)).mean().round(2))

# ---------- 2) property models under three splits
def splits(name, idx):
    sub = d.iloc[idx]; X0 = np.zeros((len(idx), 1))
    if name == "random": S_ = KFold(5, shuffle=True, random_state=0).split(X0)
    elif name == "paper": S_ = GroupKFold(5).split(X0, groups=sub.SID)
    else: S_ = GroupKFold(5).split(X0, groups=sub.main_dop)
    return [(idx[a], idx[b]) for a, b in S_]
def perT(y, p, idx):
    r2, sp = [], []
    for T in TS:
        m = (d.n_extra.values[idx] > 0) & (d["T"].values[idx] == T)
        if m.sum() > 10: r2.append(r2_score(y[m], p[m])); sp.append(spearmanr(y[m], p[m])[0])
    return np.mean(r2), np.mean(sp)
idx = np.where(full)[0]; X = d[X_COLS].values; res = []; P = {}
for sp in ["random", "paper", "dopant"]:
    for name, col in TARGETS.items():
        y = d[col].values; p = np.full(len(d), np.nan)
        for tr, te in splits(sp, idx): p[te] = mk().fit(X[tr], y[tr]).predict(X[te])
        r2T, spT = perT(y[idx], p[idx], idx)
        res.append(dict(split=sp, target=name, R2=r2_score(y[idx], p[idx]), MAE=mean_absolute_error(y[idx], p[idx]), R2_perT=r2T, Spearman_perT=spT))
        P[(sp, name)] = p
    # ZT reconstructed from predicted S, sigma, kappa
    pz = zt_from(P[(sp, "S")], P[(sp, "log sigma")], np.clip(P[(sp, "kappa")], 0.2, None), d["T"].values)
    r2T, spT = perT(d.ZT.values[idx], pz[idx], idx)
    res.append(dict(split=sp, target="ZT from S, sigma, kappa", R2=r2_score(d.ZT.values[idx], pz[idx]),
                    MAE=mean_absolute_error(d.ZT.values[idx], pz[idx]), R2_perT=r2T, Spearman_perT=spT))
res = pd.DataFrame(res); res.to_csv(O + "property_models.csv", index=False); print(res.round(3).to_string(index=False))

# ---------- 3) dose-response at 600 K with paper-bootstrap ensemble
DOPS = ["In", "Mn", "Bi", "Sb", "Mg", "Ag", "Zn", "Cu", "Cd", "Ti", "Zr", "Ca", "Ga"]
xs = np.round(np.arange(0, 0.2501, 0.005), 3)
def grid(el, T=TD):
    G = pd.DataFrame(0.0, index=range(len(xs)), columns=X_COLS)
    G["frac_Sn"] = (1 - xs) / 2; G["frac_Te"] = 0.5; G["frac_" + el] = xs / 2; G["T"] = T
    return G.values
papers = d[full].SID.unique(); rng = np.random.default_rng(0); B = 30
curves = {el: {k: [] for k in TARGETS} for el in DOPS}
for b in range(B):
    bs = rng.choice(papers, len(papers), replace=True)
    rows_b = np.concatenate([np.where((d.SID.values == s_) & full)[0] for s_ in bs])
    for name, col in TARGETS.items():
        m = mk(b).fit(X[rows_b], d[col].values[rows_b])
        for el in DOPS: curves[el][name].append(m.predict(grid(el)))
single = d[(d.n_extra == 1) & full].copy(); single["x"] = [2 * r["frac_" + r.main_dop] if "frac_" + r.main_dop in single else np.nan for _, r in single.iterrows()]
obs = single.groupby("main_dop").x.agg(["min", "max"])
cnt = single.groupby("main_dop").SID.nunique()
out, rec = [], []
for el in DOPS:
    A = {k: np.array(v) for k, v in curves[el].items()}
    zt_r = zt_from(A["S"], A["log sigma"], np.clip(A["kappa"], 0.2, None), TD)
    for i, x in enumerate(xs):
        row = dict(el=el, x=x)
        for k in TARGETS: row[k + "_mean"], row[k + "_lo"], row[k + "_hi"] = A[k][:, i].mean(), np.percentile(A[k][:, i], 10), np.percentile(A[k][:, i], 90)
        row["ZTr_mean"], row["ZTr_lo"], row["ZTr_hi"] = zt_r[:, i].mean(), np.percentile(zt_r[:, i], 10), np.percentile(zt_r[:, i], 90)
        out.append(row)
    lo, hi = (obs.loc[el, "min"], obs.loc[el, "max"]) if el in obs.index else (np.nan, np.nan)
    lo_g = np.floor((lo if not np.isnan(lo) else 0.01) / 0.005) * 0.005; hi_g = np.ceil((hi if not np.isnan(hi) else 0.05) / 0.005) * 0.005
    inr = (xs >= lo_g - 1e-9) & (xs <= hi_g + 1e-9) & (xs > 0)
    mz = A["ZT"].mean(0); j = np.where(inr)[0][np.argmax(mz[inr])]
    best_each = xs[np.argmax(A["ZT"][:, inr], axis=1)] if inr.any() else np.array([np.nan])
    rec.append(dict(element=el, papers_single=int(cnt.get(el, 0)), x_obs_min=lo, x_obs_max=hi, x_best=xs[j],
                    x_best_lo=np.percentile(xs[inr][np.argmax(A["ZT"][:, inr], axis=1)], 10), x_best_hi=np.percentile(xs[inr][np.argmax(A["ZT"][:, inr], axis=1)], 90),
                    ZT=mz[j], ZT_lo=np.percentile(A["ZT"][:, j], 10), ZT_hi=np.percentile(A["ZT"][:, j], 90),
                    S=A["S"].mean(0)[j], sigma=10 ** A["log sigma"].mean(0)[j], kappa=A["kappa"].mean(0)[j],
                    ZT_pristine=mz[0], S_pristine=A["S"].mean(0)[0], sigma_pristine=10 ** A["log sigma"].mean(0)[0], kappa_pristine=A["kappa"].mean(0)[0]))
pd.DataFrame(out).to_csv(O + f"dose_response{SUF}.csv", index=False)
rec = pd.DataFrame(rec); rec.to_csv(O + f"recommended{SUF}.csv", index=False); print(rec.round(3).to_string(index=False))

# ---------- 4) leave-one-element-out: does the model get the sign of each property change without seeing the dopant?
lo_rows = []
for el in [e for e in DOPS if cnt.get(e, 0) >= 3]:
    keep = full & ~d["frac_" + el].gt(0).values
    sub = c[c.el == el]
    for name, col in TARGETS.items():
        m = mk().fit(X[keep], d[col].values[keep])
        g = grid(el); pr = m.predict(g)
        # predicted relative change at the median observed x vs predicted pristine
        xm = sub.x.median(); i = int(np.argmin(np.abs(xs - xm)))
        if name == "log sigma": pchg = 10 ** (pr[i] - pr[0]) - 1; ochg = sub.dsig.median()
        elif name == "S": pchg = pr[i] / pr[0] - 1; ochg = sub.dS.median()
        elif name == "kappa": pchg = pr[i] / pr[0] - 1; ochg = sub.dk.median()
        else: pchg = pr[i] / pr[0] - 1; ochg = sub.dZT.median()
        # same with the dopant included (all data)
        m2 = mk().fit(X[full], d[col].values[full]); pr2 = m2.predict(g)
        ichg = (10 ** (pr2[i] - pr2[0]) - 1) if name == "log sigma" else pr2[i] / pr2[0] - 1
        lo_rows.append(dict(el=el, target=name, x_median=xm, observed=ochg, seen=ichg, unseen=pchg))
lo = pd.DataFrame(lo_rows); lo.to_csv(O + f"loeo_direction{SUF}.csv", index=False)
print(lo.round(2).to_string(index=False))
for k in ["seen", "unseen"]:
    agree = (np.sign(lo[k]) == np.sign(lo.observed)).mean()
    sp = spearmanr(lo[k], lo.observed)[0]
    print(k, "sign agreement", round(agree, 2), "spearman", round(sp, 2))
