"""(1) laboratory-grouped validation with laboratories built from Starrydata2 author lists;
(2) physics-guided, laboratory-adaptive prediction: eta and log B models + single-band transport, ZT = f(eta, B),
calibrated with 0-3 samples of the new paper, against direct XGBoost with additive or multiplicative offsets."""
import json, sys, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import r2_score
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, "paper/code"); import r0_common as rc
O = "paper/results/v20/"; import os; os.makedirs(O, exist_ok=True)
R = "paper/results/families/SnTe800/"; d = pd.read_pickle(R + "feats.pkl"); fn = json.load(open(R + "feature_names.json"))
m51 = d.SID.astype(str) == "51254"; d.loc[m51, "frac_Ge"] += d.loc[m51, "frac_Gd"]; d.loc[m51, "frac_Gd"] = 0.0
t = pd.read_pickle("work/starry_tab.pkl")[["SID", "sample_id", "T", "S_uVK", "sigma_Scm", "kappa"]]
d = d.merge(t, on=["SID", "sample_id", "T"], how="left"); d["logsig"] = np.log10(d.sigma_Scm.where(d.sigma_Scm > 0))
d = d[d[["S_uVK", "logsig", "kappa", "ZT"]].notna().all(1)].reset_index(drop=True); d["SID"] = d.SID.astype(str)
EL = list(fn["elem"]); X = d[EL + ["T"]].values; Tv = d["T"].values; dop = (d.n_extra.values > 0); TS = [300, 400, 500, 600, 700, 800]
def mk(seed=0): return xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=seed)
def perT(y, p, mask):
    r2, mae = [], []
    for T in TS:
        mm = mask & (Tv == T) & np.isfinite(p)
        if mm.sum() > 10: r2.append(r2_score(y[mm], p[mm])); mae.append(np.mean(np.abs(p[mm] - y[mm])))
    return np.mean(r2), np.mean(mae)
print("core rows", len(d), "papers", d.SID.nunique())
# ======================================================================= 1. laboratories from author lists
P = pd.read_csv("data/sd/ThermoelectricMaterials_papers.csv.gz"); P["SID"] = P.SID.astype(str); P = P[P.SID.isin(d.SID.unique())]
def names(a):
    try: L = json.loads(a)
    except Exception: return []
    out = []
    for x in L:
        fam = str(x.get("family", "")).strip().lower(); giv = str(x.get("given", "")).strip().lower()
        if fam: out.append(fam + "_" + (giv[:1] if giv else ""))
    return out
P["names"] = P.author.map(names); AU = dict(zip(P.SID, P.names))
sids = sorted(d.SID.unique()); print("papers with author lists:", sum(len(AU.get(s, [])) > 0 for s in sids), "of", len(sids))
par = {s: s for s in sids}
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for i, a in enumerate(sids):
    for b in sids[i + 1:]:
        if len(set(AU.get(a, [])) & set(AU.get(b, []))) >= 2: par[find(a)] = find(b)
lab2 = {s: find(s) for s in sids}
last = {s: (AU[s][-1] if AU.get(s) else s) for s in sids}
grp = {}
for name, lab in [("shared authors (>= 2)", lab2), ("last author", last)]:
    sz = pd.Series(lab).value_counts(); grp[name] = lab
    print(f"{name}: {sz.size} laboratories for {len(sids)} papers; largest {sz.iloc[0]} papers; labs with >1 paper {int((sz > 1).sum())}")
# ======================================================================= 2. laboratory-grouped validation (four properties)
TG = {"S": "S_uVK", "log sigma": "logsig", "kappa": "kappa", "ZT": "ZT"}
def folds_by(keymap, rep):
    u = np.array(sorted(set(keymap.values()))); mp = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5))
    g = d.SID.map(lambda s: mp[keymap[s]]).values; return [(g != k, g == k) for k in range(5)]
rows = []
schemes = {"paper": {s: s for s in sids}, **grp}
for sname, keymap in schemes.items():
    for rep in range(20):
        F = folds_by(keymap, rep)
        for tn, col in TG.items():
            y = d[col].values; p = np.full(len(d), np.nan)
            for tr, te in F: p[te] = mk(rep).fit(X[tr], y[tr]).predict(X[te])
            r2, mae = perT(y, p, dop); rows.append(dict(scheme=sname, rep=rep, target=tn, R2_perT=r2, MAE_perT=mae))
LV = pd.DataFrame(rows); LV.to_csv(O + "lab_grouped_reps.csv", index=False)
LS = LV.groupby(["scheme", "target"]).R2_perT.agg(["mean", "std"]).reset_index(); LS.to_csv(O + "lab_grouped.csv", index=False); print(LS.round(3).to_string(index=False))
# do papers of one laboratory share their offset? paper-grouped residuals, doped records
F = folds_by(schemes["paper"], 0); p = np.full(len(d), np.nan)
for tr, te in F: p[te] = mk(0).fit(X[tr], d.ZT.values[tr]).predict(X[te])
res = pd.DataFrame(dict(SID=d.SID, T=Tv, r=d.ZT.values - p))[dop]
off = res.groupby(["SID", "T"]).r.mean().reset_index()
share = {}
for name, lab in grp.items():
    off["lab"] = off.SID.map(lab); a, b = [], []
    for (lb, T), g in off.groupby(["lab", "T"]):
        if g.SID.nunique() < 2: continue
        for _, r_ in g.iterrows(): a.append(r_.r); b.append(g[g.SID != r_.SID].r.mean())
    rr, pv = pearsonr(a, b) if len(a) > 5 else (np.nan, np.nan); share[name] = dict(pairs=len(a), r=rr, p=pv)
print("paper offset vs mean offset of the same laboratory's other papers:", share); json.dump(share, open(O + "lab_offset_sharing.json", "w"), indent=1)
# ======================================================================= 3. physics-guided, laboratory-adaptive prediction
eta, muw, kL, Bq, _ = rc.spb(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, Tv.astype(float))
okB = np.isfinite(Bq); logB = np.log(np.where(okB, Bq, np.nan))
def zt(e, B):
    s = np.interp(e, rc.ETA, rc._s); l = np.interp(e, rc.ETA, rc._l); f0 = np.interp(e, rc.ETA, rc._F0); return s ** 2 * f0 * B / (1 + l * f0 * B)
chk = zt(eta[okB], Bq[okB]); print("identity check: median |zt(eta,B) - ZT| =", np.median(np.abs(chk - d.ZT.values[okB])).round(4), "(reported ZT; S2sT/k consistency within 25%)")
ZTc = (d.S_uVK.values * 1e-6) ** 2 * d.sigma_Scm.values * 100 * Tv / d.kappa.values
print("identity vs recomputed ZT:", np.median(np.abs(chk - ZTc[okB])).round(5))
samp = d.groupby("SID").sample_id.nunique(); EVP = samp[samp >= 5].index; print("papers with >= 5 samples:", len(EVP))
dop_amt = d.groupby("sample_id").others.first().map(lambda o: sum(o.values()) if isinstance(o, dict) else 0.0)
out = []
for scheme in ["paper", "last author"]:
    for rep in range(5):
        F = folds_by(schemes[scheme], 100 + rep); pz = np.full(len(d), np.nan); pe = pz.copy(); pb = pz.copy()
        for tr, te in F:
            pz[te] = mk(rep).fit(X[tr], d.ZT.values[tr]).predict(X[te])
            pe[te] = mk(rep).fit(X[tr & okB], eta[tr & okB]).predict(X[te])
            pb[te] = mk(rep).fit(X[tr & okB], logB[tr & okB]).predict(X[te])
        pg0 = zt(pe, np.exp(pb))
        for draw in range(10):
            rng = np.random.default_rng(1000 * rep + draw)
            P_ = {k: np.full(len(d), np.nan) for k in ["direct", "direct+add", "direct+mult", "physics", "physics+B", "physics+eta+B"]}
            evmask = np.zeros(len(d), bool); kk = {}
            for kcal in [0, 1, 2, 3]:
                for k_ in P_: P_[k_] = np.full(len(d), np.nan)
                evmask[:] = False
                for sid in EVP:
                    ix = np.where(d.SID.values == sid)[0]; smp = sorted(d.sample_id.values[ix].tolist()); smp = sorted(set(smp))
                    cal3 = list(np.random.default_rng(1000 * rep + draw + int(sid) % 997).choice(smp, 3, replace=False)); cal = cal3[:kcal]
                    ev = ix[~np.isin(d.sample_id.values[ix], cal3) & dop[ix]]; ci = ix[np.isin(d.sample_id.values[ix], cal)]
                    if len(ev) == 0: continue
                    evmask[ev] = True
                    for j in ev:
                        T = Tv[j]; cT = ci[Tv[ci] == T] if (Tv[ci] == T).any() else ci
                        P_["direct"][j] = pz[j]; P_["physics"][j] = pg0[j]
                        if len(cT):
                            P_["direct+add"][j] = pz[j] + np.mean(d.ZT.values[cT] - pz[cT])
                            mlt = np.mean(np.log(np.clip(d.ZT.values[cT], 1e-3, None)) - np.log(np.clip(pz[cT], 1e-3, None))); P_["direct+mult"][j] = pz[j] * np.exp(mlt)
                            cB = cT[okB[cT]]
                            dB = np.mean(logB[cB] - pb[cB]) if len(cB) else 0.0; de = np.mean(eta[cB] - pe[cB]) if len(cB) else 0.0
                            P_["physics+B"][j] = zt(pe[j], np.exp(pb[j] + dB)); P_["physics+eta+B"][j] = zt(pe[j] + de, np.exp(pb[j] + dB))
                        else:
                            for k_ in ["direct+add", "direct+mult"]: P_[k_][j] = pz[j]
                            for k_ in ["physics+B", "physics+eta+B"]: P_[k_][j] = pg0[j]
                for k_, pp in P_.items():
                    if kcal == 0 and k_ not in ("direct", "physics"): continue
                    r2, mae = perT(d.ZT.values, pp, evmask); out.append(dict(scheme=scheme, rep=rep, draw=draw, k=kcal, method=k_, R2_perT=r2, MAE=mae))
        print(scheme, rep, "done", flush=True)
PG = pd.DataFrame(out); PG.to_csv(O + "physics_adaptive_reps.csv", index=False)
S = PG.groupby(["scheme", "method", "k"])[["R2_perT", "MAE"]].agg(["mean", "std"]).round(3); S.to_csv(O + "physics_adaptive.csv"); print(S.to_string())
# how well are eta and log B predicted for a new paper (paper-grouped, all records with valid B)?
F = folds_by(schemes["paper"], 0); pe = np.full(len(d), np.nan); pb = pe.copy()
for tr, te in F:
    pe[te] = mk(0).fit(X[tr & okB], eta[tr & okB]).predict(X[te]); pb[te] = mk(0).fit(X[tr & okB], logB[tr & okB]).predict(X[te])
m = okB & dop
ep = dict(eta_R2_perT=perT(eta, pe, m)[0], logB_R2_perT=perT(logB, pb, m)[0], eta_R2=r2_score(eta[m], pe[m]), logB_R2=r2_score(logB[m], pb[m]))
print("eta / logB predictability (paper-grouped):", {k: round(v, 3) for k, v in ep.items()}); json.dump(ep, open(O + "eta_logB_predictability.json", "w"), indent=1)
