"""Physics route ZT = f(eta_hat, B_hat) against direct XGBoost for SnTe (core, 300-800 K) and the GeTe, PbTe, Bi2Te3 and CoSb3
datasets (300-600 K); paper- and laboratory-grouped (last author), 20 fold assignments each.
Outputs per dataset: out-of-fold predictions (npz), metrics per assignment, an ablation (oracle eta or oracle B, eta or B held at the
training mean of its temperature) and cluster-bootstrap 95% intervals (papers or laboratories resampled) for physics - direct.
Run from the workspace root (see RUN_ORDER.md):  python paper/code/s34_physics_general.py SnTe800 GeTe PbTe Bi2Te3 CoSb3"""
import json, sys, os, time, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import r2_score
from scipy.stats import spearmanr, wilcoxon
sys.path.insert(0, "paper/code"); import r0_common as rc
O = "paper/results/v21/"; os.makedirs(O, exist_ok=True)
NREP = 20; NBOOT = 2000
ST = pd.read_pickle("work/starry_tab.pkl")[["SID", "sample_id", "T", "S_uVK", "sigma_Scm", "kappa"]]
PA = pd.read_csv("data/sd/ThermoelectricMaterials_papers.csv.gz"); PA["SID"] = PA.SID.astype(str)
def names(a):
    try: L = json.loads(a)
    except Exception: return []
    out = []
    for x in L:
        fam = str(x.get("family", "")).strip().lower(); giv = str(x.get("given", "")).strip().lower()
        if fam: out.append(fam + "_" + (giv[:1] if giv else ""))
    return out
AU = dict(zip(PA.SID, PA.author.map(names)))
def mk(seed=0): return xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=seed)
def zt(e, B):
    s = np.interp(e, rc.ETA, rc._s); l = np.interp(e, rc.ETA, rc._l); f0 = np.interp(e, rc.ETA, rc._F0); return s ** 2 * f0 * B / (1 + l * f0 * B)
def load(fam):
    R = f"paper/results/families/{fam}/"; d = pd.read_pickle(R + "feats.pkl"); fn = json.load(open(R + "feature_names.json"))
    if fam == "SnTe800":
        m51 = d.SID.astype(str) == "51254"; d.loc[m51, "frac_Ge"] += d.loc[m51, "frac_Gd"]; d.loc[m51, "frac_Gd"] = 0.0
    d = d.merge(ST, on=["SID", "sample_id", "T"], how="left"); d["logsig"] = np.log10(d.sigma_Scm.where(d.sigma_Scm > 0))
    d = d[d[["S_uVK", "logsig", "kappa", "ZT"]].notna().all(1)].reset_index(drop=True); d["SID"] = d.SID.astype(str)
    return d, list(fn["elem"])
def folds_by(d, keymap, rep):
    u = np.array(sorted(set(keymap.values()))); mp = dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5))
    g = d.SID.map(lambda s: mp[keymap[s]]).values; return [(g != k, g == k) for k in range(5)]
def withinT(y, p, Tv, mask, TS):
    r2, rho, mae = [], [], []
    for T in TS:
        mm = mask & (Tv == T) & np.isfinite(p) & np.isfinite(y)
        if mm.sum() > 10: r2.append(r2_score(y[mm], p[mm])); rho.append(spearmanr(y[mm], p[mm])[0]); mae.append(np.mean(np.abs(p[mm] - y[mm])))
    return (np.mean(r2), np.mean(rho), np.mean(mae)) if r2 else (np.nan, np.nan, np.nan)
def run(fam):
    t0 = time.time(); d, EL = load(fam); X = d[EL + ["T"]].values; Tv = d["T"].values; TS = sorted(np.unique(Tv)); dop = d.n_extra.values > 0
    eta, muw, kL, Bq, _ = rc.spb(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, Tv.astype(float)); okB = np.isfinite(Bq); logB = np.log(np.where(okB, Bq, np.nan))
    sids = sorted(d.SID.unique()); last = {s: (AU[s][-1] if AU.get(s) else s) for s in sids}
    info = dict(dataset=fam, records=len(d), papers=len(sids), laboratories=len(set(last.values())), doped_share=float(dop.mean()), validB_share=float(okB.mean()),
                p_type_share=float((d.S_uVK.values > 0).mean()), T=[int(t) for t in TS])
    print(info, flush=True)
    schemes = {"paper": {s: s for s in sids}, "laboratory": last}; PR = {}
    for sn, km in schemes.items():
        for rep in range(NREP):
            P = {k: np.full(len(d), np.nan) for k in ["ZT", "eta", "lB", "eta_bar", "lB_bar"]}
            for tr, te in folds_by(d, km, rep):
                P["ZT"][te] = mk(rep).fit(X[tr], d.ZT.values[tr]).predict(X[te])
                P["eta"][te] = mk(rep).fit(X[tr & okB], eta[tr & okB]).predict(X[te]); P["lB"][te] = mk(rep).fit(X[tr & okB], logB[tr & okB]).predict(X[te])
                for T in TS:
                    mT = te & (Tv == T); mtr = tr & okB & (Tv == T)
                    P["eta_bar"][mT] = eta[mtr].mean(); P["lB_bar"][mT] = logB[mtr].mean()
            PR[(sn, rep)] = P
        print(fam, sn, "fitted %.0f s" % (time.time() - t0), flush=True)
    np.savez_compressed(O + f"oof_{fam}.npz", **{f"{sn}|{rep}|{k}": v for (sn, rep), P in PR.items() for k, v in P.items()},
                        ZT=d.ZT.values, eta=eta, logB=logB, T=Tv, dop=dop, okB=okB, SID=d.SID.values.astype(str))
    # ---- metrics per assignment, main comparison (doped records, as in s32) and ablation (doped records with a valid B)
    rows = []; y = d.ZT.values; mA = dop & okB
    for (sn, rep), P in PR.items():
        var = {"direct": P["ZT"], "physics": zt(P["eta"], np.exp(P["lB"])),
               "eta oracle, B predicted": zt(eta, np.exp(P["lB"])), "eta predicted, B oracle": zt(P["eta"], Bq),
               "eta predicted, B at T-mean": zt(P["eta"], np.exp(P["lB_bar"])), "eta at T-mean, B predicted": zt(P["eta_bar"], np.exp(P["lB"])),
               "eta and B at T-mean": zt(P["eta_bar"], np.exp(P["lB_bar"]))}
        for k in ["direct", "physics"]:
            r2, rho, mae = withinT(y, var[k], Tv, dop, TS); rows.append(dict(dataset=fam, scheme=sn, rep=rep, set="doped", quantity=k, R2=r2, rho=rho, MAE=mae))
        for k, p in var.items():
            r2, rho, mae = withinT(y, p, Tv, mA, TS); rows.append(dict(dataset=fam, scheme=sn, rep=rep, set="doped, valid B", quantity=k, R2=r2, rho=rho, MAE=mae))
        for k, yy, pp in [("eta", eta, P["eta"]), ("log B", logB, P["lB"])]:
            r2, rho, mae = withinT(yy, pp, Tv, mA, TS); rows.append(dict(dataset=fam, scheme=sn, rep=rep, set="doped, valid B", quantity=k, R2=r2, rho=rho, MAE=mae))
    M = pd.DataFrame(rows); M.to_csv(O + f"metrics_reps_{fam}.csv", index=False)
    # ---- cluster bootstrap of physics - direct (within-T R2 and MAE), random assignment per resample
    rng = np.random.default_rng(7); boot = []
    for sn, km in schemes.items():
        cl = d.SID.map(km).values; U = np.unique(cl); IX = {u: np.where(cl == u)[0] for u in U}
        for b in range(NBOOT):
            rep = int(rng.integers(NREP)); P = PR[(sn, rep)]; ix = np.concatenate([IX[u] for u in rng.choice(U, len(U), replace=True)])
            pd_, pp_ = P["ZT"][ix], zt(P["eta"][ix], np.exp(P["lB"][ix])); yy, tt, mm = y[ix], Tv[ix], dop[ix]
            a = withinT(yy, pp_, tt, mm, TS); c = withinT(yy, pd_, tt, mm, TS); boot.append(dict(dataset=fam, scheme=sn, dR2=a[0] - c[0], drho=a[1] - c[1], dMAE=a[2] - c[2]))
    Bt = pd.DataFrame(boot); Bt.to_csv(O + f"boot_{fam}.csv", index=False)
    S = []
    for sn in schemes:
        g = M[(M.scheme == sn)]; gd = g[g.set == "doped"]; a = gd[gd.quantity == "physics"].R2.values; c = gd[gd.quantity == "direct"].R2.values
        bb = Bt[Bt.scheme == sn]; e_ = g[(g.quantity == "eta")]; b_ = g[(g.quantity == "log B")]
        S.append(dict(dataset=fam, scheme=sn, R2_direct=c.mean(), R2_physics=a.mean(), dR2=(a - c).mean(), dR2_lo=bb.dR2.quantile(.025), dR2_hi=bb.dR2.quantile(.975),
                      better=int((a > c).sum()), n=len(a), p_wilcoxon=wilcoxon(a, c)[1] if (a != c).any() else np.nan,
                      MAE_direct=gd[gd.quantity == "direct"].MAE.mean(), MAE_physics=gd[gd.quantity == "physics"].MAE.mean(), dMAE_lo=bb.dMAE.quantile(.025), dMAE_hi=bb.dMAE.quantile(.975),
                      rho_direct=gd[gd.quantity == "direct"].rho.mean(), rho_physics=gd[gd.quantity == "physics"].rho.mean(),
                      eta_R2=e_.R2.mean(), eta_rho=e_.rho.mean(), logB_R2=b_.R2.mean(), logB_rho=b_.rho.mean(), **{k: v for k, v in info.items() if k not in ("dataset", "T")}))
    S = pd.DataFrame(S); print(S.round(3).T.to_string(), flush=True)
    AB = M[M.set == "doped, valid B"].groupby(["scheme", "quantity"])[["R2", "rho", "MAE"]].mean().round(3); print(AB.to_string(), flush=True)
    AB.reset_index().assign(dataset=fam).to_csv(O + f"ablation_{fam}.csv", index=False); S.to_csv(O + f"summary_{fam}.csv", index=False)
    json.dump(info, open(O + f"info_{fam}.json", "w"), indent=1); print(fam, "done %.0f s" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    for fam in sys.argv[1:]: run(fam)
