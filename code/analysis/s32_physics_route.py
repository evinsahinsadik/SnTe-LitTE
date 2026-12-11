"""Direct ZT vs ZT derived from S, sigma, kappa vs physics route ZT = f(eta_hat, B_hat), all doped records, paper- and
laboratory-grouped (last author), 20 fold assignments; predictability of eta and log B (within-T R2 and Spearman)."""
import json, sys, numpy as np, pandas as pd
src = open("paper/code/s31_lab_physics.py").read(); exec(src.split("# ======================================================================= 2.")[0])
exec("TG = {}\n" + src.split("# ======================================================================= 2.")[1].split("rows = []")[0].split("TG = ")[1].split("\n", 1)[1])
eta, muw, kL, Bq, _ = rc.spb(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, Tv.astype(float)); okB = np.isfinite(Bq); logB = np.log(np.where(okB, Bq, np.nan))
def zt(e, B):
    s = np.interp(e, rc.ETA, rc._s); l = np.interp(e, rc.ETA, rc._l); f0 = np.interp(e, rc.ETA, rc._F0); return s ** 2 * f0 * B / (1 + l * f0 * B)
def mets(y, p, mask):
    r2, rho, mae, w = [], [], [], []
    for T in TS:
        mm = mask & (Tv == T) & np.isfinite(p) & np.isfinite(y)
        if mm.sum() > 10: r2.append(r2_score(y[mm], p[mm])); rho.append(spearmanr(y[mm], p[mm])[0]); mae.append(np.mean(np.abs(p[mm] - y[mm]))); w.append(np.mean(np.abs(p[mm] - y[mm]) <= 0.1))
    return dict(R2_perT=np.mean(r2), rho_perT=np.mean(rho), MAE=np.mean(mae), within01=np.mean(w))
schemes = {"paper": {s: s for s in sids}, "laboratory (last author)": last}
rows = []
for sn, km in schemes.items():
    for rep in range(20):
        F = folds_by(km, rep); P = {k: np.full(len(d), np.nan) for k in ["ZT", "S", "ls", "k", "eta", "lB"]}
        for tr, te in F:
            P["ZT"][te] = mk(rep).fit(X[tr], d.ZT.values[tr]).predict(X[te]); P["S"][te] = mk(rep).fit(X[tr], d.S_uVK.values[tr]).predict(X[te])
            P["ls"][te] = mk(rep).fit(X[tr], d.logsig.values[tr]).predict(X[te]); P["k"][te] = mk(rep).fit(X[tr], d.kappa.values[tr]).predict(X[te])
            P["eta"][te] = mk(rep).fit(X[tr & okB], eta[tr & okB]).predict(X[te]); P["lB"][te] = mk(rep).fit(X[tr & okB], logB[tr & okB]).predict(X[te])
        der = (P["S"] * 1e-6) ** 2 * 10 ** P["ls"] * 100 * Tv / P["k"]; phy = zt(P["eta"], np.exp(P["lB"]))
        for name, p in [("direct ZT", P["ZT"]), ("ZT from S, sigma, kappa", der), ("physics route f(eta, B)", phy)]:
            rows.append(dict(scheme=sn, rep=rep, quantity=name, **mets(d.ZT.values, p, dop)))
        rows.append(dict(scheme=sn, rep=rep, quantity="eta", **mets(eta, P["eta"], dop & okB))); rows.append(dict(scheme=sn, rep=rep, quantity="log B", **mets(logB, P["lB"], dop & okB)))
    print(sn, "done", flush=True)
R_ = pd.DataFrame(rows); R_.to_csv(O + "physics_route_reps.csv", index=False)
S_ = R_.groupby(["scheme", "quantity"])[["R2_perT", "rho_perT", "MAE", "within01"]].agg(["mean", "std"]).round(3); S_.to_csv(O + "physics_route.csv"); print(S_.to_string())
# paired comparison physics vs direct over the 20 assignments
for sn in schemes:
    a = R_[(R_.scheme == sn) & (R_.quantity == "physics route f(eta, B)")].R2_perT.values; b = R_[(R_.scheme == sn) & (R_.quantity == "direct ZT")].R2_perT.values
    from scipy.stats import wilcoxon; print(sn, "physics - direct within-T R2: mean %.3f, better in %d/20, Wilcoxon p = %.2g" % ((a - b).mean(), (a > b).sum(), wilcoxon(a, b)[1]))
