"""Cluster-bootstrap intervals (papers or laboratories resampled, random fold assignment per resample) for
(i) the oracle difference R2(eta from measurements, B predicted) - R2(eta predicted, B from measurements), which tells which quantity
limits blind prediction, and (ii) rho_eta, rho_B and rho_eta - rho_B (transfer of the two orderings); joint (rho_eta, rho_B) draws
are kept for the transferability map. Uses the out-of-fold predictions of s34; no model is refitted."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "paper/code")
from s34_physics_general import load, zt, withinT, O, NREP, AU
NB = 2000; rows, draws = [], []
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, _ = load(fam); Z = np.load(O + f"oof_{fam}.npz", allow_pickle=True); Tv = d["T"].values; y = d.ZT.values
    eta, logB = Z["eta"], Z["logB"]; m = Z["dop"] & Z["okB"]; Bq = np.exp(np.where(m, logB, 0.0)); TS = sorted(np.unique(Tv[m]))
    sids = sorted(d.SID.unique()); keys = {"paper": {s: s for s in sids}, "laboratory": {s: (AU[s][-1] if AU.get(s) else s) for s in sids}}
    for sn, km in keys.items():
        P = {r: (Z[f"{sn}|{r}|eta"], Z[f"{sn}|{r}|lB"]) for r in range(NREP)}
        ZE = {r: zt(eta, np.exp(P[r][1])) for r in P}; ZB = {r: zt(P[r][0], Bq) for r in P}
        cl = d.SID.map(km).values; U = np.unique(cl[m]); IX = {u: np.where(m & (cl == u))[0] for u in U}; rng = np.random.default_rng(23)
        pt = dict(R2_eta_known=np.mean([withinT(y, ZE[r], Tv, m, TS)[0] for r in P]), R2_B_known=np.mean([withinT(y, ZB[r], Tv, m, TS)[0] for r in P]),
                  rho_eta=np.mean([withinT(eta, P[r][0], Tv, m, TS)[1] for r in P]), rho_B=np.mean([withinT(logB, P[r][1], Tv, m, TS)[1] for r in P]))
        bt = []
        for b in range(NB):
            r = int(rng.integers(NREP)); ix = np.concatenate([IX[u] for u in rng.choice(U, len(U), replace=True)]); mm = np.ones(len(ix), bool); t = Tv[ix]
            a = withinT(y[ix], ZE[r][ix], t, mm, TS)[0]; c = withinT(y[ix], ZB[r][ix], t, mm, TS)[0]
            re_ = withinT(eta[ix], P[r][0][ix], t, mm, TS)[1]; rb = withinT(logB[ix], P[r][1][ix], t, mm, TS)[1]
            bt.append((a - c, re_, rb, re_ - rb))
        bt = np.array(bt)
        for j, k in enumerate(["dR2_oracle", "rho_eta_b", "rho_B_b", "drho"]):
            pt[k + "_lo"], pt[k + "_hi"] = np.nanquantile(bt[:, j], [.025, .975]); pt[k + "_Ppos"] = np.nanmean(bt[:, j] > 0)
        pt["dR2_oracle"] = pt["R2_eta_known"] - pt["R2_B_known"]; pt["drho"] = pt["rho_eta"] - pt["rho_B"]
        rows.append(dict(dataset=fam, scheme=sn, groups=len(U), **pt)); print(fam, sn, {k: round(v, 3) for k, v in pt.items()}, flush=True)
        if sn == "paper": draws += [dict(dataset=fam, rho_eta=x[1], rho_B=x[2]) for x in bt[:400]]
pd.DataFrame(rows).to_csv(O + "oracle_boot.csv", index=False); pd.DataFrame(draws).to_csv(O + "map_draws.csv", index=False); print("saved")
