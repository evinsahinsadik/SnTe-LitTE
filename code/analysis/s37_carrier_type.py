"""Is the transfer of the log B (and eta) ordering in PbTe, Bi2Te3 and CoSb3 only a carrier-type effect?
Within-temperature Spearman rho of out-of-fold predictions (s34), evaluated separately among p-type and n-type doped records."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "paper/code")
from s34_physics_general import load, withinT, O, NREP
rows = []
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, _ = load(fam); Z = np.load(O + f"oof_{fam}.npz", allow_pickle=True); Tv = d["T"].values; m0 = Z["dop"] & Z["okB"]; p = d.S_uVK.values > 0
    for typ, mt in [("all", m0), ("p-type", m0 & p), ("n-type", m0 & ~p)]:
        if mt.sum() < 50: continue
        TS = sorted(np.unique(Tv[mt]))
        for sn in ["paper", "laboratory"]:
            e = np.array([withinT(Z["eta"], Z[f"{sn}|{r}|eta"], Tv, mt, TS)[1] for r in range(NREP)]); b = np.array([withinT(Z["logB"], Z[f"{sn}|{r}|lB"], Tv, mt, TS)[1] for r in range(NREP)])
            rows.append(dict(dataset=fam, carriers=typ, scheme=sn, records=int(mt.sum()), papers=d.SID[mt].nunique(), rho_eta=np.nanmean(e), rho_logB=np.nanmean(b)))
R = pd.DataFrame(rows); R.to_csv(O + "carrier_type_rho.csv", index=False); print(R.round(2).to_string(index=False))
