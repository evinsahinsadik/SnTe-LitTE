"""How much does one room-temperature Seebeck measurement of the new sample add? eta(300 K) from S(300 K) (single band),
carried to higher T at constant carrier concentration, F_1/2(eta_T) T^1.5 = F_1/2(eta_300) 300^1.5; ZT = f(eta_T, B), B predicted or at
its temperature mean. Evaluated on doped records at T >= 400 K of samples with a 300 K record, out-of-fold predictions from s34.
Run from the workspace root (see RUN_ORDER.md):  python paper/code/s36_seebeck300.py SnTe800 GeTe PbTe Bi2Te3 CoSb3"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "paper/code"); import r0_common as rc
from s34_physics_general import load, zt, withinT, O, NREP
x = np.linspace(0, 60, 6001)
F12 = np.array([np.trapezoid(np.sqrt(x) / (1 + np.exp(np.clip(x - e, -700, 700))), x) for e in rc.ETA])
def eta_carry(e300, T):
    tgt = np.interp(e300, rc.ETA, F12) * (300.0 / T) ** 1.5; return np.interp(np.log(tgt), np.log(F12), rc.ETA)
rows = []
for fam in sys.argv[1:]:
    d, EL = load(fam); Z = np.load(O + f"oof_{fam}.npz", allow_pickle=True); assert (Z["ZT"] == d.ZT.values).all()
    Tv = d["T"].values.astype(float); eta = Z["eta"]; okB = Z["okB"]; dop = Z["dop"]; y = d.ZT.values
    e300 = d.assign(e=eta)[d["T"] == 300].groupby("sample_id").e.first(); has = d.sample_id.map(e300).notna().values
    ec = np.where(has, eta_carry(d.sample_id.map(e300).fillna(0).values, Tv), np.nan)
    m = dop & okB & has & (Tv >= 400); TS = sorted(np.unique(Tv[m]))
    r = np.corrcoef(ec[m], eta[m])[0, 1]; print(fam, "records", m.sum(), "| corr(eta carried from 300 K, eta measured) = %.3f" % r, flush=True)
    for sn in ["paper", "laboratory"]:
        acc = {}
        for rep in range(NREP):
            g = lambda k: Z[f"{sn}|{rep}|{k}"]
            V = {"direct": g("ZT"), "physics": zt(g("eta"), np.exp(g("lB"))), "eta predicted, B at T-mean": zt(g("eta"), np.exp(g("lB_bar"))),
                 "eta from S(300 K), B predicted": zt(ec, np.exp(g("lB"))), "eta from S(300 K), B at T-mean": zt(ec, np.exp(g("lB_bar"))),
                 "eta oracle, B predicted": zt(eta, np.exp(g("lB")))}
            for k, p in V.items(): acc.setdefault(k, []).append(withinT(y, p, Tv, m, TS))
        for k, v in acc.items():
            v = np.array(v); rows.append(dict(dataset=fam, scheme=sn, quantity=k, R2=v[:, 0].mean(), rho=v[:, 1].mean(), MAE=v[:, 2].mean(), corr_eta_carried=r, records=int(m.sum())))
R = pd.DataFrame(rows); R.to_csv(O + "seebeck300.csv", index=False)
print(R.pivot_table(index=["scheme", "quantity"], columns="dataset", values="R2").round(3).to_string())
print(R.pivot_table(index=["scheme", "quantity"], columns="dataset", values="MAE").round(3).to_string())
