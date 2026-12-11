"""Hall carrier concentration: density-of-states effective mass (single parabolic band) and optimal hole concentration.
Samples with p(T) or R_H(T) curves and an S(T) curve (Starrydata2); m* from p = 4 pi (2 m* kB T / h^2)^1.5 F_1/2(eta), eta from S."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.integrate import quad
O = "paper/results/v13/"; import os; os.makedirs(O, exist_ok=True)
kB, e, me, h = 1.380649e-23, 1.602176634e-19, 9.1093837e-31, 6.62607015e-34; KE = kB / e * 1e6
ETA = np.linspace(-12, 60, 4321)
def Fj(j, eta): return quad(lambda x: x ** j / (1 + np.exp(np.clip(x - eta, -700, 700))), 0, max(60, eta + 60), limit=200)[0]
F0 = np.log1p(np.exp(ETA)); F1 = np.array([Fj(1, x) for x in ETA]); Fh = np.array([Fj(0.5, x) for x in ETA])
s_tab = 2 * F1 / F0 - ETA
def eta_of_S(S): return np.interp(-np.abs(S) / KE, -s_tab, ETA)
def mstar(p_m3, eta, T): return (h ** 2 / (2 * kB * T)) * (p_m3 / (4 * np.pi * np.interp(eta, ETA, Fh))) ** (2 / 3) / me
def p_of(m, eta, T): return 4 * np.pi * (2 * m * me * kB * T / h ** 2) ** 1.5 * np.interp(eta, ETA, Fh)   # m^-3
EXC = json.load(open("work/excluded_sids.json"))["excluded_SIDs"]
c = pd.read_csv("data/sd/ThermoelectricMaterials_curves.csv.gz"); c = c[(c.prop_x == "Temperature") & ~c.SID.isin(EXC)]
FR = {}
def fr(f):
    if f not in FR:
        try: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
        except Exception: FR[f] = None
    return FR[f]
def fam(f, a):
    d = fr(f); return d is not None and "Te" in d and d.get(a, 0) + d.get("Te", 0) >= 0.85 and 0.6 <= d.get(a, 0) / d["Te"] <= 1.6
TS = [300, 400, 500, 600, 700, 800, 850, 900]
out = []
for host in ["Sn", "Ge", "Pb"]:
    hc = c[c.composition.map(lambda f: fam(f, host))]
    keep = hc[hc.prop_y.isin(["Carrier concentration", "Hall coefficient", "Seebeck coefficient"])]
    for (sid, smp), g in keep.groupby(["SID", "sample_id"]):
        if not g.prop_y.isin(["Carrier concentration", "Hall coefficient"]).any() or not (g.prop_y == "Seebeck coefficient").any(): continue
        def grid(prop):
            r = g[g.prop_y == prop]
            if not len(r): return {}
            try: x = np.array(json.loads(r.x.iloc[0]), float); y = np.array(json.loads(r.y.iloc[0]), float)
            except Exception: return {}
            if len(x) < 2: return {}
            o = np.argsort(x); x, y = x[o], y[o]
            return {T: float(np.interp(T, x, y)) for T in TS if x[0] - 5 <= T <= x[-1] + 5}
        S = grid("Seebeck coefficient"); P = grid("Carrier concentration"); R = grid("Hall coefficient")
        for T in S:
            p = abs(P[T]) if T in P else (1 / (e * abs(R[T])) if T in R and R[T] != 0 else None)
            if not p or S[T] == 0: continue
            d = fr(g.composition.iloc[0]); dop = {k: v for k, v in d.items() if k not in (host, "Te")}
            out.append(dict(host=host + "Te", SID=sid, sample_id=smp, comp=g.composition.iloc[0], n_dop=len(dop), T=T, S_uVK=S[T] * 1e6, p_cm3=p / 1e6, ptype=S[T] > 0))
H = pd.DataFrame(out)
H = H[(H.p_cm3 > 1e17) & (H.p_cm3 < 5e22) & (H.S_uVK.abs() > 3)]
H["eta"] = eta_of_S(H.S_uVK.values); H["mstar"] = mstar(H.p_cm3.values * 1e6, H.eta.values, H["T"].values)
H = H[(H.mstar > 0.02) & (H.mstar < 30)]
H.to_csv(O + "hall_records.csv", index=False)
pd.set_option("display.width", 200)
summ = H.groupby(["host", "T"]).agg(records=("SID", "size"), papers=("SID", "nunique"), p_type=("ptype", "mean"), p_median=("p_cm3", "median"),
                                    mstar_median=("mstar", "median"), mstar_q25=("mstar", lambda x: x.quantile(.25)), mstar_q75=("mstar", lambda x: x.quantile(.75))).reset_index()
summ.to_csv(O + "hall_mstar.csv", index=False); print(summ.round(3).to_string(index=False))
# optimal hole concentration for SnTe: eta_opt of the best tenth (SPB) and median m* at that temperature (p-type only)
PT = pd.read_csv("paper/results/v10/spb_by_T.csv").set_index("T"); res = []
hs = H[(H.host == "SnTe") & H.ptype]
for T in [300, 400, 500, 600, 700, 800]:
    m = hs[hs["T"] == T].mstar
    if len(m) < 5: continue
    for lab_, eta in [("best tenth, measured", PT.loc[T, "top10_eta"]), ("best tenth, optimal", PT.loc[T, "top10_eta_opt"]), ("all samples, optimal", PT.loc[T, "all_eta_opt"])]:
        res.append(dict(T=T, case=lab_, eta=eta, m_med=m.median(), p=p_of(m.median(), eta, T) / 1e6, p_lo=p_of(m.quantile(.25), eta, T) / 1e6, p_hi=p_of(m.quantile(.75), eta, T) / 1e6, n=len(m), papers=hs[hs["T"] == T].SID.nunique()))
PO = pd.DataFrame(res); PO.to_csv(O + "hall_popt.csv", index=False)
print(PO.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
# pristine vs doped m* in SnTe at 300 K
q = hs[hs["T"] == 300]; print("SnTe 300 K m*: pristine", q[q.n_dop == 0].mstar.median().round(2), "(n=%d)" % (q.n_dop == 0).sum(), "| doped", q[q.n_dop > 0].mstar.median().round(2), "(n=%d)" % (q.n_dop > 0).sum())
print("SnTe pristine p at 300 K: %.2g cm-3" % q[q.n_dop == 0].p_cm3.median())
