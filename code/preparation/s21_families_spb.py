"""Is the SnTe rule general? GeTe and PbTe at 300-800 K: single-parabolic-band quantities, same-paper Fermi-level / quality-factor
decomposition for single dopants (same carrier sign as the pristine reference), and the quality-factor ceiling."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.integrate import quad
O = "paper/results/v13/"
kB, e, me, h = 1.380649e-23, 1.602176634e-19, 9.1093837e-31, 6.62607015e-34; KE = kB / e * 1e6
ETA = np.linspace(-12, 60, 4321)
def Fj(j, eta): return quad(lambda x: x ** j / (1 + np.exp(np.clip(x - eta, -700, 700))), 0, max(60, eta + 60), limit=200)[0]
F0 = np.log1p(np.exp(ETA)); F1 = np.array([Fj(1, x) for x in ETA]); F2 = np.array([Fj(2, x) for x in ETA])
s_tab = 2 * F1 / F0 - ETA; l_tab = (3 * F0 * F2 - 4 * F1 ** 2) / F0 ** 2
def zt_curve(B): return s_tab ** 2 * F0 * B / (1 + l_tab * F0 * B)
BG = np.logspace(-2.5, 1.5, 801); ZM = np.array([zt_curve(b).max() for b in BG]); EO = np.array([ETA[zt_curve(b).argmax()] for b in BG])
ztmax = lambda B: np.interp(np.log10(B), np.log10(BG), ZM); eta_opt = lambda B: np.interp(np.log10(B), np.log10(BG), EO)
def zt_eta_B(eta, B):
    s = np.interp(eta, ETA, s_tab); l = np.interp(eta, ETA, l_tab); f = np.log1p(np.exp(eta)); return s ** 2 * f * B / (1 + l * f * B)
EXC = json.load(open("work/excluded_sids.json"))["excluded_SIDs"]
c = pd.read_csv("data/sd/ThermoelectricMaterials_curves.csv.gz")
keep = {"ZT": "ZT", "Seebeck coefficient": "S", "Electrical conductivity": "sigma", "Electrical resistivity": "rho", "Thermal conductivity": "kappa"}
c = c[(c.prop_x == "Temperature") & c.prop_y.isin(keep) & ~c.SID.isin(EXC)]
FR = {}
def fr(f):
    if f not in FR:
        try: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
        except Exception: FR[f] = None
    return FR[f]
TS = [300, 400, 500, 600, 700, 800]
rows_all = []
for host in ["Ge", "Pb", "Sn"]:
    fam = lambda f: (lambda d: d is not None and "Te" in d and d.get(host, 0) + d.get("Te", 0) >= 0.85 and 0.6 <= d.get(host, 0) / d["Te"] <= 1.6)(fr(f))
    cc = c[c.composition.map(fam)]; R = {}
    for r in cc.itertuples():
        try: x = np.array(json.loads(r.x), float); y = np.array(json.loads(r.y), float)
        except Exception: continue
        if len(x) < 2: continue
        o = np.argsort(x); x, y = x[o], y[o]; d = R.setdefault((r.SID, r.sample_id), {"comp": r.composition, "raw": r.composition})
        for T in TS:
            if x[0] - 5 <= T <= x[-1] + 5: d.setdefault(T, {}).setdefault(keep[r.prop_y], float(np.interp(T, x, y)))
    L = []
    for (sid, smp), d in R.items():
        for T in TS:
            if T not in d: continue
            v = d[T]; sig = v.get("sigma") or (1 / v["rho"] if v.get("rho", 0) > 0 else None)
            if v.get("S") is None or not sig or not v.get("kappa"): continue
            L.append(dict(SID=sid, sample_id=f"{sid}|{smp}", comp=d["comp"], T=T, S=v["S"] * 1e6, sigma=sig / 100, kappa=v["kappa"], ZTr=v.get("ZT")))
    D = pd.DataFrame(L); D = D[(D.kappa > 0) & (D.kappa < 50) & (D.sigma > 0) & (D.S.abs() < 1500) & (D.S.abs() > 3)]
    D["ZT"] = (D.S * 1e-6) ** 2 * D.sigma * 100 * D["T"] / D.kappa
    bad = D.ZTr.notna() & ((D.ZT - D.ZTr).abs() / D.ZTr.clip(lower=0.02) > 0.25); D = D[~bad & (D.ZT > 0) & (D.ZT < 3.5)]
    D = D.groupby(["SID", "sample_id", "T"], as_index=False).agg(comp=("comp", "first"), S=("S", "mean"), sigma=("sigma", "mean"), kappa=("kappa", "mean"), ZT=("ZT", "mean"))
    D["comp_paren"] = D.comp.str.contains(r"\(|%", regex=True)
    D["ex"] = [{k: v for k, v in fr(f).items() if k not in (host, "Te")} for f in D.comp]; D["nd"] = D.ex.map(len)
    eta = np.interp(-np.abs(D.S.values) / KE, -s_tab, ETA); f0 = np.log1p(np.exp(eta)); sig = D.sigma.values * 100
    sE0 = sig / f0; L_ = np.interp(eta, ETA, l_tab) * (KE * 1e-6) ** 2; kL = D.kappa.values - L_ * sig * D["T"].values
    D["eta"] = eta; D["mu_w"] = sE0 / (8 * np.pi * e * (2 * me * kB * D["T"].values) ** 1.5 / (3 * h ** 3)) * 1e4; D["kappa_L"] = kL
    D["B"] = (KE * 1e-6) ** 2 * sE0 * D["T"].values / kL; D["ptype"] = D.S > 0; D["host"] = host + "Te"
    D = D[D.kappa_L > 0.1]; D["zT_max"] = ztmax(D.B.values); rows_all.append(D)
    print(host + "Te", len(D), "records", D.SID.nunique(), "papers", flush=True)
A = pd.concat(rows_all, ignore_index=True); A.drop(columns=["ex"]).to_pickle(O + "families_spb_records.pkl")
# ---- per family and temperature: B percentiles, ceiling vs measured maximum, Fermi level of pristine and of the best samples
s = []
for (hst, T), g in A.groupby(["host", "T"]):
    top = g[g.ZT >= g.ZT.quantile(0.9)]; pr = g[(g.nd == 0) & ~g.comp_paren]
    s.append(dict(host=hst, T=T, records=len(g), papers=g.SID.nunique(), ptype=g.ptype.mean(), ZT_max_meas=g.ZT.max(), ZT_p99=g.ZT.quantile(0.99), B_p90=g.B.quantile(0.9),
                  zTmax_p90=ztmax(g.B.quantile(0.9)), top_eta=top.eta.median(), top_eta_opt=eta_opt(top.B).mean(), pristine_eta=pr.eta.median(), pristine_eta_opt=np.median(eta_opt(pr.B)) if len(pr) else np.nan,
                  n_pristine_papers=pr.SID.nunique()))
S = pd.DataFrame(s); S.to_csv(O + "families_spb_by_T.csv", index=False)
pd.set_option("display.width", 250); print(S.round(2).to_string(index=False))
# ---- same-paper decomposition, single dopants, same carrier sign
dec = []
for (hst, T), g in A.groupby(["host", "T"]):
    g = g[~g.comp_paren]; pr = g[g.nd == 0]
    for sid, gp in g.groupby("SID"):
        p0 = pr[pr.SID == sid]
        if not len(p0): continue
        e0, B0, Z0, sg0 = p0.eta.median(), p0.B.median(), p0.ZT.median(), np.sign(p0.S.median())
        for r in gp[gp.nd == 1].itertuples():
            if np.sign(r.S) != sg0: continue
            z00, z11 = zt_eta_B(e0, B0), zt_eta_B(r.eta, r.B)
            car = (np.log(zt_eta_B(r.eta, B0) / z00) + np.log(z11 / zt_eta_B(e0, r.B))) / 2; qua = (np.log(z11 / zt_eta_B(r.eta, B0)) + np.log(zt_eta_B(e0, r.B) / z00)) / 2
            dec.append(dict(host=hst, T=T, SID=sid, dopant=list(r.ex)[0], lnZT=np.log(r.ZT / Z0), carrier=car, quality=qua, eta0=e0, eta1=r.eta, eta_opt0=float(eta_opt(B0)), ptype=sg0 > 0))
DC = pd.DataFrame(dec); DC.to_csv(O + "families_decomposition_samples.csv", index=False)
ex = lambda x: np.exp(np.median(x))
G = DC.groupby(["host", "T"]).agg(samples=("SID", "size"), papers=("SID", "nunique"), ZT_ratio=("lnZT", ex), fermi=("carrier", ex), quality=("quality", ex),
                                  share_fermi=("carrier", lambda x: np.nan), eta0=("eta0", "median"), eta_opt0=("eta_opt0", "median"), ptype=("ptype", "mean")).reset_index()
G["share_fermi"] = [ (lambda d: np.median(np.abs(d.carrier) / (np.abs(d.carrier) + np.abs(d.quality))))(DC[(DC.host == r.host) & (DC["T"] == r.T)]) for r in G.itertuples()]
G.to_csv(O + "families_decomposition.csv", index=False); print(G.round(2).to_string(index=False))
