"""Checks of the single-band analysis. kappa_L sign counts; scattering-exponent sensitivity; Monte Carlo error propagation;
eta from S against Hall carrier concentrations; three-band decomposition of the same-paper ratios; reference definition (Sn excess);
optimisation headroom per dopant; the record sample against the ZT > 2 targets."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import spearmanr
O = "paper/results/v18/"; A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl"); A = A[A.src != "review"].reset_index(drop=True)
kB, e, me, h = 1.380649e-23, 1.602176634e-19, 9.1093837e-31, 6.62607015e-34; KE = kB / e * 1e6
ETA = np.linspace(-15, 60, 3001)
def Fj(j, x): return quad(lambda t: t ** j / (1 + np.exp(np.clip(t - x, -700, 700))), 0, max(60, x + 60), limit=200)[0]
FT = {}
def F(j):
    if j not in FT: FT[j] = np.array([Fj(j, x) for x in ETA])
    return FT[j]
def tables(lam):
    """generalised single parabolic band, tau ~ E^(lam-1/2): reduced S, Lorenz and conductivity integral"""
    Fl, Fl1, Fl2 = F(lam), F(lam + 1), F(lam + 2)
    s = (2 + lam) * Fl1 / ((1 + lam) * Fl) - ETA; l = ((1 + lam) * (3 + lam) * Fl * Fl2 - (2 + lam) ** 2 * Fl1 ** 2) / ((1 + lam) ** 2 * Fl ** 2); G = (1 + lam) * Fl
    return s, l, G
TB = {lam: tables(lam) for lam in [0.0, 0.5, 2.0]}           # acoustic phonon, neutral impurity, ionised impurity
def spb(S, sig, kap, T, lam=0.0):
    s, l, G = TB[lam]; eta = np.interp(-np.abs(S) / KE, -s, ETA); g = np.interp(eta, ETA, G); L = np.interp(eta, ETA, l) * (KE * 1e-6) ** 2
    kL = kap - L * sig * 100 * T; sE0 = sig * 100 / g; B = np.where(kL > 0.05, (KE * 1e-6) ** 2 * sE0 * T / np.maximum(kL, 0.05), np.nan); return eta, B, kL
def zt(eta, B, lam=0.0):
    s, l, G = TB[lam]; ss = np.interp(eta, ETA, s); ll = np.interp(eta, ETA, l); g = np.interp(eta, ETA, G); return ss ** 2 * g * B / (1 + ll * g * B)
def pairs(T, ref="all pristine"):
    hh = A[(A["T"] == T)]; out = []
    for sid, g in hh.groupby("SID"):
        pr = g[(g.nd == 0) & (g.ph_frac == 0)]
        if ref == "stoichiometric": pr = pr[pr.comp.map(lambda f: abs(Composition_ratio(f) - 1) <= 0.01)]
        if len(pr) == 0: continue
        m0 = pr[["S", "sigma", "kappa", "ZT"]].median()
        for _, r in g[(g.nd == 1) & (g.ph_frac == 0)].iterrows(): out.append(dict(SID=sid, S0=m0.S, s0=m0.sigma, k0=m0.kappa, Z0=m0.ZT, S1=r.S, s1=r.sigma, k1=r.kappa, Z1=r.ZT, el=list(r.ex)[0]))
    return pd.DataFrame(out)
from pymatgen.core import Composition
def Composition_ratio(f):
    d = Composition(f).as_dict(); return d.get("Sn", 0) / d.get("Te", 1)
def decomp(P, T, lam=0.0, noise=None, rng=None):
    S0, s0, k0, S1, s1, k1 = [P[c].values.astype(float) for c in ["S0", "s0", "k0", "S1", "s1", "k1"]]
    if noise is not None:
        S0, S1 = S0 * (1 + noise[0] * rng.standard_normal(len(P))), S1 * (1 + noise[0] * rng.standard_normal(len(P)))
        s0, s1 = s0 * (1 + noise[1] * rng.standard_normal(len(P))), s1 * (1 + noise[1] * rng.standard_normal(len(P)))
        k0, k1 = k0 * (1 + noise[2] * rng.standard_normal(len(P))), k1 * (1 + noise[2] * rng.standard_normal(len(P)))
    e0, B0, _ = spb(S0, s0, k0, T, lam); e1, B1, _ = spb(S1, s1, k1, T, lam); ok = np.isfinite(B0) & np.isfinite(B1)
    e0, B0, e1, B1 = e0[ok], B0[ok], e1[ok], B1[ok]; z00, z11, z10, z01 = zt(e0, B0, lam), zt(e1, B1, lam), zt(e1, B0, lam), zt(e0, B1, lam)
    car = np.sqrt(z10 / z00 * z11 / z01); qual = np.sqrt(z01 / z00 * z11 / z10)
    return dict(n=int(ok.sum()), ratio=np.median(z11 / z00), carrier=np.median(car), quality=np.median(qual))
RES = {}
# 1. kappa_L sign
kl = []
for T in [300, 600, 800, 900]:
    hh = A[A["T"] == T]; _, _, kL = spb(hh.S.values, hh.sigma.values, hh.kappa.values, float(T)); kl.append(dict(T=T, records=len(hh), kL_negative=int((kL < 0).sum()), kL_below_0p1=int((kL < 0.1).sum()), share_below_0p1=float((kL < 0.1).mean())))
RES["kappaL"] = kl; print(kl)
# 2. scattering exponent and 3. Monte Carlo errors, at 600 and 800 K
sc = []
for T in [600, 800]:
    P = pairs(T)
    for lam, name in [(0.0, "acoustic phonon (lambda=0)"), (0.5, "neutral impurity (lambda=1/2)"), (2.0, "ionised impurity (lambda=2)")]:
        r = decomp(P, T, lam); r.update(T=T, scattering=name); sc.append(r)
    rng = np.random.default_rng(0); mc = [decomp(P, T, 0.0, (0.05, 0.05, 0.07), rng) for _ in range(300)]
    sc.append(dict(T=T, scattering="acoustic, Monte Carlo errors S 5%, sigma 5%, kappa 7% (2.5-97.5%)", n=mc[0]["n"], ratio=np.median([m["ratio"] for m in mc]),
                   carrier_lo=np.quantile([m["carrier"] for m in mc], .025), carrier=np.median([m["carrier"] for m in mc]), carrier_hi=np.quantile([m["carrier"] for m in mc], .975),
                   quality_lo=np.quantile([m["quality"] for m in mc], .025), quality=np.median([m["quality"] for m in mc]), quality_hi=np.quantile([m["quality"] for m in mc], .975)))
    Ps = pairs(T, "stoichiometric"); r = decomp(Ps, T); r.update(T=T, scattering="acoustic, stoichiometric SnTe reference only"); sc.append(r)
SC = pd.DataFrame(sc); SC.to_csv(O + "spb_sensitivity.csv", index=False); pd.set_option("display.width", 220); print(SC.round(3).to_string(index=False))
# 4. eta from S against Hall concentrations
H = pd.read_csv("paper/results/v13/hall_records.csv"); H = H[(H.host == "SnTe") & H.p_cm3.notna() & H.S_uVK.notna()]
hall = []
for T, g in H.groupby("T"):
    if len(g) < 8: continue
    s, _, _ = TB[0.0]; et = np.interp(-np.abs(g.S_uVK.values) / KE, -s, ETA); hall.append(dict(T=T, records=len(g), papers=g.SID.nunique(), rho_eta_vs_logp=spearmanr(et, np.log10(g.p_cm3))[0], mstar_median=g.mstar.median(), mstar_iqr=f"{g.mstar.quantile(.25):.2f}-{g.mstar.quantile(.75):.2f}"))
RES["hall"] = hall; print(pd.DataFrame(hall).round(3).to_string(index=False))
# 5. three-band decomposition (L, Sigma, conduction band with bipolar term), same pairs at 800 K, over band parameter sets
ETA3 = np.linspace(-40, 60, 5001); F0 = np.log1p(np.exp(ETA3)); F1 = np.array([Fj(1, x) for x in ETA3]); F2 = np.array([Fj(2, x) for x in ETA3])
s_t = 2 * F1 / np.maximum(F0, 1e-300) - ETA3; l_t = (3 * F0 * F2 - 4 * F1 ** 2) / np.maximum(F0, 1e-300) ** 2; I = lambda tab, x: np.interp(x, ETA3, tab)
def tb(eta, BL, T, Eg, dE, r):
    x = [eta, eta - dE / (kB * T / e), -eta - Eg / (kB * T / e)]; w = [1.0, r, 1.0]; sg = [1, 1, -1]
    b = [(I(F0, xi) * wi, sg_ * I(s_t, xi), I(l_t, xi)) for xi, wi, sg_ in zip(x, w, sg)]
    g = sum(f for f, s_, l_ in b); gs = sum(f * s_ for f, s_, l_ in b); gss = sum(f * s_ * s_ for f, s_, l_ in b); gl = sum(f * l_ for f, s_, l_ in b)
    S = gs / g; ke = BL * (gl + gss - gs ** 2 / g); return S, S ** 2 * g * BL / (1 + ke)
grid = np.linspace(-6, 10, 801)
def calib(S_uV, Z, T, Eg, dE, r):
    Sm = S_uV / KE; sc_ = np.array([tb(x, 1.0, T, Eg, dE, r)[0] for x in grid]); kp = sc_.argmax()
    if sc_[kp] < Sm: return None
    et = brentq(lambda x: tb(x, 1.0, T, Eg, dE, r)[0] - Sm, grid[kp], 12)
    try: BL = brentq(lambda B: tb(et, B, T, Eg, dE, r)[1] - Z, 1e-5, 100)
    except ValueError: return None
    return et, BL
tbr = []; T = 800; P8 = pairs(800)
for Eg, dE, r in [(0.3, 0.25, 1.0), (0.2, 0.25, 1.0), (0.4, 0.25, 1.0), (0.3, 0.15, 1.0), (0.3, 0.35, 1.0), (0.3, 0.25, 0.5), (0.3, 0.25, 2.0)]:
    car, qual, rat, n0 = [], [], [], 0
    for _, q in P8.iterrows():
        a = calib(q.S0, q.Z0, T, Eg, dE, r); b = calib(q.S1, q.Z1, T, Eg, dE, r)
        if a is None or b is None: n0 += 1; continue
        z = lambda et, B: tb(et, B, T, Eg, dE, r)[1]
        z00, z11, z10, z01 = z(a[0], a[1]), z(b[0], b[1]), z(b[0], a[1]), z(a[0], b[1])
        car.append(np.sqrt(z10 / z00 * z11 / z01)); qual.append(np.sqrt(z01 / z00 * z11 / z10)); rat.append(z11 / z00)
    tbr.append(dict(Eg=Eg, dE=dE, r=r, pairs=len(car), not_reproducible=n0, ratio=np.median(rat), carrier=np.median(car), quality=np.median(qual)))
    print(tbr[-1], flush=True)
spb8 = decomp(P8, 800); tbr.append(dict(Eg=np.nan, dE=np.nan, r=np.nan, pairs=spb8["n"], not_reproducible=0, ratio=spb8["ratio"], carrier=spb8["carrier"], quality=spb8["quality"], model="SPB"))
pd.DataFrame(tbr).to_csv(O + "threeband_decomposition.csv", index=False)
# 6. optimisation headroom per dopant at 800 K (single-band zT_max at the sample's own B)
_ZB = np.logspace(-2.5, 1.5, 401); s0_, l0_, G0_ = TB[0.0]; _ZM = np.array([(s0_ ** 2 * G0_ * b / (1 + l0_ * G0_ * b)).max() for b in _ZB])
hh = A[(A["T"] == 800)].copy(); hh["eta"], hh["B"], hh["kL"] = spb(hh.S.values, hh.sigma.values, hh.kappa.values, 800.0); hh = hh[np.isfinite(hh.B)]
hh["zmax"] = np.interp(np.log10(hh.B), np.log10(_ZB), _ZM); hh["frac_of_max"] = hh.ZT / hh.zmax
def grp(d):
    if not d: return "pristine"
    return "+".join(sorted(d)) if len(d) == 1 else ("multi-dopant")
hh["group"] = [("second phase" if pf > 0 else grp(d)) for d, pf in zip(hh.ex, hh.ph_frac)]
hd = hh.groupby("group").agg(records=("ZT", "size"), papers=("SID", "nunique"), ZT=("ZT", "median"), zmax=("zmax", "median"), frac_of_max=("frac_of_max", "median"), eta=("eta", "median"), B=("B", "median"))
hd = hd[hd.papers >= 3].sort_values("frac_of_max"); hd.to_csv(O + "headroom_800K.csv"); print(hd.round(2).to_string())
RES["headroom_all"] = dict(median_frac=float(hh.frac_of_max.median()), share_within10=float((hh.frac_of_max >= 0.9).mean()), records=len(hh))
# 7. the record sample against the targets
rec = A[(A.SID == "51254") & A.comp.str.contains("Cd0.6Ge0.4")]
rr = []
for _, r in rec.iterrows():
    if r["T"] < 700: continue
    et, B, kL = spb(np.array([r.S]), np.array([r.sigma]), np.array([r.kappa]), float(r["T"])); rr.append(dict(T=r["T"], ZT=r.ZT, S=r.S, sigma=r.sigma, kappa=r.kappa, eta=float(et[0]), B=float(B[0]), kL=float(kL[0]),
                                                                                                      zmax=float(np.interp(np.log10(B[0]), np.log10(_ZB), _ZM))))
RES["record"] = rr; print(pd.DataFrame(rr).round(3).to_string(index=False))
json.dump(RES, open(O + "physics_checks.json", "w"), indent=1, default=float)
