"""Sensitivity of the SnTe ceiling to a three-band description: light-hole L band, heavy-hole Sigma band (offset dE) and
L conduction band (gap Eg, bipolar conduction); parabolic bands, acoustic-phonon scattering. For each parameter set the model is
calibrated to the median best-tenth sample at 800 K (its S and ZT), then the Fermi level is scanned for the highest ZT."""
import itertools, numpy as np, pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
O = "paper/results/v13/"
kB, e, me, h = 1.380649e-23, 1.602176634e-19, 9.1093837e-31, 6.62607015e-34; KE = kB / e * 1e6
ETA = np.linspace(-40, 60, 5001)
def Fj(j, x): return quad(lambda t: t ** j / (1 + np.exp(np.clip(t - x, -700, 700))), 0, max(60, x + 60), limit=200)[0]
F0 = np.log1p(np.exp(ETA)); F1 = np.array([Fj(1, x) for x in ETA]); F2 = np.array([Fj(2, x) for x in ETA]); Fh = np.array([Fj(0.5, x) for x in ETA])
s_t = 2 * F1 / np.maximum(F0, 1e-300) - ETA; l_t = (3 * F0 * F2 - 4 * F1 ** 2) / np.maximum(F0, 1e-300) ** 2
I = lambda tab, x: np.interp(x, ETA, tab)
def bands(eta, T, Eg, dE, r):
    """reduced chemical potentials, weights (relative B), signed reduced Seebeck and Lorenz for L(h), Sigma(h), C(e)"""
    x = [eta, eta - dE / (kB * T / e), -eta - Eg / (kB * T / e)]; w = [1.0, r, 1.0]; sg = [1, 1, -1]
    return [(I(F0, xi) * wi, sg_ * I(s_t, xi), I(l_t, xi)) for xi, wi, sg_ in zip(x, w, sg)]
def zt(eta, BL, T, Eg, dE, r):
    b = bands(eta, T, Eg, dE, r); g = sum(f for f, s, l in b); gs = sum(f * s for f, s, l in b); gss = sum(f * s * s for f, s, l in b); gl = sum(f * l for f, s, l in b)
    S = gs / g; ke = BL * (gl + gss - gs ** 2 / g)                       # electronic + bipolar, in units of kappa_L
    return S, (S ** 2) * g * BL / (1 + ke)
def pconc(eta, T, dE, mL, mS):
    N = lambda m: 4 * np.pi * (2 * m * me * kB * T / h ** 2) ** 1.5
    return (N(mL) * I(Fh, eta) + N(mS) * I(Fh, eta - dE / (kB * T / e))) / 1e6
A = pd.read_pickle("paper/results/v10/spb_records.pkl"); T = 800
h8 = A[A["T"] == T]; top = h8[h8.ZT >= h8.ZT.quantile(0.9)]
S_ref, Z_ref, Z_spb = top.S.median() / KE, top.ZT.median(), top.zT_max.median()
print(f"reference (best tenth, 800 K): S = {S_ref*KE:.0f} uV/K, ZT = {Z_ref:.2f}, SPB zT_max = {Z_spb:.2f}")
res = []
grid = np.linspace(-6, 8, 1401)
n_tot = 0
for Eg, dE, r, mL in itertools.product([0.2, 0.3, 0.4, 0.5], [0.15, 0.25, 0.35], [0.5, 1.0, 2.0], [0.2, 0.35]):
    n_tot += 1
    try:
        sc = np.array([zt(x, 1.0, T, Eg, dE, r)[0] for x in grid]); kp = sc.argmax()
        if sc[kp] < S_ref: continue                                       # this parameter set cannot reach the measured S
        eta_ref = brentq(lambda x: zt(x, 1.0, T, Eg, dE, r)[0] - S_ref, grid[kp], 12)   # degenerate side of the S maximum
        BL = brentq(lambda B: zt(eta_ref, B, T, Eg, dE, r)[1] - Z_ref, 1e-4, 50)
    except ValueError:
        continue
    zz = np.array([zt(x, BL, T, Eg, dE, r)[1] for x in grid]); k = zz.argmax()
    res.append(dict(Eg=Eg, dE=dE, r=r, mL=mL, eta_ref=eta_ref, B_L=BL, zT_max=zz[k], eta_opt=grid[k], p_ref=pconc(eta_ref, T, dE, mL, 1.9), p_opt=pconc(grid[k], T, dE, mL, 1.9),
                    S_opt=zt(grid[k], BL, T, Eg, dE, r)[0] * KE))
R = pd.DataFrame(res); R.to_csv(O + "threeband_sensitivity.csv", index=False); print("sets consistent with the reference:", len(R), "of", n_tot)
pd.set_option("display.width", 220)
print(len(R), "parameter sets; zT_max range %.2f-%.2f (median %.2f) vs SPB %.2f; headroom over measured %.2f: median %.2f" % (R.zT_max.min(), R.zT_max.max(), R.zT_max.median(), Z_spb, Z_ref, (R.zT_max - Z_ref).median()))
print("p_ref (cm-3): median %.2g, range %.2g-%.2g | p_opt: median %.2g, range %.2g-%.2g | p_opt/p_ref median %.2f" % (R.p_ref.median(), R.p_ref.min(), R.p_ref.max(), R.p_opt.median(), R.p_opt.min(), R.p_opt.max(), (R.p_opt / R.p_ref).median()))
print(R.groupby("Eg")[["zT_max"]].median().T.round(2).to_string(), "\n", R.groupby("dE")[["zT_max"]].median().T.round(2).to_string(), "\n", R.groupby("r")[["zT_max"]].median().T.round(2).to_string())
print("share of sets with optimum at a lower hole concentration than the reference: %.2f" % (R.p_opt < R.p_ref).mean())
H = pd.read_csv("paper/results/v13/hall_records.csv"); hp = H[(H.host == "SnTe") & (H["T"] == 800)].p_cm3
plaus = R[(R.p_ref > hp.quantile(0.25)) & (R.p_ref < hp.quantile(0.75))]
print("plausible sets (reference p within IQR of Hall p at 800 K, %.2g-%.2g): %d; zT_max %.2f-%.2f, median %.2f; p_opt median %.2g" % (hp.quantile(.25), hp.quantile(.75), len(plaus), plaus.zT_max.min(), plaus.zT_max.max(), plaus.zT_max.median(), plaus.p_opt.median()))
plaus.to_csv(O + "threeband_plausible.csv", index=False)

# upper limit for kappa_L -> 0 (bipolar-limited), as a function of the gap, independent of the calibration
lim = []
for Eg, dE, r in itertools.product([0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6], [0.15, 0.25, 0.35], [0.5, 1.0, 2.0]):
    best = 0
    for x in grid[::2]:
        b = bands(x, T, Eg, dE, r); g = sum(f for f, s_, l in b); gs = sum(f * s_ for f, s_, l in b); gss = sum(f * s_ * s_ for f, s_, l in b); gl = sum(f * l for f, s_, l in b)
        best = max(best, (gs / g) ** 2 * g / (gl + gss - gs ** 2 / g))
    lim.append(dict(Eg=Eg, dE=dE, r=r, zT_limit=best))
LM = pd.DataFrame(lim); LM.to_csv(O + "threeband_limit.csv", index=False)
print("zT limit at kappa_L -> 0 (800 K), median [min-max] over dE and r:")
print(LM.groupby("Eg").zT_limit.agg(["median", "min", "max"]).round(2).T.to_string())
print("consistent sets by Eg:", R.groupby("Eg").size().to_dict(), "| zT_max by Eg:", R.groupby("Eg").zT_max.median().round(2).to_dict(), "| headroom by Eg:", (R.groupby("Eg").zT_max.median() - Z_ref).round(2).to_dict())
