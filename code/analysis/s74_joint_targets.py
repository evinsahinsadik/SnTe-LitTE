"""Joint check of the ZT > 2 targets: the three-band model of s22 (L and Sigma valence bands, L conduction band with bipolar
conduction; parabolic bands, acoustic-phonon scattering) evaluated with a finite lattice thermal conductivity, the target gap and
the target quality factor applied together. The L-band quality factor is set from the median weighted mobility of the best samples
at 800 K and kappa_L = 0.49 W/m/K (B = 1.09 at 800 K, Section S3); at 873 K the weighted mobility is scaled as T^-1.5 (acoustic
phonons) and kappa_L kept. For every band parameter set (Sigma offset, Sigma weight, L-band mass) the Fermi level is scanned for the
highest ZT on the p-type side (Fermi level above midgap); the total hole density (L + Sigma) and the multiband Hall estimate (holes and electrons) are given at that optimum.
Also: the L-band quality factor and kappa_L needed for ZT = 2 with a 0.40 eV gap."""
import itertools, json, numpy as np, pandas as pd
from scipy.optimize import brentq
src = open("paper/code/s22_threeband.py").read(); src = src[:src.index('A = pd.read_pickle("paper/results/v10/spb_records.pkl")')]
ns = {}; exec(compile(src, "s22_setup", "exec"), ns)
bands, zt, I, Fh, kB, e, me, h, KE = (ns[k] for k in ["bands", "zt", "I", "Fh", "kB", "e", "me", "h", "KE"])
O = "paper/results/v42/"
TG = pd.read_csv("paper/results/v10/spb_targets.csv"); t8 = TG[(TG["T"] == 800) & (TG.zT_target == 2.0)].iloc[0]
MUW8, KL, B8 = float(t8.top_muw), float(t8.kL_needed_at_top_muw), float(t8.B_needed)
def sE0_per_mu(T): return 8 * np.pi * e * (2 * me * kB * T) ** 1.5 / (3 * h ** 3)
def B_of(T, muw, kl): return (KE * 1e-6) ** 2 * sE0_per_mu(T) * muw * 1e-4 * T / kl
assert abs(B_of(800, MUW8, KL) - B8) < 1e-6
M_SIGMA = 1.9                                                     # Sigma-band DOS mass, as in s22
def dens(x, T, m): return 4 * np.pi * (2 * m * me * kB * T / h ** 2) ** 1.5 * I(Fh, x) / 1e6     # cm^-3
def carriers(eta, T, Eg, dE, r, mL):
    """true hole density (L + Sigma) and multiband Hall estimate p_H = (sum sigma)^2 / (sum_h sigma_i^2/n_i - sum_e sigma_j^2/n_j)"""
    x = [eta, eta - dE / (kB * T / e), -eta - Eg / (kB * T / e)]; w = [1.0, r, 1.0]; m = [mL, M_SIGMA, mL]; sg = [1, 1, -1]
    sig = [wi * I(ns["F0"], xi) for xi, wi in zip(x, w)]; n = [dens(xi, T, mi) for xi, mi in zip(x, m)]
    p_tot = n[0] + n[1]; rh = sum(s_ * si ** 2 / ni for s_, si, ni in zip(sg, sig, n))
    return p_tot, sum(sig) ** 2 / rh, n[2]
grid = np.linspace(-6, 8, 1401); rows = []
for T in [800, 873]:
    muw = MUW8 * (T / 800) ** -1.5; BL = B_of(T, muw, KL)
    for Eg, dE, r, mL in itertools.product([0.30, 0.40, 0.50], [0.15, 0.25, 0.35], [0.5, 1.0, 2.0], [0.2, 0.35]):
        gp = grid[grid >= -Eg / (2 * kB * T / e)]                                     # p-type side: Fermi level above midgap
        zz = np.array([zt(x, BL, T, Eg, dE, r)[1] for x in gp]); k = int(zz.argmax())
        z1 = np.array([zt(x, BL, T, 10.0, 10.0, 0.0)[1] for x in grid]).max()          # same B_L, single band, no bipolar
        p_tot, p_H, n_e = carriers(gp[k], T, Eg, dE, r, mL)
        rows.append(dict(T=T, Eg=Eg, dE=dE, r=r, mL=mL, B_L=BL, muw=muw, kappa_L=KL, zT_max=zz[k], zT_single_band=z1, eta_opt=gp[k],
                         S_opt=zt(gp[k], BL, T, Eg, dE, r)[0] * KE, p_total=p_tot, p_Hall=p_H, n_electrons=n_e))
R = pd.DataFrame(rows); R.to_csv(O + "joint_targets.csv", index=False)
# L-band quality factor needed for ZT = 2 with a 0.40 eV gap, and the kappa_L it implies at the weighted mobility above
need = []
for T in [800, 873]:
    muw = MUW8 * (T / 800) ** -1.5
    for dE, r, mL in itertools.product([0.15, 0.25, 0.35], [0.5, 1.0, 2.0], [0.2, 0.35]):
        gp = grid[grid >= -0.40 / (2 * kB * T / e)][::2]
        f = lambda b: max(zt(x, b, T, 0.40, dE, r)[1] for x in gp) - 2.0
        try: bn = brentq(f, 0.2, 20, xtol=1e-3)
        except ValueError: bn = np.nan
        need.append(dict(T=T, dE=dE, r=r, mL=mL, B_L_needed=bn, kappa_L_needed=B_of(T, muw, 1.0) / bn if bn == bn else np.nan))
NE = pd.DataFrame(need)
def q(s): return [float(s.median()), float(s.min()), float(s.max())]
out = dict(weighted_mobility_800K=MUW8, kappa_L=KL, B_L={str(T): float(R[R["T"] == T].B_L.iloc[0]) for T in [800, 873]})
for T in [800, 873]:
    g = R[(R["T"] == T) & (R.Eg == 0.40)]
    out[f"Eg0.40_{T}K"] = dict(zT_max=q(g.zT_max), zT_single_band_no_bipolar=float(g.zT_single_band.iloc[0]), eta_opt=q(g.eta_opt), p_total=q(g.p_total), p_Hall=q(g.p_Hall),
                               p_Hall_over_total=q(g.p_Hall / g.p_total), share_sets_ZT_ge_2=float((g.zT_max >= 2).mean()), n_sets=int(len(g)))
    out[f"zT_max_by_Eg_{T}K"] = {f"{eg:.2f}": q(R[(R["T"] == T) & (R.Eg == eg)].zT_max) for eg in [0.30, 0.40, 0.50]}
    n_ = NE[NE["T"] == T]; out[f"needed_for_ZT2_Eg0.40_{T}K"] = dict(B_L=q(n_.B_L_needed), kappa_L=q(n_.kappa_L_needed))
json.dump(out, open(O + "joint_targets.json", "w"), indent=1); print(json.dumps(out, indent=1))
