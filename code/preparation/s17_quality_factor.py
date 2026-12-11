"""Thermoelectric quality factor B and carrier-optimized ZT (single parabolic band, acoustic-phonon scattering).
S      = (kB/e) [2F1/F0 - eta]
sigma  = sigma_E0 F0(eta),  sigma_E0 = 8 pi e (2 m_e kB T)^1.5 / (3 h^3) * mu_w
L      = (kB/e)^2 (3 F0 F2 - 4 F1^2) / F0^2
kappa_L = kappa - L sigma T  (includes any bipolar part)
B      = (kB/e)^2 sigma_E0 T / kappa_L
zT(eta, B) = s^2 F0 B / (1 + l F0 B);  zT_max(B) = max over eta (May & Snyder; Zevalkink et al., Appl. Phys. Rev. 5, 021303, 2018)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import quad
from scipy.optimize import brentq
O = "paper/results/v10/"; import os; os.makedirs(O, exist_ok=True)
kB, e, me, h = 1.380649e-23, 1.602176634e-19, 9.1093837e-31, 6.62607015e-34
KE = kB / e * 1e6                                   # 86.17 uV/K
ETA = np.linspace(-12, 60, 4321)
def Fj(j, eta): return quad(lambda x: x ** j / (1 + np.exp(np.clip(x - eta, -700, 700))), 0, max(60, eta + 60), limit=200)[0]
F0 = np.log1p(np.exp(ETA)); F1 = np.array([Fj(1, x) for x in ETA]); F2 = np.array([Fj(2, x) for x in ETA])
s_tab = 2 * F1 / F0 - ETA; l_tab = (3 * F0 * F2 - 4 * F1 ** 2) / F0 ** 2      # s decreasing in eta
def eta_of_S(S): return np.interp(-np.abs(S) / KE, -s_tab, ETA)                # invert monotone s(eta)
def sE0_per_mu(T): return 8 * np.pi * e * (2 * me * kB * T) ** 1.5 / (3 * h ** 3)   # S/m per m2/Vs
def zt_curve(B): return s_tab ** 2 * F0 * B / (1 + l_tab * F0 * B)
BG = np.logspace(-2.5, 1.5, 801); ZM = np.array([zt_curve(b).max() for b in BG]); EO = np.array([ETA[zt_curve(b).argmax()] for b in BG])
def ztmax(B): return np.interp(np.log10(B), np.log10(BG), ZM)
def eta_opt(B): return np.interp(np.log10(B), np.log10(BG), EO)
def B_for(z): return 10 ** np.interp(z, ZM, np.log10(BG))
pd.DataFrame(dict(B=BG, zT_max=ZM, eta_opt=EO)).to_csv(O + "spb_ztmax_of_B.csv", index=False)
print("B needed: zT_max 1.0 -> %.3f, 1.5 -> %.3f, 1.7 -> %.3f, 2.0 -> %.3f, 2.5 -> %.3f" % tuple(B_for(z) for z in [1, 1.5, 1.7, 2, 2.5]))

A = pd.read_pickle("paper/results/v9/snte_300_900_phases.pkl")
A = A[A[["S", "sigma", "kappa"]].notna().all(1) & (A.src != "review")].copy()
# corrections of s24c (labels and second-phase features only; the transport values are unchanged)
for sid, a, b in [("51254", "Gd", "Ge"), ("13043", "ZdS", "ZnS")]:
    m = A.SID == sid
    for c in ("comp", "raw", "ph"): A.loc[m & A[c].notna(), c] = A.loc[m & A[c].notna(), c].astype(str).str.replace(a, b)
A.loc[(A.SID == "13043") & (A.ph == "ZnS"), "ph_class"] = "M2+"
m = (A.SID == "N:10.1021/acssuschemeng.3c00929") & A.comp.str.contains("Cu0.10"); A.loc[m, "ph_frac"] = 0.05; A.loc[m, "ph"] = "Cu2Te"; A.loc[m, "ph_class"] = "Cu"
SS = A.ph.isin(["PbTe", "GeTe"]); A.loc[SS, "ph_frac"] = 0.0; A.loc[SS, "ph_class"] = "none"; A.loc[SS, "ph"] = None   # complete solid solutions with SnTe: alloying, not a second phase
A["T"] = A["T"].astype(float)
A["eta"] = eta_of_S(A.S.values)
F0s = np.log1p(np.exp(A.eta.values)); ls = np.interp(A.eta.values, ETA, l_tab)
sig = A.sigma.values * 100                                                     # S/m
A["sE0"] = sig / F0s; A["mu_w"] = A.sE0 / sE0_per_mu(A["T"].values) * 1e4      # cm2/Vs
A["L"] = ls * (KE * 1e-6) ** 2; A["kappa_e"] = A.L * sig * A["T"]; A["kappa_L"] = A.kappa - A.kappa_e
ok = (A.kappa_L > 0.1) & (A.S > 0)
print("records", len(A), "| usable (p-type, kappa_L>0.1)", ok.sum(), f"({ok.mean():.1%})", "| n-type", (A.S <= 0).sum(), "| kappa_L<=0.1", ((A.kappa_L <= 0.1) & (A.S > 0)).sum())
A = A[ok].copy()
A["B"] = (KE * 1e-6) ** 2 * A.sE0 * A["T"] / A.kappa_L
A["zT_check"] = np.interp(A.eta, ETA, s_tab) ** 2 * np.log1p(np.exp(A.eta)) * A.B / (1 + np.interp(A.eta, ETA, l_tab) * np.log1p(np.exp(A.eta)) * A.B)
print("max |zT_check - ZT|:", np.abs(A.zT_check - A.ZT).max().round(4))
A["zT_max"] = ztmax(A.B.values); A["eta_opt"] = eta_opt(A.B.values); A["headroom"] = A.zT_max - A.ZT
A["Tg"] = A["T"].round(-2).where(~A["T"].between(840, 860), 850)
A.drop(columns=["ex"]).to_pickle(O + "spb_records.pkl")

# ---------- 1. per temperature: B, zT_max, headroom of the best samples
rows = []
for T in [300, 400, 500, 600, 700, 800, 850, 900]:
    hh = A[A["T"] == T]
    if len(hh) < 20: continue
    top = hh[hh.ZT >= hh.ZT.quantile(0.9)]
    rows.append(dict(T=T, records=len(hh), papers=hh.SID.nunique(), ZT_max_meas=hh.ZT.max(), B_median=hh.B.median(), B_p90=hh.B.quantile(0.9), B_max=hh.B.max(),
                     zTmax_median=hh.zT_max.median(), zTmax_p99=hh.zT_max.quantile(0.99), top10_ZT=top.ZT.median(), top10_zTmax=top.zT_max.median(), top10_headroom=top.headroom.median(),
                     top10_eta=top.eta.median(), top10_eta_opt=top.eta_opt.median(), all_eta=hh.eta.median(), all_eta_opt=hh.eta_opt.median(),
                     top10_muw=top.mu_w.median(), top10_kL=top.kappa_L.median(), kL_p05=hh.kappa_L.quantile(0.05), frac_B_gt_2=(hh.zT_max >= 2).mean(), n_B_gt_2=int((hh.zT_max >= 2).sum()),
                     papers_B_gt_2=hh[hh.zT_max >= 2].SID.nunique()))
PT = pd.DataFrame(rows); PT.to_csv(O + "spb_by_T.csv", index=False)
pd.set_option("display.width", 250); print(PT.round(3).to_string(index=False))

# ---------- 2. design targets at 800 and 900 K
tg = []
for T in [800, 900]:
    hh = A[A["T"] == T]; top = hh[hh.ZT >= hh.ZT.quantile(0.9)]
    muw, kl = top.mu_w.median(), top.kappa_L.median(); kl_lo = hh.kappa_L.quantile(0.05)
    for z in [1.5, 2.0, 2.5]:
        Bt = B_for(z); sE0 = lambda mu: (KE * 1e-6) ** 2 * sE0_per_mu(T) * mu * 1e-4 * T
        tg.append(dict(T=T, zT_target=z, B_needed=Bt, kL_needed_at_top_muw=sE0(muw) / Bt, top_muw=muw, top_kL=kl,
                       muw_needed_at_top_kL=Bt * kl / sE0(1.0), muw_needed_at_kL_p05=Bt * kl_lo / sE0(1.0), kL_p05=kl_lo,
                       share_records_reaching=(hh.B >= Bt).mean(), papers_reaching=hh[hh.B >= Bt].SID.nunique()))
TG = pd.DataFrame(tg); TG.to_csv(O + "spb_targets.csv", index=False); print(TG.round(3).to_string(index=False))

# ---------- 3. same-paper decomposition of dopant effects: carrier tuning vs quality factor
def zt_eta_B(eta, B):
    s = np.interp(eta, ETA, s_tab); l = np.interp(eta, ETA, l_tab); f = np.log1p(np.exp(eta)); return s ** 2 * f * B / (1 + l * f * B)
dec = []
for T in [600, 800]:
    hh = A[(A["T"] == T) & (A.ph_frac == 0)]
    pr = hh[hh.nd == 0].groupby("SID")[["eta", "B", "ZT", "mu_w", "kappa_L"]].median()
    for r in hh[hh.nd >= 1].itertuples():
        if r.SID not in pr.index: continue
        p = pr.loc[r.SID]
        z00, z11 = zt_eta_B(p.eta, p.B), zt_eta_B(r.eta, r.B)
        c1 = np.log(zt_eta_B(r.eta, p.B) / z00); q1 = np.log(z11 / zt_eta_B(r.eta, p.B))   # carrier first
        q2 = np.log(zt_eta_B(p.eta, r.B) / z00); c2 = np.log(z11 / zt_eta_B(p.eta, r.B))   # quality first
        key = "+".join(sorted(r.ex)) if isinstance(r.ex, dict) else "?"
        dec.append(dict(T=T, SID=r.SID, sample_id=r.sample_id, dopants=key, nd=r.nd, x=sum(r.ex.values()), lnZT=np.log(r.ZT / p.ZT), carrier=(c1 + c2) / 2, quality=(q1 + q2) / 2,
                        dln_muw=np.log(r.mu_w / p.mu_w), dln_kL=-np.log(r.kappa_L / p.kappa_L), deta=r.eta - p.eta, eta_pr=p.eta, eta_opt_pr=eta_opt(p.B)))
DC = pd.DataFrame(dec); DC.to_csv(O + "spb_decomposition_samples.csv", index=False)
print("\nsamples", len(DC), "papers", DC.SID.nunique(), "| pristine eta median", DC.drop_duplicates("SID").eta_pr.median().round(2), "eta_opt", DC.drop_duplicates("SID").eta_opt_pr.median().round(2))
def summ(g):
    return pd.Series(dict(samples=len(g), papers=g.SID.nunique(), ZT_ratio=np.exp(g.lnZT.median()), carrier=np.exp(g.carrier.median()), quality=np.exp(g.quality.median()),
                          muw_ratio=np.exp(g.dln_muw.median()), kL_ratio=np.exp(-g.dln_kL.median()), deta=g.deta.median(),
                          share_carrier=(g.carrier.abs() / (g.carrier.abs() + g.quality.abs())).median()))
S1 = DC[DC.nd == 1].groupby(["T", "dopants"]).apply(summ).reset_index(); S1 = S1[S1.papers >= 3]
S2 = DC[DC.nd >= 2].groupby(["T", "dopants"]).apply(summ).reset_index(); S2 = S2[S2.papers >= 2]
AL = DC.groupby(["T", "nd"]).apply(summ).reset_index()
pd.concat([S1.assign(kind="single"), S2.assign(kind="multi"), AL.assign(kind="all", dopants=AL.nd.map(lambda n: f"all n={n}"))]).to_csv(O + "spb_decomposition.csv", index=False)
print(S1.round(2).to_string(index=False)); print(S2.round(2).to_string(index=False)); print(AL.round(2).to_string(index=False))
# composites: second phase vs same-paper host
cp = []
for T in [800, 850, 900]:
    hh = A[A["T"] == T]
    for sid, g in hh.groupby("SID"):
        base = g[g.ph_frac == 0]; comp = g[g.ph_frac > 0]
        if len(base) == 0 or len(comp) == 0: continue
        b = base.loc[base.ZT.idxmax()]
        for r in comp.itertuples():
            z00, z11 = zt_eta_B(b.eta, b.B), zt_eta_B(r.eta, r.B)
            car = (np.log(zt_eta_B(r.eta, b.B) / z00) + np.log(z11 / zt_eta_B(b.eta, r.B))) / 2; qua = (np.log(z11 / zt_eta_B(r.eta, b.B)) + np.log(zt_eta_B(b.eta, r.B) / z00)) / 2
            cp.append(dict(T=T, SID=sid, ph=r.ph, ph_class=r.ph_class, frac=r.ph_frac, lnZT=np.log(r.ZT / b.ZT), lnB=np.log(r.B / b.B), dln_muw=np.log(r.mu_w / b.mu_w), dln_kL=-np.log(r.kappa_L / b.kappa_L), deta=r.eta - b.eta,
                           carrier=car, quality=qua, ztmax_gain=np.log(ztmax(r.B) / ztmax(b.B))))
CP = pd.DataFrame(cp); CP.to_csv(O + "spb_composites.csv", index=False)
ex = lambda x: np.exp(x.median())
CS = CP.groupby("T").agg(n=("SID", "size"), papers=("SID", "nunique"), ZT=("lnZT", ex), carrier=("carrier", ex), quality=("quality", ex), B=("lnB", ex), muw=("dln_muw", ex), kL=("dln_kL", lambda x: np.exp(-x.median())), ztmax_gain=("ztmax_gain", ex), deta=("deta", "median"))
g8 = CP[CP["T"].isin([800, 850])]; CS.loc["800-850"] = [len(g8), g8.SID.nunique(), ex(g8.lnZT), ex(g8.carrier), ex(g8.quality), ex(g8.lnB), ex(g8.dln_muw), np.exp(-g8.dln_kL.median()), ex(g8.ztmax_gain), g8.deta.median()]
CS.to_csv(O + "spb_composites_summary.csv"); print("\ncomposites vs best host of same paper:\n", CS.round(2))
