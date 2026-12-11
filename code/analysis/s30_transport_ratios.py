"""One consistent same-paper set of mu_w, kappa_L and kappa_e ratios per element at 600 and 800 K (Table 3, Figure 3a) and the values
plotted in Figure 3b,c. Pairing as in s27 (pristine = median of the undoped single-phase samples of the same paper)."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "paper/code"); from r0_common import spb
O = "paper/results/v18/"
A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl"); A = A[A.src != "review"].reset_index(drop=True)
rows = []
for T in [600, 800]:
    h = A[A["T"] == T].copy(); eta, muw, kL, B, _ = spb(h.S.values, h.sigma.values, h.kappa.values, float(T))
    h["muw"], h["kL"] = muw, kL; h["ke"] = h.kappa - h.kL
    for sid, g in h.groupby("SID"):
        p = g[(g.nd == 0) & (g.ph_frac == 0)]
        if len(p) == 0: continue
        m0 = p[["muw", "kL", "ke", "kappa"]].median()
        for _, r in g[(g.nd == 1) & (g.ph_frac == 0)].iterrows():
            if r.kL > 0.05 and m0.kL > 0.05:
                rows.append(dict(T=T, el=list(r.ex)[0], SID=sid, muw=r.muw / m0.muw, kL=r.kL / m0.kL, ke=r.ke / m0.ke, kappa=r.kappa / m0.kappa))
K = pd.DataFrame(rows)
KK = K.groupby(["T", "el"]).agg(papers=("SID", "nunique"), samples=("kL", "size"), muw=("muw", "median"), kL=("kL", "median"), ke=("ke", "median"), kappa=("kappa", "median")).reset_index()
KK = KK[(KK.papers >= 2)]; KK.to_csv(O + "transport_ratios.csv", index=False); print(KK.round(2).to_string(index=False))
# ---------------- values plotted in Figure 3 (b: eta and B contributions; c: pristine and optimal eta)
SC = pd.read_csv(O + "spb_sensitivity.csv"); TB = pd.read_csv(O + "threeband_decomposition.csv")
CS = pd.read_csv("paper/results/v10/spb_composites_summary.csv"); DC = pd.read_csv("paper/results/v10/spb_decomposition.csv")
s6 = SC[(SC["T"] == 600) & SC.scattering.str.startswith("acoustic phonon")].iloc[0]; s8 = SC[(SC["T"] == 800) & SC.scattering.str.startswith("acoustic phonon")].iloc[0]
t8 = TB[(TB.Eg == 0.3) & (TB.dE == 0.25) & (TB.r == 1.0)].iloc[0]; p8 = DC[(DC.kind == "all") & (DC["T"] == 800) & (DC.nd == 2.0)].iloc[0]; cs = CS[CS["T"] == "800-850"].iloc[0]
grp = [("Single\n600 K", s6.carrier, s6.quality), ("Single\n800 K", s8.carrier, s8.quality), ("Single 800 K\nthree-band", t8.carrier, t8.quality),
       ("Pairs\n800 K", p8.carrier, p8.quality), ("Second\nphase*", cs.carrier, cs.quality)]
F = pd.read_csv("paper/results/v13/families_spb_by_T.csv")
q = [("SnTe\n600 K", "SnTe", 600), ("SnTe\n800 K", "SnTe", 800), ("GeTe\n600 K", "GeTe", 600), ("PbTe\n600 K", "PbTe", 600)]
pe = [F[(F.host == hh) & (F["T"] == t)].pristine_eta.iloc[0] for _, hh, t in q]; po = [F[(F.host == hh) & (F["T"] == t)].pristine_eta_opt.iloc[0] for _, hh, t in q]
json.dump(dict(pristine_eta=dict(zip([z[0].replace("\n", " ") for z in q], map(float, pe))), eta_opt=dict(zip([z[0].replace("\n", " ") for z in q], map(float, po))),
               bars={g[0].replace("\n", " "): [float(g[1]), float(g[2])] for g in grp}), open(O + "fig3_values.json", "w"), indent=1)
print("Figure 3 values saved", pe, po)
