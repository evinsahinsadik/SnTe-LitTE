"""Strict leave-one-element-out (every sample containing the held-out element is removed from training) for three composition
representations with the same XGBoost settings: element fractions and physical descriptors (m2_evaluate, loeo.csv) and Magpie
descriptors (m4_magpie, magpie.csv), five families at 300-600 K. Within-temperature R^2 and Spearman rho among held-out samples,
MAE, and element-level ranking (Spearman correlation of the measured and predicted best ZT per element at 600 K; 400 K for Bi2Te3).
Run from the workspace root after m2_evaluate.py and m4_magpie.py (see RUN_ORDER.md)."""
import os, pandas as pd
os.chdir(os.environ.get("SNTE_ROOT", os.getcwd())); O = "paper/results/v32/"; os.makedirs(O, exist_ok=True)
rows = []
for fam in ["SnTe", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    L = pd.read_csv(f"paper/results/families/{fam}/loeo.csv"); M = pd.read_csv(f"paper/results/families/{fam}/magpie.csv")
    for feat, lab in [("element fractions", "Element fractions"), ("physical descriptors", "Physical descriptors")]:
        x = L[(L.model == "XGBoost") & (L.features == feat)].iloc[0]
        rows.append(dict(family=fam, features=lab, elements=int(x.n_elements), pairs=int(x.n_pairs), R2_withinT=x.R2_perT, rho_withinT=x.Spearman_perT, MAE=x.MAE, rho_best_element=x.rho_best, rho_mean_element=x.rho_mean))
    x = M[M.split == "LOEO"].iloc[0]
    rows.append(dict(family=fam, features="Magpie", elements=int(L.n_elements.iloc[0]), pairs=int(x.n), R2_withinT=x.R2_perT, rho_withinT=x.Spearman_perT, MAE=x.MAE, rho_best_element=x.rho_best, rho_mean_element=x.rho_mean))
R = pd.DataFrame(rows); R.to_csv(O + "loeo_feature_sets.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
