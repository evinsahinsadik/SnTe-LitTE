"""Position of the Fermi level relative to its optimum (single parabolic band) for the doped records with a valid B used in the
error decomposition (s45). For each record the optimal reduced Fermi level at its own B is found numerically; the table gives the median
eta - eta_opt, the share of records more than 1 above the optimum and the median reported ZT per dataset. Run from the workspace root."""
import os, sys, numpy as np, pandas as pd
os.chdir(os.environ.get("SNTE_ROOT", os.getcwd())); sys.path.insert(0, "paper/code")
from s34_physics_general import zt, O as O21
from scipy.optimize import minimize_scalar
rows = []
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    Z = np.load(O21 + f"oof_{fam}.npz", allow_pickle=True); m = Z["dop"] & Z["okB"]
    eta, B, y = Z["eta"][m], np.exp(Z["logB"][m]), Z["ZT"][m]
    opt = np.array([minimize_scalar(lambda e: -zt(np.array([e]), np.array([b]))[0], bounds=(-3, 6), method="bounded").x for b in B])
    d = eta - opt
    rows.append(dict(dataset=fam, records=int(m.sum()), median_eta=np.median(eta), median_eta_minus_opt=np.median(d), share_above_opt_plus1=np.mean(d > 1), median_ZT=np.median(y)))
R = pd.DataFrame(rows); os.makedirs("paper/results/v28", exist_ok=True); R.to_csv("paper/results/v28/eta_position.csv", index=False); print(R.round(3).to_string(index=False))
