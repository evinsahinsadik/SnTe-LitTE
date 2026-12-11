"""Formats the v40 frozen typical-laboratory predictions (s56) into the deposited file SnTe_frozen_predictions_Table4_set.csv:
S in uV/K (1 decimal), sigma = 10**log10(sigma) in S/cm (integer), kappa in W/m/K and ZT (3 decimals); negative values clipped at 0."""
import sys, hashlib, numpy as np, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else "paper/results/v40/frozen_predictions_table4_set.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "SnTe_frozen_predictions_Table4_set.csv"
d = pd.read_csv(src); o = pd.DataFrame()
o["composition"] = d.host; o["second_phase"] = d.second_phase; o["T_K"] = d["T"]
for a, b in [("S_uV_per_K", "S"), ("S_cal10", "S_cal10"), ("S_cal90", "S_cal90")]: o[a] = d[b].clip(lower=0).round(1)
for a, b in [("sigma_S_per_cm", "logsig"), ("sigma_cal10", "logsig_cal10"), ("sigma_cal90", "logsig_cal90")]: o[a] = np.round(10 ** d[b]).astype(int).astype(float)
for a, b in [("kappa_W_per_mK", "kappa"), ("kappa_cal10", "kappa_cal10"), ("kappa_cal90", "kappa_cal90"), ("ZT", "ZT"), ("ZT_cal10", "ZT_cal10"), ("ZT_cal90", "ZT_cal90")]:
    o[a] = d[b].clip(lower=0).round(3)
o.to_csv(out, index=False); print(hashlib.sha256(open(out, "rb").read()).hexdigest())
