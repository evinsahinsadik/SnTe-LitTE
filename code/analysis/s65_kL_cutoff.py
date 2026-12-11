"""Does the kappa_L <= 0.05 W/m/K cutoff remove a disproportionate number of high-B samples? Extended set."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "paper/code"); from r0_common import spb
A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl"); A = A[A.src != "review"].copy()
A = A[A[["S", "sigma", "kappa"]].notna().all(1)].copy()
eta, muw, kL, B, _ = spb(A.S.values, A.sigma.values, A.kappa.values, A["T"].values.astype(float)); A["kL"], A["B"], A["muw"] = kL, B, muw
out = {}
for T in [600, 800, 850, 900]:
    h = A[A["T"] == T]; cut = h.kL <= 0.05; top = h.ZT >= h.ZT.quantile(0.9); ok = ~cut & np.isfinite(h.B)
    share_B = float((h[ok].B >= 1.09).mean()); worst = float(((h[ok].B >= 1.09).sum() + cut.sum()) / (ok.sum() + cut.sum()))
    B_if_kL05 = h[cut].apply(lambda r: r.B if np.isfinite(r.B) else np.nan, axis=1)
    out[int(T)] = dict(records=int(len(h)), papers=int(h.SID.nunique()), removed=int(cut.sum()), removed_share=float(cut.mean()), removed_papers=int(h[cut].SID.nunique()),
                       removed_share_top10=float(cut[top].mean()), removed_ZT_median=float(h[cut].ZT.median()) if cut.any() else None, kept_ZT_median=float(h[~cut].ZT.median()),
                       share_B109_kept=share_B, share_B109_if_all_removed_count=worst)
    print(T, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[int(T)].items()})
json.dump(out, open("paper/results/v42/kL_cutoff.json", "w"), indent=1)
