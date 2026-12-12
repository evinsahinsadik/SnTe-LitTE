"""Second-phase descriptors (type and fraction) and the search for the highest ZT with composite scenarios."""
import re, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.stats import spearmanr
from itertools import combinations
import sys; sys.path.insert(0, "paper/code")
D = pd.read_pickle("paper/results/v9/snte_300_900.pkl"); D["raw"] = D.comp
RV = pd.read_csv("paper/results/v9/review_points.csv"); RV = RV[RV.in_family & RV.consistent]
rv = pd.DataFrame(dict(SID="R:" + RV.doi, sample_id="R:" + RV.doi + "|" + RV.material, comp=RV.formula, raw=RV.material, T=RV["T"], S=RV.S, sigma=RV.sigma, kappa=RV.kappa, ZT=RV.ZT, src="review"))
A = pd.concat([D, rv], ignore_index=True)
from composite_rules import phase, pclass                      # second-phase rules (release 1.1.0; see composite_rules.py)
P = A.raw.map(phase); A["ph_frac"] = [p[0] for p in P]; A["ph"] = [p[1] for p in P]; A["ph_class"] = A.ph.map(pclass)
print(A.drop_duplicates("sample_id").groupby("ph_class").agg(samples=("sample_id", "size"), papers=("SID", "nunique"), median_frac=("ph_frac", "median")))
print(A[A.ph_class != "none"].drop_duplicates("ph").groupby("ph_class").ph.apply(lambda x: ", ".join(sorted(set(x))[:12])).to_string())
A.to_pickle("paper/results/v9/snte_300_900_phases.pkl")
