"""Statistical properties of the prospective test (SI Table S10): 7 Table 4 candidates without and with their Ag/Cu-class phase plus pristine
SnTe (15 samples), 15% relative measurement uncertainty in ZT, typical-laboratory predictions at 873 K (v41/table4_checks.csv) taken as true; coverage criterion also evaluated at 50% and at the raw bootstrap-spread coverage (v18/interval_coverage.csv)."""
import json, numpy as np, pandas as pd
from scipy.stats import norm, binom, spearmanr
RAW = round(float(pd.read_csv("paper/results/v18/interval_coverage.csv").set_index("target").raw_coverage["ZT"]), 2)   # coverage of the bootstrap spread
T4 = pd.read_csv("paper/results/v41/table4_checks.csv"); T4 = T4[T4["T"] == 873].reset_index(drop=True)
z0, z1 = T4.typical.values, T4.typical_phase.values; d = z1 - z0; u = 0.15; za = norm.ppf(0.95)
sd = u * np.sqrt(z0 ** 2 + z1 ** 2); per = norm.cdf(d / sd - za)
sdm = np.sqrt((sd ** 2).sum()) / len(d); pmean = norm.cdf(d.mean() / sdm - za)
out = dict(candidates=len(d), gain_range=[round(float(d.min()), 2), round(float(d.max()), 2)], mean_gain=round(float(d.mean()), 3),
           power_per_candidate=[round(float(per.min()), 2), round(float(per.max()), 2)], power_mean_gain=round(float(pmean), 3),
           coverage_ge9_of14={str(p): round(float(binom.sf(8, 14, p)), 3) for p in (0.8, 0.5, RAW)}, coverage_ge12_of14_at_0p8=round(float(binom.sf(11, 14, 0.8)), 3))
rng = np.random.default_rng(71); n = 20000
x_tot = np.array([sum(float(v) for v in __import__("re").findall(r"[\d.]+", h)) for h in T4.host])
cnt = dict(pos0=0, pos1=0, both=0, ge0=0, ge1=0)
for _ in range(n):
    m0 = z0 * (1 + u * rng.standard_normal(len(d))); m1 = z1 * (1 + u * rng.standard_normal(len(d)))
    a0, a1 = spearmanr(m0, z0)[0], spearmanr(m1, z1)[0]; r0, r1 = spearmanr(m0, x_tot)[0], spearmanr(m1, x_tot)[0]
    cnt["pos0"] += a0 > 0; cnt["pos1"] += a1 > 0; cnt["both"] += (a0 > 0) and (a1 > 0); cnt["ge0"] += a0 >= r0; cnt["ge1"] += a1 >= r1
out.update(order_positive_without_phase=round(cnt["pos0"] / n, 3), order_positive_with_phase=round(cnt["pos1"] / n, 3), both_positive=round(cnt["both"] / n, 3),
           model_order_at_least_dopant_order=[round(cnt["ge0"] / n, 3), round(cnt["ge1"] / n, 3)], simulations=n, seed=71)
json.dump(out, open("paper/results/v42/validation_power.json", "w"), indent=1); print(json.dumps(out, indent=1))
