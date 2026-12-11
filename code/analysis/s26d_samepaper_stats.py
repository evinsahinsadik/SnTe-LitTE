"""Same-paper ratios per element with a random-intercept model (paper as random effect), paper-level cluster-bootstrap
95% intervals, and Benjamini-Hochberg-corrected p values."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM
O = "paper/results/v18/"; out = []
for T in [600, 800]:
    c = pd.read_csv(f"paper/results/snte800/same_paper_changes_{T}.csv"); c["SID"] = c.SID.astype(str)
    for prop, col in [("S", "dS"), ("sigma", "dsig"), ("kappa", "dk"), ("ZT", "dZT")]:
        c["y"] = np.log1p(c[col])
        for e, g in c.groupby("el"):
            if len(g) < 3: continue
            npap = g.SID.nunique(); est, lo, hi, p = np.nan, np.nan, np.nan, np.nan
            if npap >= 2:
                try:
                    m = MixedLM(g.y.values, np.ones((len(g), 1)), groups=g.SID.values).fit(reml=True)
                    est = m.params[0]; se = m.bse[0]; lo, hi = est - 1.96 * se, est + 1.96 * se; p = m.pvalues[0]
                except Exception: pass
            pm = g.groupby("SID").y.mean().values; rng = np.random.default_rng(0)
            bs = [np.mean(rng.choice(pm, len(pm), replace=True)) for _ in range(2000)] if npap >= 2 else [np.nan]
            out.append(dict(T=T, prop=prop, element=e, papers=npap, samples=len(g), ratio_mixed=np.exp(est), lo95_mixed=np.exp(lo), hi95_mixed=np.exp(hi), p_mixed=p,
                            ratio_paper_mean=np.exp(pm.mean()), lo95_boot=np.exp(np.nanquantile(bs, .025)), hi95_boot=np.exp(np.nanquantile(bs, .975)), ratio_sample_median=np.exp(g.y.median())))
R = pd.DataFrame(out)
for (T, prop), g in R.groupby(["T", "prop"]):
    p = g.p_mixed.values; ok = np.isfinite(p); q = np.full(len(p), np.nan)
    if ok.sum():
        o = np.argsort(p[ok]); pr = p[ok][o]; n = ok.sum(); qq = np.minimum.accumulate((pr * n / np.arange(1, n + 1))[::-1])[::-1]; tmp = np.empty(n); tmp[o] = np.minimum(qq, 1); q[ok] = tmp
    R.loc[g.index, "q_BH"] = q
R.to_csv(O + "samepaper_mixed.csv", index=False)
pd.set_option("display.width", 220); print(R[R.prop == "ZT"].round(3).to_string(index=False))
for (T, prop), g in R.groupby(["T", "prop"]): print(T, prop, f"{(g.q_BH < 0.05).sum()}/{g.q_BH.notna().sum()} with q<0.05")
