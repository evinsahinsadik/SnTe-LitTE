"""Can a model with the Hall carrier concentration as input be built from the literature data?
(1) Data sufficiency: Hall carrier concentrations (Starrydata2 curves, v13 hall_records) per family and temperature, and their overlap
    with the core SnTe records used by the models.
(2) Feasibility test on the overlap: for core SnTe records with a Hall concentration p at the same temperature, the Fermi level is
    taken from p with a single band mass (the median Hall-derived single-band mass at 300-500 K, 0.38 m_e; Section S3) and combined
    with the paper-grouped out-of-fold prediction of log B (s34, 20 fold assignments) in the single-band relation; a second variant uses
    a temperature-dependent band mass, the median Hall-derived mass of the other papers at the same temperature (leave-paper-out). This is compared,
    on the same records, with the direct ZT model, the physics route (eta and log B predicted) and the eta oracle (eta from the
    measured S). Metrics: within-temperature R^2 and Spearman rho among doped records (temperatures with >= 10 records), mean over
    fold assignments, with a cluster bootstrap over papers for the Hall - physics-route difference (2000 resamples, seed 31).
Run from the workspace root (see RUN_ORDER.md)."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
os.chdir(os.environ.get("SNTE_ROOT", os.getcwd())); sys.path.insert(0, "paper/code")
import r0_common as rc
from s34_physics_general import load, zt, O as O21, NREP
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
O = "paper/results/v32/"; os.makedirs(O, exist_ok=True); MSTAR = 0.38
H = pd.read_csv("paper/results/v13/hall_records.csv"); H = H[H.p_cm3.notna()]
cnt = H.groupby(["host", "T"]).agg(records=("p_cm3", "size"), samples=("sample_id", "nunique"), papers=("SID", "nunique")).reset_index()
tot = H.groupby("host").agg(records=("p_cm3", "size"), samples=("sample_id", "nunique"), papers=("SID", "nunique")).reset_index(); tot["T"] = "all"
d, _ = load("SnTe800"); Z = np.load(O21 + "oof_SnTe800.npz", allow_pickle=True)
core_papers = {"SnTe": d.SID.nunique()}
cnt = pd.concat([tot, cnt], ignore_index=True); cnt["core_papers_SnTe"] = np.where(cnt.host == "SnTe", core_papers["SnTe"], np.nan)
cnt.to_csv(O + "hall_data_counts.csv", index=False)
# ---- overlap with the core SnTe records
h = H[H.host == "SnTe"][["SID", "sample_id", "T", "p_cm3"]].copy(); h["SID"] = h.SID.astype(str)
key = d.SID.astype(str) + "|" + d.sample_id.astype(str) + "|" + d["T"].astype(int).astype(str)
hk = dict(zip(h.SID + "|" + h.sample_id.astype(str) + "|" + h["T"].astype(int).astype(str), h.p_cm3))
p = key.map(hk).values.astype(float); T = d["T"].values.astype(float); y = d.ZT.values
m = Z["dop"] & Z["okB"] & np.isfinite(p)
NC = 4 * np.pi * (2 * MSTAR * rc.me * rc.kB * T / rc.h ** 2) ** 1.5 / 1e6                     # cm^-3 per unit F_1/2
eta_H = np.interp(p / NC, rc._Fh, rc.ETA)
HS = H[(H.host == "SnTe") & H.mstar.notna()].copy(); HS["SID"] = HS.SID.astype(str); sidv = d.SID.values.astype(str)
mT = np.array([HS[(HS["T"] == t) & (HS.SID != s_)].mstar.median() if ok_ else np.nan for t, s_, ok_ in zip(T, sidv, np.isfinite(p))])
NCT = 4 * np.pi * (2 * mT * rc.me * rc.kB * T / rc.h ** 2) ** 1.5 / 1e6
eta_HT = np.interp(p / NCT, rc._Fh, rc.ETA)
Ts = [t for t in np.unique(T[m]) if (m & (T == t)).sum() >= 10]
def wT(pred, mask):
    r2 = [r2_score(y[mask & (T == t)], pred[mask & (T == t)]) for t in Ts]; rho = [spearmanr(y[mask & (T == t)], pred[mask & (T == t)])[0] for t in Ts]
    return np.mean(r2), np.mean(rho)
rows, P = [], {}
for r in range(NREP):
    lB = Z[f"paper|{r}|lB"]; P[r] = {"direct ZT model": Z[f"paper|{r}|ZT"], "physics route (eta, B predicted)": zt(Z[f"paper|{r}|eta"], np.exp(lB)),
                                    "eta from Hall p (fixed band mass), B predicted": zt(eta_H, np.exp(lB)),
                                    "eta from Hall p (T-dependent band mass), B predicted": zt(eta_HT, np.exp(lB)), "eta from measured S (oracle), B predicted": zt(Z["eta"], np.exp(lB))}
    for k, v in P[r].items():
        r2, rho = wT(v, m); rows.append(dict(rep=r, variant=k, R2_withinT=r2, rho_withinT=rho))
R = pd.DataFrame(rows).groupby("variant")[["R2_withinT", "rho_withinT"]].mean().reset_index()
R["records"] = int(m.sum()); R["samples"] = int(pd.Series(d.sample_id.values[m]).nunique()); R["papers"] = int(pd.Series(d.SID.values[m]).nunique()); R["temperatures"] = ",".join(str(int(t)) for t in Ts)
# cluster bootstrap over papers for (Hall - physics route) in within-T R^2
sid = d.SID.values.astype(str); U = np.array(sorted(set(sid[m]))); rng = np.random.default_rng(31); diffs = {"fixed": [], "T": []}
for b in range(2000):
    r = int(rng.integers(NREP)); pick = rng.choice(U, len(U), replace=True); idx = np.concatenate([np.where(m & (sid == u))[0] for u in pick])
    def r2b(v): return np.mean([r2_score(y[idx][T[idx] == t], v[idx][T[idx] == t]) for t in Ts if (T[idx] == t).sum() >= 5])
    ph = r2b(P[r]["physics route (eta, B predicted)"])
    diffs["fixed"].append(r2b(P[r]["eta from Hall p (fixed band mass), B predicted"]) - ph); diffs["T"].append(r2b(P[r]["eta from Hall p (T-dependent band mass), B predicted"]) - ph)
Ri = R.set_index("variant"); R["dR2_vs_physics"] = R.R2_withinT - Ri.loc["physics route (eta, B predicted)", "R2_withinT"]
R["dR2_lo"], R["dR2_hi"], R["P_pos"] = np.nan, np.nan, np.nan
for k, nm in [("fixed", "eta from Hall p (fixed band mass), B predicted"), ("T", "eta from Hall p (T-dependent band mass), B predicted")]:
    dd = np.array(diffs[k]); R.loc[R.variant == nm, ["dR2_lo", "dR2_hi", "P_pos"]] = [np.nanquantile(dd, .025), np.nanquantile(dd, .975), float(np.mean(dd > 0))]
R.to_csv(O + "hall_feasibility.csv", index=False)
pd.set_option("display.width", 250); print(cnt.to_string(index=False)); print(R.round(3).to_string(index=False))
print("Spearman eta_Hall vs eta_S on the overlap: fixed mass", round(spearmanr(eta_H[m], Z["eta"][m])[0], 3), "T-dependent mass", round(spearmanr(eta_HT[m], Z["eta"][m])[0], 3))
