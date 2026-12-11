"""Extended-temperature data (300-900 K) and model-based search for the highest ZT."""
import json, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
from scipy.stats import spearmanr
from itertools import combinations
TS = [300, 400, 500, 600, 700, 800, 850, 900]
EXC = json.load(open("work/excluded_sids.json"))["excluded_SIDs"]
c = pd.read_csv("data/sd/ThermoelectricMaterials_curves.csv.gz")
keep = {"ZT": "ZT", "Seebeck coefficient": "S", "Electrical conductivity": "sigma", "Electrical resistivity": "rho", "Thermal conductivity": "kappa"}
c = c[(c.prop_x == "Temperature") & c.prop_y.isin(keep) & ~c.SID.isin(EXC)]
FR = {}
def fr(f):
    if f not in FR:
        try: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
        except Exception: FR[f] = None
    return FR[f]
sn = lambda d: d is not None and "Te" in d and d.get("Sn", 0) + d.get("Te", 0) >= 0.85 and 0.6 <= d.get("Sn", 0) / d["Te"] <= 1.6
c = c[c.composition.map(lambda f: sn(fr(f)))]
rows = {}
for r in c.itertuples():
    try: x = np.array(json.loads(r.x), float); y = np.array(json.loads(r.y), float)
    except Exception: continue
    if len(x) < 2: continue
    o = np.argsort(x); x, y = x[o], y[o]; d = rows.setdefault((r.SID, r.sample_id), {"comp": r.composition})
    for T in TS:
        if x[0] - 5 <= T <= x[-1] + 5: d.setdefault(T, {}).setdefault(keep[r.prop_y], float(np.interp(T, x, y)))
R = []
for (sid, smp), d in rows.items():
    for T in TS:
        if T not in d: continue
        v = d[T]; sig = v.get("sigma") or (1 / v["rho"] if v.get("rho", 0) > 0 else None)
        R.append(dict(SID=str(sid), sample_id=f"{sid}|{smp}", comp=d["comp"], T=T, S=(v.get("S") or np.nan) * 1e6, sigma=(sig or np.nan) / 100, kappa=v.get("kappa"), ZTr=v.get("ZT"), src="Starrydata2"))
D = pd.DataFrame(R)
# external databases at the extended grid
def grid(T, y):
    T, y = np.asarray(T, float), np.asarray(y, float); o = np.argsort(T); T, y = T[o], y[o]
    return {g: float(np.interp(g, T, y)) for g in TS if T.min() - 5 <= g <= T.max() + 5}
xd = pd.read_pickle("paper/results/v9/external_db_rows.pkl"); xdois = set(xd.doi)
E = pd.read_excel("external_dbs/SIMD/dataset/estm.xlsx"); E["doi"] = E.reference.astype(str).str.lower().str.replace("https://doi.org/", "", regex=False).str.strip()
ext = []
for (doi, f), g in E[E.doi.isin(xdois)].groupby(["doi", "Formula"]):
    if not sn(fr(f)): continue
    S_ = grid(g["temperature(K)"], g["seebeck_coefficient(μV/K)"]); s_ = grid(g["temperature(K)"], g["electrical_conductivity(S/m)"] / 100); k_ = grid(g["temperature(K)"], g["thermal_conductivity(W/mK)"]); z_ = grid(g["temperature(K)"], g.ZT)
    for T in S_:
        if T in s_ and T in k_: ext.append(dict(SID="N:" + doi, sample_id=doi + "|" + f, comp=f, T=T, S=S_[T], sigma=s_[T], kappa=k_[T], ZTr=z_.get(T), src="ESTM"))
tm = xd[xd.src == "teMatDb"]                     # teMatDb rows are already at 300-800 K (one sample per paper)
for _, r in tm.iterrows(): ext.append(dict(SID="N:" + r.doi, sample_id=r.doi + "|" + r.formula, comp=r.formula, T=int(r["T"]), S=r.S, sigma=r.sigma, kappa=r.kappa, ZTr=r.ZT_rep, src="teMatDb"))
N = pd.read_pickle("paper/results/v9/new_rows.pkl"); N = N[(N.src == "digitized") & (N.kind == "orig") & ~N.anomalous]
for _, r in N.iterrows(): ext.append(dict(SID=r.SID, sample_id=r.sample_id, comp=r.formula, T=int(r["T"]), S=r.S, sigma=r.sigma, kappa=r.kappa, ZTr=np.nan, src="digitized"))
D = pd.concat([D, pd.DataFrame(ext)], ignore_index=True).dropna(subset=["S", "sigma", "kappa"])
D = D[(D.kappa > 0) & (D.kappa < 50) & (D.sigma > 0) & (D.S.abs() < 1500) & D.comp.map(lambda f: sn(fr(f)))]
D["ZT"] = (D.S * 1e-6) ** 2 * D.sigma * 100 * D["T"] / D.kappa
bad = D.ZTr.notna() & ((D.ZT - D.ZTr).abs() / D.ZTr.clip(lower=0.02) > 0.25); D = D[~bad & (D.ZT > 0) & (D.ZT < 3.5)]
D = D.groupby(["SID", "sample_id", "T"], as_index=False).agg(comp=("comp", "first"), S=("S", "mean"), sigma=("sigma", "mean"), kappa=("kappa", "mean"), ZT=("ZT", "mean"), src=("src", "first"))
D["ex"] = [{k: v for k, v in fr(f).items() if k not in ("Sn", "Te")} for f in D.comp]; D["nd"] = D.ex.map(len)
D.to_pickle("paper/results/v9/snte_300_900.pkl")
print("records", len(D), "papers", D.SID.nunique(), "samples", D.sample_id.nunique())
for T in TS[-3:]:
    h = D[D["T"] == T]; print(T, "K: papers", h.SID.nunique(), "samples", h.sample_id.nunique(), "ZT median %.2f max %.2f" % (h.ZT.median(), h.ZT.max()))
ELS = sorted({e for f in D.comp for e in fr(f)}); X = np.c_[np.array([[fr(f).get(e, 0) for e in ELS] for f in D.comp]), D["T"].values]
y = D.ZT.values; Tv = D["T"].values; pid = D.SID.unique(); doped = (D.nd > 0).values
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
pr = np.zeros(len(D))
for rep in range(3):
    g = D.SID.map(dict(zip(pid, np.random.default_rng(rep).permutation(len(pid)) % 5))).values; q = np.full(len(D), np.nan)
    for k in range(5):
        te = g == k; q[te] = mk(rep).fit(X[~te], y[~te]).predict(X[te])
    pr += q / 3
enr = []
for T in [600, 700, 800, 850, 900]:
    m = (Tv == T) & doped; yy, pp = y[m], pr[m]; n = len(yy)
    r2 = 1 - ((yy - pp) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    for f in [0.1]:
        k = max(1, int(round(f * n))); tt = set(np.argsort(-yy)[:k]); tp = np.argsort(-pp)[:k]
        enr.append(dict(T=T, n=n, papers=D[m].SID.nunique(), R2=r2, rho=spearmanr(yy, pp)[0], precision_top10=len(tt & set(tp)) / k, mean_ZT_picked=yy[tp].mean(),
                        mean_ZT_best10=yy[list(tt)].mean(), median_ZT=np.median(yy), max_ZT=yy.max(), max_pred=pp.max(), best_rank=int(np.where(np.argsort(-pp) == np.argmax(yy))[0][0]) + 1))
En = pd.DataFrame(enr); En.to_csv("paper/results/v9/search900_enrichment.csv", index=False); print(En.round(2).to_string(index=False))
# candidate search, paper-bootstrap ensemble
EL = [e for e in ELS if e not in ("Sn", "Te", "Pb")]; xs = {}
for e in EL:
    v = np.array([2 * d[e] for d in D[doped].ex if e in d]); np_ = D[D.ex.map(lambda d: e in d).values].SID.nunique()
    if np_ >= 3 and len(v) >= 5: xs[e] = np.unique(np.round(np.quantile(v, [0.25, 0.5, 0.75, 0.95]), 3))
tot_max = np.quantile([2 * sum(d.values()) for d in D[doped].ex], 0.95)
seen = {}
for sid, d in zip(D.SID, D.ex):
    if 1 <= len(d) <= 3: seen.setdefault(tuple(sorted(d)), set()).add(sid)
cands = [{e: a} for e in xs for a in xs[e]]
for e1, e2 in combinations(sorted(xs), 2):
    cands += [{e1: a, e2: b} for a in xs[e1] for b in xs[e2] if a + b <= tot_max]
for t3 in combinations(sorted(xs), 3):
    if len(seen.get(t3, ())) == 0: continue
    e1, e2, e3 = t3; cands += [{e1: a, e2: b, e3: c_} for a in xs[e1] for b in xs[e2] for c_ in xs[e3] if a + b + c_ <= tot_max]
def feat(cc, T):
    tot = sum(cc.values()); comp = {"Sn": (1 - tot) / 2, "Te": 0.5}; comp.update({k: v / 2 for k, v in cc.items()})
    return [comp.get(e, 0) for e in ELS] + [T]
TT = [600, 800, 850, 900]; keys = [(T, cc) for T in TT for cc in [{}] + cands]; F = np.array([feat(cc, T) for T, cc in keys])
B = 20; P = np.zeros((B, len(F)))
for b in range(B):
    bs = np.random.default_rng(100 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
    idx = np.where(D.SID.isin(w.index).values)[0]; sw = D.SID.values[idx]; sw = pd.Series(sw).map(w).values
    P[b] = mk(b).fit(X[idx], y[idx], sample_weight=sw).predict(F)
out = []
for i, (T, cc) in enumerate(keys):
    ks = tuple(sorted(cc)); out.append(dict(T=T, n=len(ks), comp="+".join(f"{k}{cc[k]:.3g}" for k in ks) or "pristine", elements="+".join(ks) or "pristine",
                                            total_x=sum(cc.values()), ZT=P[:, i].mean(), lo=np.quantile(P[:, i], 0.1), hi=np.quantile(P[:, i], 0.9), papers_with_combo=len(seen.get(ks, ()))))
C = pd.DataFrame(out); C.to_csv("paper/results/v9/search900_candidates.csv", index=False)
for T in TT:
    h = C[C["T"] == T].sort_values("ZT", ascending=False); p0 = h[h.n == 0].iloc[0]
    sup = h[((h.n > 1) & (h.papers_with_combo >= 2)) | ((h.n == 1) & (h.papers_with_combo >= 3))].drop_duplicates("elements")
    print(f"\n{T} K  pristine {p0.ZT:.2f} | best overall {h.iloc[0].comp} {h.iloc[0].ZT:.2f} (papers {h.iloc[0].papers_with_combo})")
    print(sup.head(10)[["comp", "n", "ZT", "lo", "hi", "papers_with_combo"]].round(2).to_string(index=False))
