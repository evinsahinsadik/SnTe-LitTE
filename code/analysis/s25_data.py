"""Cleaning flow with counts, ZT-consistency threshold sensitivity (10/25/40%), robustness variants of the extended model
(no digitised records, no review points / no best-sample flag), source overlap and independence of the 39 test papers, distribution shift,
digitisation-quality proxy. Run from the workspace root (see RUN_ORDER.md)."""
import json, re, os, sys, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers, ghost_elements
from pymatgen.core import Composition
from itertools import product
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
sys.path.insert(0, "paper/code"); from r0_common import spb, _s, _l, ETA
O = "paper/results/v18/"; os.makedirs(O, exist_ok=True)
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
FR = {}
def fr(f):
    if f not in FR:
        try: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
        except Exception: FR[f] = None
    return FR[f]
sn = lambda d: d is not None and "Te" in d and d.get("Sn", 0) + d.get("Te", 0) >= 0.85 and 0.6 <= d.get("Sn", 0) / d["Te"] <= 1.6
TS = [300, 400, 500, 600, 700, 800, 850, 900]
# ====================================================================== 1. extended dataset, built step by step
EXC = json.load(open("work/excluded_sids.json"))["excluded_SIDs"]
c0 = pd.read_csv("data/sd/ThermoelectricMaterials_curves.csv.gz")
keep = {"ZT": "ZT", "Seebeck coefficient": "S", "Electrical conductivity": "sigma", "Electrical resistivity": "rho", "Thermal conductivity": "kappa"}
c0 = c0[(c0.prop_x == "Temperature") & c0.prop_y.isin(keep)]
flow = []
def note(step, D, src=None):
    flow.append(dict(step=step, records=len(D), papers=D.SID.nunique() if "SID" in D else None))
cS = c0[c0.composition.map(lambda f: fr(f) is not None and "Sn" in fr(f) and "Te" in fr(f))]
flow.append(dict(step="Starrydata2 curves containing Sn and Te", records=None, papers=cS.SID.nunique()))
cS2 = cS[~cS.SID.isin(EXC)]; flow.append(dict(step="excluding 1 paper with calculated values", records=None, papers=cS2.SID.nunique()))
c = cS2[cS2.composition.map(lambda f: sn(fr(f)))]; flow.append(dict(step="composition rule (Sn+Te >= 85 at.%, 0.6 <= Sn/Te <= 1.6)", records=None, papers=c.SID.nunique()))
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
DS = pd.DataFrame(R)
def grid(T, y):
    T, y = np.asarray(T, float), np.asarray(y, float); o = np.argsort(T); T, y = T[o], y[o]
    return {g: float(np.interp(g, T, y)) for g in TS if T.min() - 5 <= g <= T.max() + 5}
xd = pd.read_pickle("paper/results/v9/external_db_rows.pkl"); xdois = set(xd.doi)
E = pd.read_excel("external_dbs/SIMD/dataset/estm.xlsx"); E["doi"] = E.reference.astype(str).str.lower().str.replace("https://doi.org/", "", regex=False).str.strip()
ext = []
zcol = [c_ for c_ in E.columns if c_.lower().startswith("zt")][0]
for (doi, f), g in E[E.doi.isin(xdois)].groupby(["doi", "Formula"]):
    if not sn(fr(f)): continue
    S_ = grid(g["temperature(K)"], g["seebeck_coefficient(μV/K)"]); s_ = grid(g["temperature(K)"], g["electrical_conductivity(S/m)"] / 100); k_ = grid(g["temperature(K)"], g["thermal_conductivity(W/mK)"]); z_ = grid(g["temperature(K)"], g[zcol])
    for T in S_:
        if T in s_ and T in k_: ext.append(dict(SID="N:" + doi, sample_id=doi + "|" + f, comp=f, T=T, S=S_[T], sigma=s_[T], kappa=k_[T], ZTr=z_.get(T), src="ESTM"))
for _, r in xd[xd.src == "teMatDb"].iterrows(): ext.append(dict(SID="N:" + r.doi, sample_id=r.doi + "|" + r.formula, comp=r.formula, T=int(r["T"]), S=r.S, sigma=r.sigma, kappa=r.kappa, ZTr=r.ZT_rep, src="teMatDb"))
NR = pd.read_pickle("paper/results/v9/new_rows.pkl"); NR = NR[(NR.src == "digitized") & (NR.kind == "orig") & ~NR.anomalous]
for _, r in NR.iterrows(): ext.append(dict(SID=r.SID, sample_id=r.sample_id, comp=r.formula, T=int(r["T"]), S=r.S, sigma=r.sigma, kappa=r.kappa, ZTr=np.nan, src="digitized"))
D0 = pd.concat([DS, pd.DataFrame(ext)], ignore_index=True)
RV = pd.read_csv("paper/results/v9/review_points.csv")
def snte_like(f):
    try: d = Composition(f).fractional_composition.as_dict()
    except Exception: return False
    return d.get("Sn", 0) + d.get("Te", 0) >= 0.6
def phase(s):
    s0 = str(s).replace(" ", "").replace("𝛽-", "").replace("β-", "").replace("–", "-")
    mm = re.search(r"[-+]([\d.]+)%([A-Z][A-Za-z0-9.]*)", s0)
    try:
        if mm and len(Composition(mm.group(2)).elements) > 1: return float(mm.group(1)) / 100, mm.group(2)
    except Exception: pass
    groups = re.findall(r"\(([^()]+)\)([\d.]*)", s0)
    if groups:
        try:
            outside = re.sub(r"\(([^()]+)\)([\d.]*)", "", s0); units = []
            if outside and re.search(r"[A-Z]", outside): units.append((outside, 1.0))
            for g, n in groups: units.append((g, float(n) if n else 1.0))
            hosts = [u for u in units if snte_like(u[0])]
            others = [u for u in units if not snte_like(u[0]) and len(Composition(u[0]).elements) > 1 and ({str(e) for e in Composition(u[0]).elements} & {'Te', 'Se', 'S', 'O', 'Cl', 'Br', 'I', 'C', 'N', 'Sb', 'Bi'})]
            others = [u for u in others if {str(e) for e in Composition(u[0]).elements} not in ({'Pb', 'Te'}, {'Ge', 'Te'})]
            if hosts and others:
                ph = max(others, key=lambda u: u[1]); return ph[1] / (sum(u[1] for u in hosts) + sum(u[1] for u in others)), ph[0]
        except Exception: pass
    return 0.0, None
def pclass(ph):
    if ph is None: return "none"
    el = {str(e) for e in Composition(ph).elements}
    if "Cu" in el: return "Cu"
    if "Ag" in el: return "Ag"
    if el & {"Mn", "Cd", "Zn", "Pb", "Ge", "Mg", "Ca", "Sr", "Pr"}: return "M2+"
    if el & {"Bi", "Sb", "In"}: return "M3+"
    return "other"
def build(th, log=False):
    D = D0.copy()
    if log: flow.append(dict(step="interpolated records, all sources (Starrydata2 + ESTM + teMatDb + 27 digitised)", records=len(D), papers=D.SID.nunique()))
    D = D.dropna(subset=["S", "sigma", "kappa"])
    if log: flow.append(dict(step="records with S, sigma and kappa", records=len(D), papers=D.SID.nunique()))
    n = len(D); D = D[(D.kappa > 0) & (D.kappa < 50)]
    if log: flow.append(dict(step="0 < kappa < 50 W/mK", records=len(D), papers=D.SID.nunique(), removed=n - len(D)))
    n = len(D); D = D[(D.sigma > 0) & (D.S.abs() < 1500)]
    if log: flow.append(dict(step="sigma > 0 and |S| < 1500 uV/K", records=len(D), papers=D.SID.nunique(), removed=n - len(D)))
    D["ZT"] = (D.S * 1e-6) ** 2 * D.sigma * 100 * D["T"] / D.kappa
    n = len(D); bad = D.ZTr.notna() & ((D.ZT - D.ZTr).abs() / D.ZTr.clip(lower=0.02) > th); D = D[~bad]
    if log: flow.append(dict(step=f"reported ZT within {int(th*100)}% of S2sigmaT/kappa", records=len(D), papers=D.SID.nunique(), removed=n - len(D)))
    n = len(D); D = D[(D.ZT > 0) & (D.ZT < 3.5)]
    if log: flow.append(dict(step="0 < ZT < 3.5", records=len(D), papers=D.SID.nunique(), removed=n - len(D)))
    n = len(D); D = D.groupby(["SID", "sample_id", "T"], as_index=False).agg(comp=("comp", "first"), S=("S", "mean"), sigma=("sigma", "mean"), kappa=("kappa", "mean"), ZT=("ZT", "mean"), src=("src", "first"))
    if log: flow.append(dict(step="duplicate records (same paper, sample, temperature) averaged", records=len(D), papers=D.SID.nunique(), removed=n - len(D)))
    rv = RV[RV.in_family].copy(); rv["consistent"] = (rv.ZT - rv.ZT_rep).abs() / rv.ZT_rep.clip(lower=0.02) <= th; rv = rv[rv.consistent]
    rvd = pd.DataFrame(dict(SID="R:" + rv.doi, sample_id="R:" + rv.doi + "|" + rv.material, comp=rv.formula, raw=rv.material, T=rv["T"], S=rv.S, sigma=rv.sigma, kappa=rv.kappa, ZT=rv.ZT, src="review"))
    D["raw"] = D.comp; D = pd.concat([D, rvd], ignore_index=True)
    if log: flow.append(dict(step=f"+ peak points from the review (in family, consistent within {int(th*100)}%)", records=len(D), papers=D.SID.nunique(), added=len(rvd)))
    for sid, a, b in [("51254", "Gd", "Ge"), ("13043", "ZdS", "ZnS")]:
        m = D.SID == sid; D.loc[m, "comp"] = D.loc[m, "comp"].str.replace(a, b); D.loc[m, "raw"] = D.loc[m, "raw"].astype(str).str.replace(a, b)
    n = len(D); D = D[~D.comp.astype(str).str.contains("Graphene") & D.comp.map(lambda f: fr(f) is not None)].reset_index(drop=True)
    if log: flow.append(dict(step="corrections (Gd->Ge, ZdS->ZnS), graphene composite removed", records=len(D), papers=D.SID.nunique(), removed=n - len(D)))
    P = D.raw.map(phase); D["ph_frac"] = [p[0] for p in P]; D["ph"] = [p[1] for p in P]; D["ph_class"] = D.ph.map(pclass)
    m = (D.SID == "N:10.1021/acssuschemeng.3c00929") & D.comp.astype(str).str.contains("Cu0.10"); D.loc[m, "ph_frac"] = 0.05; D.loc[m, "ph"] = "Cu2Te"; D.loc[m, "ph_class"] = "Cu"   # digitized Cu2Te composites (as s24c)
    D["ex"] = [{k: v for k, v in fr(f).items() if k not in ("Sn", "Te")} for f in D.comp]; D["nd"] = D.ex.map(len)
    return D
A25 = build(0.25, log=True)
ref = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl"); print("rebuilt 25%:", len(A25), A25.SID.nunique(), "| v16 file:", len(ref), ref.SID.nunique())
FL = pd.DataFrame(flow); FL.to_csv(O + "cleaning_flow_extended.csv", index=False); print(FL.to_string(index=False))
by_src = A25.groupby("src").agg(records=("ZT", "size"), papers=("SID", "nunique")); by_src.to_csv(O + "extended_by_source.csv"); print(by_src)
# ====================================================================== 2. core dataset (Starrydata2, 300-800 K, all four properties)
st = pd.read_pickle("work/starry_tab.pkl"); MAG = pd.read_pickle("work/magpie.pkl")
core_flow = []; T6 = [300, 400, 500, 600, 700, 800]
s = st[st["T"].isin(T6)]; core_flow.append(dict(step="Starrydata2 records at 300-800 K (interpolated)", records=len(s), papers=s.SID.nunique()))
s = s[s.formula.isin(MAG.index)]
s = s[s.formula.map(lambda f: sn(fr(f)) and "Sn" in fr(f))]; core_flow.append(dict(step="SnTe composition rule", records=len(s), papers=s.SID.nunique()))
s = s[~s.SID.isin(EXC)]
full = s[["S_uVK", "sigma_Scm", "kappa", "ZT"]].notna().all(1); s4 = s[full].copy(); core_flow.append(dict(step="records with S, sigma, kappa and reported ZT", records=len(s4), papers=s4.SID.nunique()))
s4["zc"] = (s4.S_uVK * 1e-6) ** 2 * (s4.sigma_Scm * 100) * s4["T"] / s4.kappa; s4["dev"] = (s4.zc - s4.ZT).abs() / s4.ZT.clip(lower=0.02)
def core_at(th):
    x = s4[(s4.dev <= th) & (s4.ZT > 0)].copy(); return x
c25 = core_at(0.25); core_flow.append(dict(step="reported ZT within 25% of S2sigmaT/kappa, ZT > 0", records=len(c25), papers=c25.SID.nunique(), removed=len(s4) - len(c25)))
pd.DataFrame(core_flow).to_csv(O + "cleaning_flow_core.csv", index=False); print(pd.DataFrame(core_flow).to_string(index=False))
print("core dev quantiles:", s4.dev.quantile([.5, .75, .9, .95]).round(3).to_dict(), "| share >10%:", round((s4.dev > .1).mean(), 3), ">40%:", round((s4.dev > .4).mean(), 3))
# ---------------- core analyses at each threshold
def core_feats(x):
    x = x.copy(); x.loc[x.SID.astype(str) == "51254", "formula"] = x.loc[x.SID.astype(str) == "51254", "formula"].str.replace("Gd", "Ge")
    x["ex"] = [{k: v for k, v in fr(f).items() if k not in ("Sn", "Te")} for f in x.formula]; x["nd"] = x.ex.map(len)
    x["main"] = x.ex.map(lambda d: max(d, key=d.get) if d else "none"); x["logsig"] = np.log10(x.sigma_Scm)
    return x.reset_index(drop=True)
def withinT(y, p, t, m):
    r = []
    for T in T6:
        mm = m & (t == T)
        if mm.sum() > 10: r.append(r2_score(y[mm], p[mm]))
    return np.mean(r)
def core_eval(x, reps=5):
    els = sorted({e for f in x.formula for e in fr(f)}); X = np.c_[np.array([[fr(f).get(e, 0) for e in els] for f in x.formula]), x["T"].values]
    out = {}
    for tg, col in [("ZT", "ZT"), ("S", "S_uVK")]:
        y = x[col].values; vals = {"random": [], "paper": []}
        for rep in range(reps):
            for sp in ["random", "paper"]:
                if sp == "random": g = np.random.default_rng(rep).permutation(len(x)) % 5
                else: u = x.SID.unique(); g = x.SID.map(dict(zip(u, np.random.default_rng(rep).permutation(len(u)) % 5))).values
                p = np.zeros(len(x))
                for k in range(5): p[g == k] = mk(rep).fit(X[g != k], y[g != k]).predict(X[g == k])
                vals[sp].append(withinT(y, p, x["T"].values, x.nd.values > 0))
        out[tg + "_random_withinT"] = np.mean(vals["random"]); out[tg + "_paper_withinT"] = np.mean(vals["paper"]); out[tg + "_paper_withinT_sd"] = np.std(vals["paper"], ddof=1)
    # same-paper single dopants at 600 K
    h = x[x["T"] == 600]; rows = []
    for sid, g in h.groupby("SID"):
        pr = g[g.nd == 0]
        if len(pr) == 0: continue
        r0 = pr[["S_uVK", "sigma_Scm", "kappa", "ZT"]].median()
        for _, r in g[g.nd == 1].iterrows(): rows.append((r.S_uVK / r0.S_uVK, r.sigma_Scm / r0.sigma_Scm, r.kappa / r0.kappa, r.ZT / r0.ZT, sid))
    q = np.array([r[:4] for r in rows], float)
    out.update(pairs600=len(rows), papers600=len({r[4] for r in rows}), S_up=(q[:, 0] > 1).mean(), sig_down=(q[:, 1] < 1).mean(), k_down=(q[:, 2] < 1).mean(), ZT_ratio_median=np.median(q[:, 3]))
    return out
CT = []
for th in [0.10, 0.25, 0.40]:
    x = core_feats(core_at(th)); r = core_eval(x); r.update(threshold=th, records=len(x), papers=x.SID.nunique()); CT.append(r); print("core", th, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
pd.DataFrame(CT).to_csv(O + "threshold_core.csv", index=False)
# ====================================================================== 3. extended variants: SPB decomposition, search leaders, response-surface effects
def zt_spb(eta, B):
    s_ = np.interp(eta, ETA, _s); l_ = np.interp(eta, ETA, _l); f0 = np.log1p(np.exp(eta)); return s_ ** 2 * f0 * B / (1 + l_ * f0 * B)
def decomp(A, T=600):
    h = A[(A["T"] == T) & (A.src != "review")].copy(); h["eta"], h["muw"], h["kL"], h["B"], _ = spb(h.S.values, h.sigma.values, h.kappa.values, float(T))
    rows = []
    for sid, g in h.groupby("SID"):
        pr = g[(g.nd == 0) & (g.ph_frac == 0)]
        if len(pr) == 0: continue
        m0 = pr[["S", "sigma", "kappa"]].median(); ep, _, kp, Bp, _ = spb(np.array([m0.S]), np.array([m0.sigma]), np.array([m0.kappa]), float(T)); ep, Bp = ep[0], Bp[0]
        if not np.isfinite(Bp): continue
        z0 = zt_spb(ep, Bp)
        for _, r in g[(g.nd == 1) & (g.ph_frac == 0) & np.isfinite(g.B)].iterrows():
            ed, Bd = r.eta, r.B; car = np.sqrt(zt_spb(ed, Bp) / z0 * zt_spb(ed, Bd) / zt_spb(ep, Bd)); qual = np.sqrt(zt_spb(ep, Bd) / z0 * zt_spb(ed, Bd) / zt_spb(ed, Bp))
            rows.append(dict(SID=sid, ratio=zt_spb(ed, Bd) / z0, carrier=car, quality=qual))
    Rr = pd.DataFrame(rows); return dict(samples=len(Rr), papers=Rr.SID.nunique(), ZT_ratio=Rr.ratio.median(), carrier=Rr.carrier.median(), quality=Rr.quality.median())
CL = ["Cu", "Ag", "M2+", "M3+", "other"]
def design(A, use_flag=True, use_phase=True, B=30):
    ELS = sorted({e for f in A.comp for e in fr(f)} | ghost_elements(A)); rev = (A.src == "review").values.astype(float)
    cols = [np.array([[fr(f).get(e, 0) for e in ELS] for f in A.comp]), A["T"].values[:, None]]
    if use_flag: cols.append(rev[:, None])
    if use_phase: cols += [A.ph_frac.values[:, None], np.array([(A.ph_class == c_).values for c_ in CL]).T.astype(float)]
    X = np.hstack(cols); y = A.ZT.values; pid = A.SID.unique()
    def feat(cc, T, r, ph=None, f=0.0):
        tot = sum(cc.values()); host = {"Sn": 1 - tot, "Te": 1.0}; host.update(cc); c_ = Composition(host)
        if ph and f > 0: c_ = c_ * (1 - f) + Composition(ph) * f
        d = c_.fractional_composition.as_dict(); cl = {"Cu2Te": "Cu", "AgSbTe2": "Ag", "AgBiTe2": "Ag", "MnTe": "M2+"}.get(ph, "none") if (ph and f > 0) else "none"
        v = [d.get(e, 0) for e in ELS] + [T]
        if use_flag: v.append(r)
        if use_phase: v += [f if (ph and f > 0) else 0.0, *[float(cl == k) for k in CL]]
        return v
    M = []
    for b in range(B):
        bs = np.random.default_rng(300 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
        idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
        M.append(mk(b).fit(X[idx], y[idx], sample_weight=sw))
    P = lambda F: np.array([m.predict(np.array(F)) for m in M]).mean(0)
    out = {}
    hosts = {"Bi0.03+Zn0.077": {"Bi": 0.03, "Zn": 0.077}, "Mn0.165": {"Mn": 0.165}, "Mn0.1+Sb0.089": {"Mn": 0.1, "Sb": 0.089}, "Bi0.03+Mn0.1": {"Bi": 0.03, "Mn": 0.1}, "In0.02+Mn0.165": {"In": 0.02, "Mn": 0.165}, "Zn0.077": {"Zn": 0.077}, "Sb0.143+Zn0.077": {"Sb": 0.143, "Zn": 0.077}}
    ty = P([feat(h, 900, 0) for h in hosts.values()]); out["pristine_900_typical"] = P([feat({}, 900, 0)])[0]
    out["best_typical_host"] = list(hosts)[int(ty.argmax())]; out["best_typical_900"] = ty.max()
    if use_phase:
        F = [feat(h, 900, 1 if use_flag else 0, ph, f) for h in hosts.values() for ph in ["AgSbTe2", "Cu2Te", "MnTe"] for f in [0.03, 0.05, 0.07, 0.10]]
        pp = P(F); out["best_phase_900"] = pp.max(); out["best_phase_host"] = list(hosts)[int(pp.argmax()) // 12]
    cen = {"Mn": 0.12, "Sb": 0.06}
    if use_phase:
        z = P([feat(cen, 873, 0, "AgSbTe2", f) for f in [0, 0.05, 0.10]]); out["AgSbTe2_0"], out["AgSbTe2_5"], out["AgSbTe2_10"] = z
    zm = P([feat({"Mn": m, "Sb": 0.06}, 873, 0, "AgSbTe2" if use_phase else None, 0.05 if use_phase else 0) for m in [0.09, 0.15]]); out["Mn_effect"] = zm[1] - zm[0]
    zs = P([feat({"Mn": 0.12, "Sb": sb}, 873, 0, "AgSbTe2" if use_phase else None, 0.05 if use_phase else 0) for sb in [0.03, 0.09]]); out["Sb_effect"] = zs[1] - zs[0]
    if use_phase:
        zi = P([feat({"Mn": 0.12, "Sb": sb}, 873, 0, "AgSbTe2", f) for sb in [0.03, 0.09] for f in [0, 0.10]]); out["SbxAgSbTe2"] = (zi[3] - zi[2]) - (zi[1] - zi[0])
    return out
VAR = []
variants = [("threshold 10%", build(0.10), {}), ("threshold 25% (main)", A25, {}), ("threshold 40%", build(0.40), {}),
            ("without digitised records", A25[A25.src != "digitized"].reset_index(drop=True), {}),
            ("without review peak points and best-sample flag", A25[A25.src != "review"].reset_index(drop=True), dict(use_flag=False)),
            ("best-sample flag removed (review points kept)", A25, dict(use_flag=False)),
            ("without second-phase features", A25, dict(use_phase=False))]
for name, A_, kw in variants:
    r = dict(variant=name, records=len(A_), papers=A_.SID.nunique()); r.update({"dec_" + k: v for k, v in decomp(A_).items()}); r.update(design(A_, **kw))
    VAR.append(r); print(name, {k: (round(v, 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}, flush=True)
pd.DataFrame(VAR).to_csv(O + "robustness_variants.csv", index=False)
# ====================================================================== 4. overlap between sources and independence of the 39 test papers
t = st[["SID", "DOI"]].drop_duplicates("SID"); t["SID"] = t.SID.astype(str); sd_doi = dict(zip(t.SID, t.DOI.astype(str).str.lower()))
A25["doi"] = A25.SID.map(sd_doi).fillna(A25.SID.str.replace(r"^[NR]:", "", regex=True)).str.lower()
by = A25.groupby("doi").src.agg(lambda v: sorted(set(v))); multi = by[by.map(len) > 1]
sd_dup = t[t.DOI.notna()].groupby(t.DOI.str.lower()).SID.nunique(); sd_dup = sd_dup[sd_dup > 1]
NEW = pd.read_pickle("work/extend/new_rows.pkl"); new_dois = set(NEW.SID.str.replace(r"^N:", "", regex=True).str.lower())
core_dois = set(sd_doi[s_] for s_ in c25.SID.astype(str).unique() if s_ in sd_doi)
ov = dict(papers_in_two_sources=len(multi), example=list(multi.items())[:5], starrydata_DOIs_with_several_SIDs=len(sd_dup),
          independent_papers=len(new_dois), independent_in_core=len(new_dois & core_dois), independent_in_starrydata_anywhere=len(new_dois & set(t.DOI.astype(str).str.lower())))
print("overlap:", ov); json.dump({k: (v if not isinstance(v, list) else str(v)) for k, v in ov.items()}, open(O + "overlap.json", "w"), indent=1)
# ====================================================================== 5. distribution shift: 39 independent papers vs core
cf = core_feats(c25); NEWf = NEW[NEW[["S", "sigma", "kappa", "ZT"]].notna().all(1) & ~NEW.anomalous].copy()
NEWf["ex"] = [{k: v for k, v in fr(f).items() if k not in ("Sn", "Te")} for f in NEWf.formula]; NEWf["nd"] = NEWf.ex.map(len)
core_sets = set(cf.ex.map(lambda d: tuple(sorted(d)))); core_els = {e for d in cf.ex for e in d}
ns = NEWf.drop_duplicates("sample_id"); seen_set = ns.ex.map(lambda d: tuple(sorted(d)) in core_sets).mean(); unseen_el = ns.ex.map(lambda d: any(e not in core_els for e in d)).mean()
els = sorted(core_els | {e for d in NEWf.ex for e in d})
vec = lambda df: np.array([[d.get(e, 0) for e in els] for d in df.ex])
from sklearn.neighbors import NearestNeighbors
cs = cf.drop_duplicates("sample_id"); Vc = vec(cs); Vn = vec(ns)
dn = NearestNeighbors(n_neighbors=1).fit(Vc).kneighbors(Vn)[0][:, 0]
dc = []
for sid in cs.SID.unique():
    m = (cs.SID == sid).values
    if m.all() or (~m).sum() == 0: continue
    dc += list(NearestNeighbors(n_neighbors=1).fit(Vc[~m]).kneighbors(Vc[m])[0][:, 0])
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import roc_auc_score
Xa = np.r_[vec(cf), vec(NEWf)]; Xa = np.c_[Xa, np.r_[cf["T"].values, NEWf["T"].values]]; ya = np.r_[np.zeros(len(cf)), np.ones(len(NEWf))]; ga = np.r_[cf.SID.astype(str).values, NEWf.SID.values]
pa = cross_val_predict(RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=0), Xa, ya, cv=GroupKFold(5), groups=ga, method="predict_proba")[:, 1]
shift = dict(new_samples=len(ns), share_element_set_in_core=seen_set, share_with_element_absent_from_core=unseen_el, nn_distance_new_median=float(np.median(dn)), nn_distance_core_leave_paper_out_median=float(np.median(dc)),
             adversarial_AUC=roc_auc_score(ya, pa), ZT600_core_median=float(cf[cf["T"] == 600].ZT.median()), ZT600_new_median=float(NEWf[NEWf["T"] == 600].ZT.median()),
             doped_share_core=float((cs.nd > 0).mean()), doped_share_new=float((ns.nd > 0).mean()), mean_dopants_core=float(cs.nd.mean()), mean_dopants_new=float(ns.nd.mean()),
             years_new=sorted(set(NEW.get("year", pd.Series(dtype=int)).dropna().astype(int))) if "year" in NEW else None)
print("shift:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in shift.items()}); json.dump({k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in shift.items()}, open(O + "shift.json", "w"), indent=1)
# ====================================================================== 6. digitisation-quality proxy: reported vs recomputed ZT
dg = NR[NR[["S", "sigma", "kappa", "ZT"]].notna().all(1)].copy(); dg["zc"] = (dg.S * 1e-6) ** 2 * dg.sigma * 100 * dg["T"] / dg.kappa; dg["dev"] = (dg.zc - dg.ZT).abs() / dg.ZT.clip(lower=0.02)
dq = dict(digitised_records=len(dg), digitised_dev_median=float(dg[dg.ZT > 0.1].dev.median()), digitised_dev_p90=float(dg[dg.ZT > 0.1].dev.quantile(.9)),
          starry_dev_median=float(s4[s4.ZT > 0.1].dev.median()), starry_dev_p90=float(s4[s4.ZT > 0.1].dev.quantile(.9)))
print("digitisation:", dq); json.dump(dq, open(O + "digitisation.json", "w"), indent=1)
