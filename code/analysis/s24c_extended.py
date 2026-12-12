"""Extended data (300-900 K): corrected dataset, candidate search at 900 K (repeated at 873 K for Table 4 by s56), Box-Behnken
response surfaces on the model (Eq 1, Fig. 5), paper-grouped residual quantiles at 850-900 K for the calibrated intervals."""
import re, os, json, numpy as np, pandas as pd, xgboost as xgb, warnings; warnings.filterwarnings("ignore")
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers, ghost_elements
from pymatgen.core import Composition
from itertools import combinations, product
O = "paper/results/v16/"; os.makedirs(O, exist_ok=True)
# ------------------------------------------------------------------ 1. corrected extended dataset
A = pd.read_pickle("paper/results/v9/snte_300_900_phases.pkl").copy()
n0, p0 = len(A), A.SID.nunique()
m = A.SID == "51254"; A.loc[m, "comp"] = A.loc[m, "comp"].str.replace("Gd", "Ge"); A.loc[m, "raw"] = A.loc[m, "raw"].str.replace("Gd", "Ge")
m = A.SID == "13043"; A.loc[m, "comp"] = A.loc[m, "comp"].str.replace("ZdS", "ZnS"); A.loc[m, "raw"] = A.loc[m, "raw"].str.replace("ZdS", "ZnS")
A = A[~A.comp.str.contains("Graphene")].reset_index(drop=True)
def snte_like(f):
    try: d = Composition(f).fractional_composition.as_dict()
    except Exception: return False
    return d.get("Sn", 0) + d.get("Te", 0) >= 0.6
def phase(s):
    s0 = str(s).replace(" ", "").replace("𝛽-", "").replace("β-", "").replace("–", "-")
    mm = re.search(r"[-+]([\d.]+)%([A-Z][A-Za-z0-9.]*)", s0)
    if mm and len(Composition(mm.group(2)).elements) > 1: return float(mm.group(1)) / 100, mm.group(2)
    groups = re.findall(r"\(([^()]+)\)([\d.]*)", s0)
    if groups:
        outside = re.sub(r"\(([^()]+)\)([\d.]*)", "", s0); units = []
        if outside and re.search(r"[A-Z]", outside): units.append((outside, 1.0))
        for g, n in groups: units.append((g, float(n) if n else 1.0))
        hosts = [u for u in units if snte_like(u[0])]
        others = [u for u in units if not snte_like(u[0]) and len(Composition(u[0]).elements) > 1 and ({str(e) for e in Composition(u[0]).elements} & {'Te', 'Se', 'S', 'O', 'Cl', 'Br', 'I', 'C', 'N', 'Sb', 'Bi'})]
        others = [u for u in others if {str(e) for e in Composition(u[0]).elements} not in ({'Pb', 'Te'}, {'Ge', 'Te'})]
        if hosts and others:
            ph = max(others, key=lambda u: u[1]); return ph[1] / (sum(u[1] for u in hosts) + sum(u[1] for u in others)), ph[0]
    return 0.0, None
def pclass(ph):
    if ph is None: return "none"
    el = {str(e) for e in Composition(ph).elements}
    if "Cu" in el: return "Cu"
    if "Ag" in el: return "Ag"
    if el & {"Mn", "Cd", "Zn", "Pb", "Ge", "Mg", "Ca", "Sr", "Pr"}: return "M2+"
    if el & {"Bi", "Sb", "In"}: return "M3+"
    return "other"
for sid in ["51254", "13043"]:
    m = A.SID == sid; P_ = A.loc[m, "raw"].map(phase)
    A.loc[m, "ph_frac"] = [p[0] for p in P_]; A.loc[m, "ph"] = [p[1] for p in P_]; A.loc[m, "ph_class"] = A.loc[m, "ph"].map(pclass)
# SnTe with 5 mol% Cu2Te, digitized as total formulas (doi:10.1021/acssuschemeng.3c00929): second-phase features as for the database composites
m = (A.SID == "N:10.1021/acssuschemeng.3c00929") & A.comp.str.contains("Cu0.10"); A.loc[m, "ph_frac"] = 0.05; A.loc[m, "ph"] = "Cu2Te"; A.loc[m, "ph_class"] = "Cu"
FR = {}
def fr(f):
    if f not in FR: FR[f] = {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
    return FR[f]
A["ex"] = [{k: v for k, v in fr(f).items() if k not in ("Sn", "Te")} for f in A.comp]; A["nd"] = A.ex.map(len)
A.to_pickle(O + "snte_300_900_corrected.pkl")
stats = dict(records_before=n0, papers_before=p0, records=len(A), papers=A.SID.nunique(), elements=len({e for f in A.comp for e in fr(f)}),
             records_13043_restored=int((A.SID == "13043").sum()), papers_900K=int(A[A["T"] >= 873].SID.nunique()))
print(stats); print(A[A.SID == "13043"][["comp", "ph_frac", "ph_class"]].drop_duplicates().tail(5).to_string())
CL = ["Cu", "Ag", "M2+", "M3+", "other"]
ELS = sorted({e for f in A.comp for e in fr(f)} | ghost_elements(A)); Tv = A["T"].values; isrev = (A.src == "review").values
XE = np.array([[fr(f).get(e, 0) for e in ELS] for f in A.comp])
X3 = np.c_[XE, Tv, isrev, A.ph_frac.values, np.array([(A.ph_class == c).values for c in CL]).T.astype(float)]
Y = {"ZT": A.ZT.values, "S": A.S.values, "logsig": np.log10(A.sigma.clip(lower=1e-3)).values, "kappa": A.kappa.values}
mk = lambda s: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=s)
pid = arch(A.SID.unique()); hasph = (A.ph_class != "none").values
def boot(B, targets=("ZT",), seed0=100):
    out = []
    for b in range(B):
        bs = np.random.default_rng(seed0 + b).choice(pid, len(pid), replace=True); w = pd.Series(bs).value_counts()
        idx = np.where(A.SID.isin(w.index).values)[0]; sw = pd.Series(A.SID.values[idx]).map(w).values
        out.append({t: mk(b).fit(X3[idx], Y[t][idx], sample_weight=sw) for t in targets})
    return out
def feat(cc, T, rev, ph=None, f=0.0):
    tot = sum(v for k, v in cc.items()); host = {"Sn": 1 - tot, "Te": 1.0}; host.update(cc); c = Composition(host)
    if ph: c = c * (1 - f) + Composition(ph) * f
    d = c.fractional_composition.as_dict(); cl = {"Cu2Te": "Cu", "Cu2Se": "Cu", "AgCuTe": "Cu", "AgSbTe2": "Ag", "AgBiTe2": "Ag", "MnTe": "M2+", "CdSe": "M2+", "Bi2Te3": "M3+"}.get(ph, "none") if ph else "none"
    return [d.get(e, 0) for e in ELS] + [T, rev, f if ph else 0.0, *[float(cl == k) for k in CL]]
# ------------------------------------------------------------------ 2. candidate search at 900 K (15 bootstrap models)
dop = A.nd.values > 0; EL = [e for e in ELS if e not in ("Sn", "Te", "Pb")]; xs = {}
for e in EL:
    v = np.array([2 * d[e] for d in A[dop & ~hasph].ex if e in d]); np_ = A[A.ex.map(lambda d: e in d).values].SID.nunique()
    if np_ >= 3 and len(v) >= 5: xs[e] = np.unique(np.round(np.quantile(v, [0.25, 0.5, 0.75, 0.95]), 3))
tot_max = np.quantile([2 * sum(d.values()) for d in A[dop & ~hasph].ex], 0.95)
seen = {}
for sid, d in zip(A.SID[~hasph], A.ex[~hasph]):
    if 1 <= len(d) <= 3: seen.setdefault(tuple(sorted(d)), set()).add(sid)
cands = [{e: a} for e in xs for a in xs[e] if len(seen.get((e,), ())) >= 3]
for e1, e2 in combinations(sorted(xs), 2):
    if len(seen.get((e1, e2), ())) >= 2: cands += [{e1: a, e2: b} for a in xs[e1] for b in xs[e2] if a + b <= tot_max]
for t3 in combinations(sorted(xs), 3):
    if len(seen.get(t3, ())) >= 2: cands += [{t3[0]: a, t3[1]: b, t3[2]: c} for a in xs[t3[0]] for b in xs[t3[1]] for c in xs[t3[2]] if a + b + c <= tot_max]
cands = [{}] + cands; print("candidate hosts:", len(cands), "Mn grid:", xs.get("Mn"), "Sb grid:", xs.get("Sb"))
SCEN = {"none": (None, 0), "5% Cu2Te": ("Cu2Te", 0.05), "5% AgSbTe2": ("AgSbTe2", 0.05), "5% MnTe": ("MnTe", 0.05), "3% Bi2Te3": ("Bi2Te3", 0.03)}
keys = [(T, i, sc, rev) for T in [800, 850, 900] for i in range(len(cands)) for sc in SCEN for rev in (0, 1)]
F = np.array([feat({k: v / 2 * 2 for k, v in cands[i].items()}, T, rev, *SCEN[sc]) for T, i, sc, rev in keys])
M15 = boot(15); P = np.array([m_["ZT"].predict(F) for m_ in M15])
host = lambda cc: "+".join(f"{k}{cc[k]:.3g}" for k in sorted(cc)) or "SnTe"
C = pd.DataFrame([dict(T=T, host=host(cands[i]), elements="+".join(sorted(cands[i])) or "SnTe", papers=len(seen.get(tuple(sorted(cands[i])), ())) if cands[i] else None,
                       scenario=sc, best_reported=rev, ZT=P[:, j].mean(), lo=np.quantile(P[:, j], .1), hi=np.quantile(P[:, j], .9)) for j, (T, i, sc, rev) in enumerate(keys)])
C.to_csv(O + "search_candidates.csv", index=False)
hosts = C[(C["T"] == 900) & (C.best_reported == 1)].sort_values("ZT", ascending=False).drop_duplicates("elements").head(7).host.tolist(); print("hosts:", hosts)
def parse(h):
    if h == "SnTe": return {}
    return {re.match(r"[A-Z][a-z]?", p).group(0): float(re.sub(r"^[A-Z][a-z]?", "", p)) for p in h.split("+")}
PH = ["Cu2Te", "Cu2Se", "AgCuTe", "AgSbTe2", "AgBiTe2", "MnTe", "CdSe", "Bi2Te3"]
keys2 = [(T, h, ph, f) for T in [850, 900] for h in hosts for ph in [None] + PH for f in ([0] if ph is None else [0.02, 0.03, 0.05, 0.07, 0.10])]
F2 = np.array([feat(parse(h), T, 1, ph, f) for T, h, ph, f in keys2]); P2 = np.array([m_["ZT"].predict(F2) for m_ in M15])
PO = pd.DataFrame([dict(T=T, host=h, phase=ph or "none", frac=f, ZT=P2[:, i].mean(), lo=np.quantile(P2[:, i], .1), hi=np.quantile(P2[:, i], .9)) for i, (T, h, ph, f) in enumerate(keys2)])
PO.to_csv(O + "phase_opt.csv", index=False)
SOL = {"Mn": 0.15, "Cd": 0.03, "Hg": 0.03}
typ = C[(C.scenario == "none") & (C.best_reported == 0)]; p9 = PO[PO["T"] == 900].copy(); p9["el"] = p9.host.str.replace(r"[0-9.]", "", regex=True); rows = []
for el, g in p9.groupby("el"):
    ga = g[g.phase.isin(["AgSbTe2", "AgBiTe2", "AgCuTe", "Cu2Te", "Cu2Se"])]; h = ga.sort_values("ZT").iloc[-1].host; gh = g[g.host == h]
    a = gh[gh.phase.isin(ga.phase.unique())].sort_values("ZT").iloc[-1]; mn = gh[gh.phase == "MnTe"].sort_values("ZT").iloc[-1]
    t9 = typ[(typ.host == h) & (typ["T"] == 900)].iloc[0]; above = [k for k, v in parse(h).items() if k in SOL and v > SOL[k]]
    rows.append(dict(host=h, papers=int(t9.papers), typical900=t9.ZT, agcu_phase=a.phase, agcu_frac=a.frac, agcu=a.ZT, agcu_lo=a.lo, agcu_hi=a.hi,
                     mnte_frac=mn.frac, mnte=mn.ZT, mnte_lo=mn.lo, mnte_hi=mn.hi, above_solubility=",".join(above)))
T3 = pd.DataFrame(rows).sort_values("agcu", ascending=False); T3.to_csv(O + "table3.csv", index=False); print(T3.round(2).to_string(index=False))
s0 = typ[typ.host == "SnTe"].set_index("T").ZT; print("pristine typical 800/900:", s0.round(2).to_dict())
lad = {}
for T in [800, 900]:
    h = C[C["T"] == T]; bp = (PO[(PO["T"] == T) & (PO.phase != "none")] if T == 900 else h[(h.best_reported == 1) & (h.scenario != "none")]).sort_values("ZT").iloc[-1]
    ty = h[(h.scenario == "none") & (h.best_reported == 0)].sort_values("ZT").iloc[-1]
    lad[T] = dict(pristine=s0.loc[T], typical_best=ty.ZT, typical_best_host=ty.host, phase_best=bp.ZT, phase_lo=bp.lo, phase_hi=bp.hi, phase_host=bp.host,
                  measured_max=A[A["T"] == T].ZT.max())
print(lad); json.dump({str(k): {kk: (float(vv) if not isinstance(vv, str) else vv) for kk, vv in v.items()} for k, v in lad.items()}, open(O + "ladder.json", "w"), indent=1)
json.dump(stats, open(O + "data_stats.json", "w"), indent=1)
# ------------------------------------------------------------------ 3. Box-Behnken design on the model (873 K, typical laboratory)
LV = {"Mn": (0.09, 0.12, 0.15), "Sb": (0.03, 0.06, 0.09), "AgSbTe2": (0.0, 0.05, 0.10)}
def uncode(a, b, c): return LV["Mn"][1] + a * 0.03, LV["Sb"][1] + b * 0.03, LV["AgSbTe2"][1] + c * 0.05
BBD = np.array([p for p in product([-1, 0, 1], repeat=3) if sum(abs(np.array(p))) == 2] + [(0, 0, 0)] * 3, float)
def F_of(codes, T=873, rev=0):
    out = []
    for a, b, c in codes:
        mn, sb, f = uncode(a, b, c); out.append(feat({"Mn": mn, "Sb": sb}, T, rev, "AgSbTe2" if f > 1e-9 else None, f))
    return np.array(out)
def quad_X(Z):
    a, b, c = Z.T; return np.c_[np.ones(len(Z)), a, b, c, a * b, a * c, b * c, a ** 2, b ** 2, c ** 2]
TERMS = ["b0", "Mn", "Sb", "AgSbTe2", "Mn×Sb", "Mn×AgSbTe2", "Sb×AgSbTe2", "Mn²", "Sb²", "AgSbTe2²"]
M30 = boot(30, targets=("ZT", "S", "logsig", "kappa"), seed0=300)
G1 = np.linspace(-1, 1, 9); GRID = np.array(list(product(G1, G1, G1)))
FB, FG = F_of(BBD), F_of(GRID); coef, adeq = [], []
for b, m_ in enumerate(M30):
    for t in ["ZT", "S", "logsig", "kappa"]:
        yb = m_[t].predict(FB); beta = np.linalg.lstsq(quad_X(BBD), yb, rcond=None)[0]
        yg = m_[t].predict(FG); yq = quad_X(GRID) @ beta
        coef.append(dict(model=b, target=t, **dict(zip(TERMS, beta)))); adeq.append(dict(model=b, target=t, R2_quad_vs_model=1 - ((yg - yq) ** 2).sum() / ((yg - yg.mean()) ** 2).sum()))
CO = pd.DataFrame(coef); AD = pd.DataFrame(adeq); CO.to_csv(O + "rsm_coefficients_boot.csv", index=False)
summ = []
for t, g in CO.groupby("target"):
    for k in TERMS:
        v = g[k].values; summ.append(dict(target=t, term=k, mean=v.mean(), sd=v.std(ddof=1), q05=np.quantile(v, .05), q95=np.quantile(v, .95), z=v.mean() / v.std(ddof=1),
                                          same_sign=max((v > 0).mean(), (v < 0).mean()), supported=bool(np.quantile(v, .05) > 0 or np.quantile(v, .95) < 0)))
SU = pd.DataFrame(summ); SU.to_csv(O + "rsm_summary.csv", index=False)
pd.set_option("display.width", 220); print(SU[SU.target == "ZT"].round(3).to_string(index=False)); print(SU[SU.target == "S"].round(2).to_string(index=False))
print("quadratic vs model surface R2 (median, 10-90%):", AD.groupby("target").R2_quad_vs_model.describe(percentiles=[.1, .5, .9]).round(2).to_string())
AD.to_csv(O + "rsm_adequacy.csv", index=False)
# optimum of the mean quadratic and of the mean model surface within the cube
gb = CO[CO.target == "ZT"][TERMS].mean().values; FINE = np.array(list(product(np.linspace(-1, 1, 41), np.linspace(-1, 1, 41), np.linspace(-1, 1, 21))))
yq = quad_X(FINE) @ gb; iq = yq.argmax(); ym = np.mean([m_["ZT"].predict(F_of(GRID)) for m_ in M30], 0); im = ym.argmax()
opt = dict(quad_opt_coded=FINE[iq].tolist(), quad_opt=uncode(*FINE[iq]), quad_ZT=yq[iq], model_opt_coded=GRID[im].tolist(), model_opt=uncode(*GRID[im]), model_ZT=ym[im])
print("optimum:", opt); json.dump({k: (list(map(float, v)) if isinstance(v, (list, tuple)) else float(v)) for k, v in opt.items()}, open(O + "rsm_optimum.json", "w"), indent=1)
# surfaces for the figure: mean model predictions and mean quadratic on a Mn x Sb grid at C = -1, 0, 1
g25 = np.linspace(-1, 1, 25); SF = []
for c in (-1, 0, 1):
    Z = np.array([(a, b, c) for b in g25 for a in g25]); fz = F_of(Z)
    for t in ["ZT", "S"]:
        bt = CO[CO.target == t][TERMS].mean().values; mm_ = np.mean([m_[t].predict(fz) for m_ in M30], 0); qq = quad_X(Z) @ bt
        SF += [dict(target=t, C=c, a=a, b=b, model=v1, quad=v2) for (a, b, _), v1, v2 in zip(Z, mm_, qq)]
pd.DataFrame(SF).to_csv(O + "rsm_surfaces.csv", index=False)
# main-effect and interaction lines with bootstrap bands
g21 = np.linspace(-1, 1, 21); LN = []
specs = [("main", "Mn", lambda v: (v, 0, 0)), ("main", "Sb", lambda v: (0, v, 0)), ("main", "AgSbTe2", lambda v: (0, 0, v))]
specs += [("Sb at C=%d" % c_, "Sb", (lambda c_: (lambda v: (0, v, c_)))(c_)) for c_ in (-1, 0, 1)]
for kind, fac, fn_ in specs:
    Z = np.array([fn_(v) for v in g21]); fz = F_of(Z)
    for t in ["ZT", "S", "kappa", "logsig"]:
        Pm = np.array([m_[t].predict(fz) for m_ in M30]); bt = CO[CO.target == t][TERMS].mean().values; qq = quad_X(Z) @ bt
        LN += [dict(kind=kind, factor=fac, target=t, coded=v, mean=Pm[:, i].mean(), q10=np.quantile(Pm[:, i], .1), q90=np.quantile(Pm[:, i], .9), quad=qq[i]) for i, v in enumerate(g21)]
pd.DataFrame(LN).to_csv(O + "rsm_lines.csv", index=False)
# ------------------------------------------------------------------ 4. paper-grouped residual quantiles of the X3 models at 850-900 K (for calibrated intervals)
res = {t: [] for t in Y}; mT = (Tv >= 850) & (A.nd.values > 0)
for rep in range(3):
    g = A.SID.map(dict(zip(pid, np.random.default_rng(rep).permutation(len(pid)) % 5))).values
    for k in range(5):
        te = g == k
        for t in Y:
            p = mk(rep).fit(X3[~te], Y[t][~te]).predict(X3[te & mT]); res[t] += list(Y[t][te & mT] - p)
CAL = {t: (float(np.quantile(v, .1)), float(np.quantile(v, .9))) for t, v in res.items()}; print("calibration q10/q90 at 850-900 K:", CAL)
json.dump(CAL, open(O + "x3_calibration.json", "w"), indent=1)
