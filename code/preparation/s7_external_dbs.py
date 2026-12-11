"""Rows from ESTM (Na & Chang 2022) and teMatDb (Ryu et al. 2025) for SnTe papers not in Starrydata2 or our digitized set."""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
from pymatgen.core import Composition
TS = [300, 400, 500, 600, 700, 800]
t = pd.read_pickle("work/starry_tab.pkl"); st = set(t.DOI.dropna().str.lower().str.strip())
mine = {k.split("#")[0].lower() for k in json.load(open("work/extend/digitized/new_papers.json"))}
def fr(f):
    try: return {str(k): v for k, v in Composition(str(f)).fractional_composition.items()}
    except Exception: return None
def snte(f):
    d = fr(f); return d is not None and "Te" in d and d.get("Sn", 0) + d.get("Te", 0) >= 0.85 and 0.6 <= d.get("Sn", 0) / d["Te"] <= 1.6
def grid(T, y):
    T, y = np.asarray(T, float), np.asarray(y, float); o = np.argsort(T); T, y = T[o], y[o]
    return {g: float(np.interp(g, T, y)) for g in TS if T.min() - 5 <= g <= T.max() + 5}
rows = []
# ---- ESTM
E = pd.read_excel("external_dbs/SIMD/dataset/estm.xlsx"); E["doi"] = E.reference.astype(str).str.lower().str.strip().str.replace("https://doi.org/", "", regex=False)
E = E[E.Formula.map(snte) & ~E.doi.isin(st) & ~E.doi.isin(mine)]
for (doi, f), g in E.groupby(["doi", "Formula"]):
    if len(g) < 2: continue
    S = grid(g["temperature(K)"], g["seebeck_coefficient(μV/K)"]); s = grid(g["temperature(K)"], g["electrical_conductivity(S/m)"] / 100); k = grid(g["temperature(K)"], g["thermal_conductivity(W/mK)"]); z = grid(g["temperature(K)"], g.ZT)
    for T in S:
        if T in s and T in k: rows.append(dict(src="ESTM", doi=doi, formula=f, T=T, S=S[T], sigma=s[T], kappa=k[T], ZT_rep=z.get(T)))
# ---- teMatDb
M = pd.read_excel("external_dbs/teMatDb/_tematdb_v1.1.6_metadata-20250514.xlsx", sheet_name="list")
M = M[M.GROUP.astype(str).str.contains("SnTe") | M.BASEMAT.astype(str).str.contains("SnTe")].copy()
M["doi"] = M.DOI.astype(str).str.lower().str.strip().str.replace("https://doi.org/", "", regex=False)
M = M[~M.doi.isin(st) & ~M.doi.isin(mine) & ~M.doi.isin(set(E.doi))]
C = pd.read_csv("external_dbs/teMatDb/data_100_tematdb_csv_converted/tematdb_v1.1.6_completeTEPset.csv")
for _, r in M.iterrows():
    f = str(r.Composition_detailed).split("+")[0].strip()
    if not snte(f): print("skip (family/parse):", r.doi, r.Composition_detailed); continue
    c = C[C.sample_id == r.sample_id]
    if c.empty: print("no curves", r.doi); continue
    a = c[c.tepname == "alpha"]; rho = c[c.tepname == "rho"]; kp = c[c.tepname == "kappa"]; z = c[c.tepname == "ZT"]
    S = grid(a.Temperature, a.tepvalue * 1e6); s = grid(rho.Temperature, 1 / rho.tepvalue / 100); k = grid(kp.Temperature, kp.tepvalue); zz = grid(z.Temperature, z.tepvalue) if len(z) else {}
    note = "composite: " + str(r.Composition_detailed) if "+" in str(r.Composition_detailed) else ""
    for T in S:
        if T in s and T in k: rows.append(dict(src="teMatDb", doi=r.doi, formula=f, T=T, S=S[T], sigma=s[T], kappa=k[T], ZT_rep=zz.get(T), note=note))
R = pd.DataFrame(rows)
R["ZT"] = (R.S * 1e-6) ** 2 * R.sigma * 100 * R["T"] / R.kappa
R["dev"] = (R.ZT - R.ZT_rep).abs() / R.ZT_rep.clip(lower=0.02)
bad = R.ZT_rep.notna() & (R.dev > 0.25)
print("records", len(R), "papers", R.doi.nunique(), "samples", R.groupby(["doi", "formula"]).ngroups, "inconsistent (>25%)", int(bad.sum()))
print(R.groupby(["src", "doi"]).agg(samples=("formula", "nunique"), rec=("T", "size"), bad=("dev", lambda x: int((x > 0.25).sum()))).to_string())
R = R[~bad]; R.to_pickle("paper/results/v9/external_db_rows.pkl")
