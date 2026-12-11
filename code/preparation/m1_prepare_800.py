"""M1 for the SnTe core data at 300-800 K (as m1_prepare.py, with 700 and 800 K added).
usage: python m1_prepare_800.py SnTe
Selection: required host elements present, host elements >= 85 % of atoms, stoichiometry window.
Outputs: paper/results/families/<FAM>800/feats.pkl, feature_names.json, prep_stats.json"""
import sys, os, json, warnings, numpy as np, pandas as pd
from pymatgen.core import Composition, Element
import xgboost as xgb
warnings.filterwarnings("ignore")
FAM = {
    "SnTe":   dict(host=["Sn", "Te"], A="Sn", B="Te", ratio=(0.6, 1.6), Asite=["Sn"], Bsite=["Te"]),
    "GeTe":   dict(host=["Ge", "Te"], A="Ge", B="Te", ratio=(0.6, 1.6), Asite=["Ge"], Bsite=["Te"]),
    "PbTe":   dict(host=["Pb", "Te"], A="Pb", B="Te", ratio=(0.6, 1.6), Asite=["Pb"], Bsite=["Te"]),
    "Bi2Te3": dict(host=["Bi", "Sb", "Te", "Se"], A="Bi", B="Te", ratio=(0.45, 0.9), Asite=["Bi", "Sb"], Bsite=["Te", "Se"]),
    "CoSb3":  dict(host=["Co", "Sb"], A="Co", B="Sb", ratio=(0.2, 0.45), Asite=["Co"], Bsite=["Sb"]),
}
fam = sys.argv[1]; F_ = FAM[fam]; R = f"paper/results/families/{fam}800/"; os.makedirs(R, exist_ok=True)
TS = [300, 400, 500, 600, 700, 800]
allrows = pd.read_pickle("work/starry_tab.pkl"); MAG = pd.read_pickle("work/magpie.pkl")
allrows = allrows[allrows["T"].isin(TS) & allrows.formula.isin(MAG.index)]

def frac(f): return {str(k): v for k, v in Composition(f).fractional_composition.items()}
uf = allrows.formula.unique(); FR = {f: frac(f) for f in uf}
def member(f):
    d = FR[f]
    if not all(e in d for e in [F_["A"] if fam != "Bi2Te3" else "Te"]): return False
    if fam == "Bi2Te3" and not ("Bi" in d or "Sb" in d): return False
    if fam != "Bi2Te3" and not all(e in d for e in F_["host"]): return False
    if sum(d.get(e, 0) for e in F_["host"]) < 0.85: return False
    a = sum(d.get(e, 0) for e in F_["Asite"]); b = sum(d.get(e, 0) for e in F_["Bsite"])
    return b > 0 and F_["ratio"][0] <= a / b <= F_["ratio"][1]
mem = {f: member(f) for f in uf}
s = allrows[allrows.formula.map(mem)].copy()
stats = {"family": fam, "raw_rows": int(len(s)), "raw_samples": int(s.groupby(["SID", "sample_id"]).ngroups), "raw_papers": int(s.SID.nunique())}
full = s[["S_uVK", "sigma_Scm", "kappa", "ZT"]].notna().all(axis=1)
zc = (s.S_uVK * 1e-6) ** 2 * (s.sigma_Scm * 100) * s["T"] / s.kappa
bad = full & ((zc - s.ZT).abs() / s.ZT.clip(lower=0.02) > 0.25)
stats.update(rows_with_all_four=int(full.sum()), rows_failed_consistency=int(bad.sum()))
s = s[~bad & s.ZT.notna() & (s.ZT > 0)].copy()
s["others"] = s.formula.map(lambda f: {k: v for k, v in FR[f].items() if k not in F_["host"]})
s["n_extra"] = s.others.map(len)
s["main_dop"] = s.others.map(lambda d: max(d, key=d.get) if d else "none")
p = pd.read_csv("data/sd/ThermoelectricMaterials_papers.csv.gz")[["SID", "issued"]].drop_duplicates("SID")
p["year"] = pd.to_numeric(p.issued.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
s = s.merge(p[["SID", "year"]], on="SID", how="left")
s = (s.groupby(["SID", "sample_id", "T"], as_index=False)
       .agg(formula=("formula", "first"), composition=("composition", "first"), DOI=("DOI", "first"), others=("others", "first"),
            n_extra=("n_extra", "first"), main_dop=("main_dop", "first"), year=("year", "first"), ZT=("ZT", "mean")))
s["year"] = s.year.fillna(s.year.median())
stats.update(clean_rows=int(len(s)), clean_samples=int(s.groupby(["SID", "sample_id"]).ngroups), clean_papers=int(s.SID.nunique()),
             n_dopant_elements=int(s.loc[s.n_extra > 0, "main_dop"].nunique()), year_min=int(s.year.min()), year_max=int(s.year.max()),
             rows_le2019=int((s.year <= 2019).sum()), rows_ge2020=int((s.year >= 2020).sum()),
             pristine_samples=int(s[s.n_extra == 0].groupby(["SID", "sample_id"]).ngroups),
             single_samples=int(s[s.n_extra == 1].groupby(["SID", "sample_id"]).ngroups),
             multi_samples=int(s[s.n_extra >= 2].groupby(["SID", "sample_id"]).ngroups))
# noise floor
nf = []
for _, d in s.groupby(["formula", "T"]):
    pm = d.groupby("SID").ZT.mean().values
    nf += [abs(a - b) for i, a in enumerate(pm) for b in pm[i + 1:]]
stats.update(noise_pairs=len(nf), noise_median=float(np.median(nf)) if nf else None, noise_mean=float(np.mean(nf)) if nf else None)

props = {"X": lambda e: e.X, "r": lambda e: e.atomic_radius_calculated or e.atomic_radius,
         "mass": lambda e: e.atomic_mass, "row": lambda e: e.row, "group": lambda e: e.group}
def nval(e):
    try: return e.valence[1] + (2 if e.group > 12 else 0)
    except Exception: return e.group if e.group <= 12 else e.group - 10
EA, EB = Element(F_["A"]), Element(F_["B"])
def desc(f):
    d = FR[f]; ex = {k: v for k, v in d.items() if k not in F_["host"]}
    a = sum(d.get(e, 0) for e in F_["Asite"]); b = sum(d.get(e, 0) for e in F_["Bsite"])
    out = {"x_total": sum(ex.values()), "A_B_ratio": a / b if b else 0, "n_dopants": len(ex)}
    for h in F_["host"]: out[f"host_{h}"] = d.get(h, 0)
    for pn, fn in props.items():
        out[f"d{pn}_A"] = sum(v * (float(fn(Element(k))) - float(fn(EA))) for k, v in ex.items())
        out[f"d{pn}_B"] = sum(v * (float(fn(Element(k))) - float(fn(EB))) for k, v in ex.items())
    out["dval_A"] = sum(v * (nval(Element(k)) - nval(EA)) for k, v in ex.items())
    return out
D = pd.DataFrame([desc(f) for f in s.formula])
els = sorted({e for f in s.formula for e in FR[f]})
E = pd.DataFrame([{f"frac_{e}": FR[f].get(e, 0) for e in els} for f in s.formula])

key = set(zip(s.SID, s.sample_id))
g = allrows[allrows.ZT.notna() & ~pd.Series(list(zip(allrows.SID, allrows.sample_id)), index=allrows.index).isin(key)]
gm = xgb.XGBRegressor(n_estimators=300, max_depth=7, learning_rate=0.06, subsample=0.8, colsample_bytree=0.6, min_child_weight=3,
                      tree_method="hist", n_jobs=-1, random_state=0).fit(np.hstack([MAG.loc[g.formula].values, g[["T"]].values]), g.ZT.values)
stats["global_rows"] = int(len(g))
s["prior_ZT"] = gm.predict(np.hstack([MAG.loc[s.formula].values, s[["T"]].values]))
feats = pd.concat([s.reset_index(drop=True), D, E], axis=1)
feats.to_pickle(R + "feats.pkl")
json.dump({"phys": list(D.columns), "elem": list(E.columns)}, open(R + "feature_names.json", "w"))
json.dump(stats, open(R + "prep_stats.json", "w"), indent=1)
print(json.dumps(stats))
