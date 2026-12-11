"""Build a tabular dataset from Starrydata thermoelectric curves:
one row per (sample, temperature) with S, sigma, kappa, PF, ZT interpolated
at fixed temperatures (only inside the measured range, no extrapolation)."""
import json, warnings
import numpy as np, pandas as pd
from pymatgen.core import Composition
warnings.filterwarnings("ignore")

TGRID = np.arange(300, 901, 100)
c = pd.read_csv("data/sd/ThermoelectricMaterials_curves.csv.gz")
c = c[c.prop_x == "Temperature"]
keep = {"ZT": "ZT", "Seebeck coefficient": "S", "Electrical conductivity": "sigma",
        "Electrical resistivity": "rho", "Thermal conductivity": "kappa", "Power factor": "PF"}
c = c[c.prop_y.isin(keep)]

rows = {}
for r in c.itertuples():
    try:
        x = np.array(json.loads(r.x), float); y = np.array(json.loads(r.y), float)
    except Exception:
        continue
    if len(x) < 2: continue
    o = np.argsort(x); x, y = x[o], y[o]
    key = (r.SID, r.sample_id)
    d = rows.setdefault(key, {"composition": r.composition, "DOI": r.DOI})
    for T in TGRID:
        if x[0] - 5 <= T <= x[-1] + 5:
            d.setdefault(T, {}).setdefault(keep[r.prop_y], float(np.interp(T, x, y)))

recs = []
for (sid, smp), d in rows.items():
    for T in TGRID:
        if T not in d: continue
        v = d[T]
        if "sigma" not in v and "rho" in v and v["rho"] > 0: v["sigma"] = 1 / v["rho"]
        recs.append(dict(SID=sid, sample_id=smp, composition=d["composition"], DOI=d["DOI"], T=T,
                         S=v.get("S"), sigma=v.get("sigma"), kappa=v.get("kappa"),
                         PF=v.get("PF"), ZT=v.get("ZT")))
df = pd.DataFrame(recs)

def parse(f):
    try:
        comp = Composition(str(f))
        return comp.fractional_composition.formula if comp.num_atoms > 0 else None
    except Exception:
        return None
df["formula"] = df.composition.map(parse)
df = df.dropna(subset=["formula"])
# unit conversions / sanity filters
df["S_uVK"] = df.S * 1e6
df["sigma_Scm"] = df.sigma / 100
df.loc[(df.ZT < 0) | (df.ZT > 3.5), "ZT"] = np.nan
df.loc[(df.kappa <= 0) | (df.kappa > 50), "kappa"] = np.nan
df.loc[df.S_uVK.abs() > 1500, "S_uVK"] = np.nan
df.loc[(df.sigma_Scm <= 0), "sigma_Scm"] = np.nan
df.to_pickle("work/starry_tab.pkl")
print(df.shape, "samples:", df.groupby(["SID", "sample_id"]).ngroups, "papers:", df.SID.nunique())
print(df[["ZT", "S_uVK", "sigma_Scm", "kappa"]].notna().sum())
