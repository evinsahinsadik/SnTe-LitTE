"""Correction of a Starrydata2 transcription error in the model-ready family tables, used by m2_evaluate, m3_dopnet, m4_magpie and
s1_800. In SID 51254 ((SnTe)0.92(MnCd1-yGeyTe2)0.08, doi:10.1039/d3ee02482b) Ge was entered as Gd. The analysis scripts apply the same
correction to the element fractions when they load these tables; here the formula, the dopant dictionary, the main dopant, the
physical descriptors and, for m4, the Magpie features are corrected as well."""
import numpy as np, pandas as pd
from pymatgen.core import Composition, Element

SID = "51254"
PROPS = {"X": lambda e: e.X, "r": lambda e: e.atomic_radius_calculated or e.atomic_radius,
         "mass": lambda e: e.atomic_mass, "row": lambda e: e.row, "group": lambda e: e.group}


def _nval(e):
    try: return e.valence[1] + (2 if e.group > 12 else 0)
    except Exception: return e.group if e.group <= 12 else e.group - 10


def _desc(d, host=("Sn", "Te"), A="Sn", B="Te"):
    """physical descriptors of m1_prepare / m1_prepare_800 for one composition (dict of atomic fractions), SnTe host"""
    EA, EB = Element(A), Element(B); ex = {k: v for k, v in d.items() if k not in host}
    out = {"x_total": sum(ex.values()), "A_B_ratio": d.get(A, 0) / d[B] if d.get(B) else 0, "n_dopants": len(ex)}
    for h in host: out[f"host_{h}"] = d.get(h, 0)
    for pn, fn in PROPS.items():
        out[f"d{pn}_A"] = sum(v * (float(fn(Element(k))) - float(fn(EA))) for k, v in ex.items())
        out[f"d{pn}_B"] = sum(v * (float(fn(Element(k))) - float(fn(EB))) for k, v in ex.items())
    out["dval_A"] = sum(v * (_nval(Element(k)) - _nval(EA)) for k, v in ex.items())
    return out


def fix_gd(d):
    """Return a copy of a SnTe family table with Gd -> Ge in SID 51254 (no change for the other families)."""
    m = d.SID.astype(str) == SID
    if not m.any(): return d
    d = d.copy()
    if "frac_Gd" in d:
        d.loc[m, "frac_Ge"] = d.loc[m, "frac_Ge"] + d.loc[m, "frac_Gd"]; d.loc[m, "frac_Gd"] = 0.0
    for c in ("formula", "composition"):
        if c in d: d.loc[m, c] = d.loc[m, c].astype(str).str.replace("Gd", "Ge")
    if "others" in d: d.loc[m, "others"] = d.loc[m, "others"].map(lambda o: {("Ge" if k == "Gd" else k): v for k, v in o.items()})
    if "main_dop" in d: d.loc[m, "main_dop"] = d.loc[m, "main_dop"].replace("Gd", "Ge")
    if "dX_A" in d:
        for i in d.index[m]:
            for k, v in _desc({str(e): x for e, x in Composition(d.at[i, "formula"]).fractional_composition.items()}).items(): d.at[i, k] = v
    return d


def magpie_rows(formulas):
    """Magpie features (matminer ElementProperty, preset 'magpie', as in the full Magpie table) for formulas missing from it"""
    from matminer.featurizers.composition import ElementProperty
    ep = ElementProperty.from_preset("magpie")
    return pd.DataFrame([ep.featurize(Composition(f)) for f in formulas], index=pd.Index(list(formulas)), columns=ep.feature_labels())
