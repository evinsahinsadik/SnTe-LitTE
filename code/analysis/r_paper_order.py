"""Paper order of release v1.0.0. Papers removed in v1.1.0 (review records that leave the 85 at.% Sn + Te window once the
formula-unit convention is applied) stay in the list without records, so every remaining paper keeps its fold and bootstrap draws."""
import json, numpy as np
_O = json.load(open("paper/results/v16/paper_order_v1.0.0.json"))
def arch(present, key="v16"):
    L = _O[key]; miss = set(present) - set(L); assert not miss, miss
    return np.array(L, dtype=object)
def train_papers(order, gmap, k):
    return np.array([p for p in order if gmap.get(p, -1) != k], dtype=object)
def ghost_elements(A):
    """element columns of v1.0.0 that only the misparsed nanotube label created (N, Ts); kept as empty columns so that the
    column sampling of the tree models is unchanged"""
    try: has = A["raw"].astype(str).str.contains("SWCNT").any() or A["comp"].astype(str).str.contains("SWCNT").any()
    except Exception: has = False
    return {"N", "Ts"} if has else set()
