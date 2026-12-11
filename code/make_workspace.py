"""Build a working directory in which the analysis and preparation scripts of SnTe-LitTE run unchanged.

Usage (from the unpacked package):
    python code/make_workspace.py  WORKDIR  [--estm ESTM_DIR]
    cd WORKDIR
    python paper/code/s34_physics_general.py SnTe800 GeTe PbTe Bi2Te3 CoSb3     # etc., see RUN_ORDER.md

The scripts expect the layout used during the study: paper/code, paper/results/<version>, work/ and data/sd/.
This script creates it from the package: code/analysis and code/preparation -> paper/code (one folder),
results/ -> paper/results, and the model-ready input tables in data/model_inputs (stored as CSV with a dtype schema,
restored losslessly to the pickles the scripts read).

ESTM-derived rows (9 of the 39 independent papers; 222 records of the independent test set and 230 records of the extended
300-900 K tables) are not redistributed, because the ESTM data file states no licence. They can be regenerated from the
original ESTM download with code/preparation/s7_external_dbs.py (independent test set) and code/preparation/s11_search900.py,
s14_phases.py and code/analysis/s24c_extended.py (extended tables), and are passed with --estm ESTM_DIR, a folder holding estm_new_rows.csv (columns as in
data/model_inputs/extend_new_rows_noESTM.csv.gz) and estm_snte_300_900_corrected / estm_snte_300_900_phases (CSV + schema,
columns as in the corresponding *_noESTM tables). A single CSV file is accepted for the independent test set alone.
The original row order is restored from the *_order.json key lists. Without ESTM rows, scripts that use the 39 independent
papers (s35, s39, s43, s45) run on the remaining 30 papers, scripts that use the extended data (s24c-s30, s35, s44) run on
3,930 of the 4,160 extended records, and neither reproduces the stored numbers exactly.
"""
import os, sys, json, gzip, shutil, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
MI = os.path.join(PKG, "data", "model_inputs")


def load_table(path):
    """Read a CSV written by save_table and restore dtypes, dict columns and None values exactly."""
    schema = json.load(open(path.replace(".csv.gz", ".schema.json")))
    obj = [c for c, t in schema["dtypes"].items() if t in ("object", "json", "json_nan")]
    df = pd.read_csv(path, dtype={c: str for c in obj}, keep_default_na=False, na_values={c: ([] if c in obj else [""]) for c in schema["dtypes"]}, float_precision="round_trip")
    for c, t in schema["dtypes"].items():
        if t == "json": df[c] = df[c].map(json.loads)
        elif t == "json_nan": df[c] = df[c].map(lambda v: float("nan") if v == "__NAN__" else json.loads(v)).astype(object)
        elif t == "object":
            if c in schema.get("none_cols", []): df[c] = df[c].where(df[c] != "__NONE__", None).astype(object)
        elif t == "bool": df[c] = df[c].astype(str).map({"True": True, "False": False})
        else: df[c] = df[c].astype(t)
    return df[list(schema["dtypes"])]


def save_table(df, path):
    """Write a DataFrame as CSV.gz plus a schema that load_table uses to restore it exactly."""
    out = df.copy(); dtypes, none_cols = {}, []
    for c in df.columns:
        if df[c].dtype == object:
            isd = df[c].map(lambda v: isinstance(v, dict)); isnan = df[c].map(lambda v: isinstance(v, float) and v != v)
            if isd.all(): dtypes[c] = "json"; out[c] = df[c].map(lambda v: json.dumps(v, sort_keys=False))
            elif isd.any() and (isd | isnan).all():                    # dict column with NaN for missing entries
                dtypes[c] = "json_nan"; out[c] = df[c].map(lambda v: json.dumps(v, sort_keys=False) if isinstance(v, dict) else "__NAN__")
            else:
                dtypes[c] = "object"
                if df[c].isna().any(): none_cols.append(c); out[c] = df[c].where(df[c].notna(), "__NONE__")
        else: dtypes[c] = str(df[c].dtype)
    out.to_csv(path, index=False, float_format=None)
    json.dump(dict(dtypes=dtypes, none_cols=none_cols), open(path.replace(".csv.gz", ".schema.json"), "w"), indent=1)


def reorder(D, order_json):
    """restore the original row order from a list of SID|sample_id|T keys"""
    order = json.load(open(order_json)); pos = {k: i for i, k in enumerate(order)}
    key = D.SID.astype(str) + "|" + D.sample_id.astype(str) + "|" + D["T"].astype(str)
    return D.iloc[key.map(lambda k: pos.get(k, len(pos))).argsort(kind="stable")].reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("workdir"); ap.add_argument("--estm", default=None); a = ap.parse_args()
    W = os.path.abspath(a.workdir); os.makedirs(W, exist_ok=True)
    # code: the scripts of code/analysis and code/preparation all go to paper/code (flat, as during the study)
    os.makedirs(os.path.join(W, "paper", "code"), exist_ok=True); seen = set()
    for root, _, files in os.walk(os.path.join(PKG, "code")):
        for f in files:
            if f.endswith(".py") and "__pycache__" not in root:
                assert f not in seen, f; seen.add(f); shutil.copy(os.path.join(root, f), os.path.join(W, "paper", "code", f))
    # stored results; X.pkl.csv.gz (+ X.pkl.schema.json) and X.pkl.npz are restored to the pickles X.pkl that the scripts read,
    # and X.bundle.npz is unpacked into the separate .npz files it holds
    shutil.copytree(os.path.join(PKG, "results"), os.path.join(W, "paper", "results"), dirs_exist_ok=True)
    for root, _, files in os.walk(os.path.join(W, "paper", "results")):
        for f in files:
            if f.endswith(".pkl.csv.gz"): load_table(os.path.join(root, f)).to_pickle(os.path.join(root, f[:-7]))
            elif f.endswith(".pkl.npz"):
                z = np.load(os.path.join(root, f)); keys = json.loads(str(z["__keys__"]))
                pd.to_pickle({(tuple(k) if isinstance(k, list) else k): z[f"a{i}"] for i, k in enumerate(keys)}, os.path.join(root, f[:-4]))
            elif f.endswith(".bundle.npz"):                         # several .npz files of one step in one archive
                z = np.load(os.path.join(root, f)); groups = {}
                for k in z.files: base, arr = k.split("__", 1); groups.setdefault(base, {})[arr] = z[k]
                for base, arrs in groups.items(): np.savez(os.path.join(root, base + ".npz"), **arrs)
    # model-ready inputs
    for fam in ["SnTe", "SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
        d = os.path.join(W, "paper", "results", "families", fam); os.makedirs(d, exist_ok=True)
        load_table(os.path.join(MI, "families", f"{fam}_feats.csv.gz")).to_pickle(os.path.join(d, "feats.pkl"))
        shutil.copy(os.path.join(MI, "families", f"{fam}_feature_names.json"), os.path.join(d, "feature_names.json"))
    os.makedirs(os.path.join(W, "work", "extend"), exist_ok=True); os.makedirs(os.path.join(W, "data", "sd"), exist_ok=True)
    load_table(os.path.join(MI, "starrydata_tab_subset.csv.gz")).to_pickle(os.path.join(W, "work", "starry_tab.pkl"))
    shutil.copy(os.path.join(MI, "starrydata_papers_subset.csv.gz"), os.path.join(W, "data", "sd", "ThermoelectricMaterials_papers.csv.gz"))
    load_table(os.path.join(MI, "extend_all_hosts_SnTe.csv.gz")).to_pickle(os.path.join(W, "work", "extend", "all_hosts.pkl"))
    N = load_table(os.path.join(MI, "extend_new_rows_noESTM.csv.gz"))
    ed = a.estm if (a.estm and os.path.isdir(a.estm)) else None
    fe = os.path.join(ed, "estm_new_rows.csv") if ed else a.estm
    if fe and os.path.exists(fe):
        E = pd.read_csv(fe, dtype={"SID": str, "sample_id": str}, float_precision="round_trip"); E = E[N.columns]
        N = reorder(pd.concat([N, E], ignore_index=True), os.path.join(MI, "extend_new_rows_order.json"))
        for c in N.columns:
            if c in ("anomalous", "in_starry"): N[c] = N[c].astype(str).map({"True": True, "False": False})
    else:
        print("note: no ESTM rows given; the 39-paper independent test will contain 30 papers")
    N.to_pickle(os.path.join(W, "work", "extend", "new_rows.pkl"))
    os.makedirs(os.path.join(W, "paper", "results", "v9"), exist_ok=True); N.to_pickle(os.path.join(W, "paper", "results", "v9", "new_rows.pkl"))
    # small inputs of the cleaning and route steps
    shutil.copy(os.path.join(PKG, "data", "review_peak_points.csv"), os.path.join(W, "paper", "results", "v9", "review_points.csv"))
    shutil.copy(os.path.join(MI, "excluded_sids.json"), os.path.join(W, "work", "excluded_sids.json"))
    os.makedirs(os.path.join(W, "work", "route", "pdfproc"), exist_ok=True)
    shutil.copy(os.path.join(MI, "synthesis_route_labels.csv"), os.path.join(W, "work", "route", "pdfproc", "labels.csv"))
    with gzip.open(os.path.join(MI, "magpie_formulas.json.gz"), "rt") as fh:      # formulas with Magpie features (index only)
        pd.DataFrame(index=pd.Index(json.load(fh))).to_pickle(os.path.join(W, "work", "magpie.pkl"))
    for name, dest in [("snte_300_900_corrected", ("v16", "snte_300_900_corrected.pkl")), ("snte_300_900_phases", ("v9", "snte_300_900_phases.pkl"))]:
        D = load_table(os.path.join(MI, f"{name}_noESTM.csv.gz"))
        fx = os.path.join(ed, f"estm_{name}.csv.gz") if ed else None
        if fx and os.path.exists(fx): D = reorder(pd.concat([D, load_table(fx)[D.columns]], ignore_index=True), os.path.join(MI, f"{name}_order.json"))
        else: print(f"note: no ESTM rows for {name}; {len(D)} records")
        os.makedirs(os.path.join(W, "paper", "results", dest[0]), exist_ok=True); D.to_pickle(os.path.join(W, "paper", "results", *dest))
    print("workspace ready:", W)


if __name__ == "__main__":
    main()
