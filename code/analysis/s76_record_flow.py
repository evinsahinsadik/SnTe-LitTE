"""Accounting of the extended set (SI Section S1): how its 4,160 records divide into the 2,641 core records, the 1,001 records of the
independent test set and the remaining records (850-900 K, review peak points, and Starrydata2 records at 300-800 K outside the core set).
The reasons for the last group (no reported ZT, or a formula without Magpie features) need the full Starrydata2 table built by
preparation/0_build_starrydata_table.py; with the SnTe subset of the working directory they are skipped."""
import json, numpy as np, pandas as pd
A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl")
core = pd.read_pickle("paper/results/families/SnTe800/feats.pkl")
ST = pd.read_pickle("work/starry_tab.pkl")
core = core.merge(ST[["SID", "sample_id", "T", "S_uVK", "sigma_Scm", "kappa"]], on=["SID", "sample_id", "T"], how="left")
core = core[core[["S_uVK", "sigma_Scm", "kappa", "ZT"]].notna().all(1)]
N = pd.read_pickle("work/extend/new_rows.pkl"); N = N[~N.anomalous]; Ni = N[N[["S", "logsig", "kappa", "ZT"]].notna().all(1)]
key = lambda sid, smp, T: sid.astype(str) + "|" + smp.astype(str).str.split("|").str[-1] + "|" + T.astype(int).astype(str)
kA = key(A.SID, A.sample_id, A["T"]); kc = set(key(core.SID, core.sample_id, core["T"])); ki = set(key(Ni.SID, Ni.sample_id, Ni["T"]))
A["in_core"], A["in_ind"] = kA.isin(kc), kA.isin(ki); assert not (A.in_core & A.in_ind).any()
R = A[~A.in_core & ~A.in_ind].copy(); cp = set(core.SID.astype(str))
R["cat"] = np.select([R.src == "review", R["T"] >= 850, R.SID.astype(str).isin(cp)],
                     ["review peak points", "records at 850-900 K", "Starrydata2 records at 300-800 K of core papers"], "Starrydata2 records at 300-800 K of other papers")
out = dict(extended=int(len(A)), extended_papers=int(A.SID.nunique()), core=int(A.in_core.sum()), independent=int(A.in_ind.sum()), remaining=int(len(R)),
           remaining_by_category={k: dict(records=int(v.records), papers=int(v.papers)) for k, v in R.groupby("cat").agg(records=("T", "size"), papers=("SID", "nunique")).iterrows()},
           records_850_900_by_source=R[(R["T"] >= 850) & (R.src != "review")].groupby("src").size().astype(int).to_dict())
if {"formula", "ZT"} <= set(ST.columns):                         # full Starrydata2 table: why the 300-800 K records are not in the core set
    MAG = pd.read_pickle("work/magpie.pkl"); X = R[(R.src == "Starrydata2") & (R["T"] <= 800)].copy()
    ST["k"] = key(ST.SID, ST.sample_id, ST["T"]); X["k"] = key(X.SID, X.sample_id, X["T"])
    m = X[["k"]].merge(ST[["k", "formula", "ZT"]], on="k", how="left"); noZT = m.ZT.isna(); noMag = ~m.formula.isin(MAG.index)
    out["starrydata_300_800_outside_core"] = dict(records=int(len(m)), no_reported_ZT=int(noZT.sum()), formula_without_magpie_only=int((noMag & ~noZT).sum()))
json.dump(out, open("paper/results/v42/record_flow.json", "w"), indent=1); print(json.dumps(out, indent=1))
