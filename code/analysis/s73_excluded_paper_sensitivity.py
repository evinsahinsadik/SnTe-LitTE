"""Sensitivity of the independent-test results to the one excluded digitized paper (SI Section S1).
In a temporary copy of the working directory, s24a_core, s35_independent_design and s43_external_rank are run as they are and
again with the paper included (its 'anomalous' flag set to False); the main metrics of both runs are written to
paper/results/v42/excluded_paper_sensitivity.json. Run from the root of the working directory."""
import os, sys, json, shutil, subprocess, tempfile, pandas as pd
DOI = "10.1007/s10854-024-12358-1"; STEPS = ["s24a_core", "s35_independent_design", "s43_external_rank"]
W = os.getcwd(); T = tempfile.mkdtemp(prefix="sens_")
for d in ["paper", "work", "data"]: shutil.copytree(os.path.join(W, d), os.path.join(T, d))
def run():
    for s in STEPS: subprocess.run([sys.executable, f"paper/code/{s}.py"], cwd=T, check=True, stdout=subprocess.DEVNULL)
    e = pd.read_csv(f"{T}/paper/results/v16/external39.csv").set_index("target")
    i = pd.read_csv(f"{T}/paper/results/v21/independent39.csv").set_index("quantity")
    r = pd.read_csv(f"{T}/paper/results/v26/external_rank_per_paper.csv")
    return dict(R2_withinT=e.R2_withinT.round(4).to_dict(), R2_pooled=e.R2_pooled.round(4).to_dict(), wp_rho_median=e.wp_rho_median.round(4).to_dict(),
                papers_ranked=int(e.n_papers_rank.iloc[0]), physics_route_R2_withinT=i.R2_withinT.round(4).to_dict(), eta_logB_rho=i.rho_withinT.round(4).to_dict(),
                rank_rows=len(r))
out = {"as_published": run()}
for p in ["work/extend/new_rows.pkl", "paper/results/v9/new_rows.pkl"]:
    N = pd.read_pickle(f"{T}/{p}"); m = N.SID.astype(str).str.contains(DOI, regex=False); assert m.sum() == 6; N.loc[m, "anomalous"] = False; N.to_pickle(f"{T}/{p}")
out["with_excluded_paper"] = run()
diffs = []
for k in ["R2_withinT", "R2_pooled", "wp_rho_median", "physics_route_R2_withinT", "eta_logB_rho"]:
    for q, v in out["as_published"][k].items(): diffs.append(abs(out["with_excluded_paper"][k][q] - v))
out["max_abs_change"] = round(max(diffs), 4); out["doi"] = DOI
shutil.rmtree(T)
json.dump(out, open("paper/results/v42/excluded_paper_sensitivity.json", "w"), indent=1); print(json.dumps(out, indent=1))
