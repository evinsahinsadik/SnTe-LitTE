"""Fold maps of the grouped validations, written to splits/: the test fold (0-4) of every paper, laboratory (last author), main
dopant or dopant element in each fold assignment, generated with the same functions and seeds as the scripts that use them:
core SnTe data 300-800 K (paper, laboratory, shared-author, main-dopant and strict element folds; s26a, s31, s34), SnTe 300-600 K and the GeTe,
PbTe, Bi2Te3 and CoSb3 datasets (paper and laboratory folds; s34), and the extended data 300-900 K (paper folds of s26c, whose
assignment 0 is also used for the cross-fitted coverage and by s56; calibration folds of s24c section 4).
Run from the workspace root after make_workspace.py; writes into splits/ of the working directory."""
import os, re, numpy as np, pandas as pd
import sys as _s; _s.path.insert(0, 'paper/code'); from r_paper_order import arch, train_papers
OUT = "splits/"; os.makedirs(OUT, exist_ok=True)
src = open("paper/code/s34_physics_general.py").read(); src = src[:src.index("def run(")]
ns = {}; exec(compile(src, "s34_setup", "exec"), ns); load, folds_by, AU = ns["load"], ns["folds_by"], ns["AU"]
def by_key(ids, masks):
    f = {}
    for k, (tr, te) in enumerate(masks):
        for s in pd.unique(ids[te]): assert s not in f or f[s] == k; f[s] = k
    return f
n_files = 0
for fam, tag in [("SnTe800", "snte_core_300_800K"), ("SnTe", "snte_300_600K"), ("GeTe", "GeTe_300_600K"), ("PbTe", "PbTe_300_600K"),
                 ("Bi2Te3", "Bi2Te3_300_600K"), ("CoSb3", "CoSb3_300_600K")]:
    d, EL = load(fam); sids = sorted(d.SID.unique()); last = {s: (AU[s][-1] if AU.get(s) else s) for s in sids}
    T = pd.DataFrame({"SID": sids, "laboratory": [last[s] for s in sids]})
    for scheme, km in [("paper", {s: s for s in sids}), ("laboratory", last)]:
        for rep in range(20):
            f = by_key(d.SID.values, folds_by(d, km, rep)); T[f"{scheme}_fold_rep{rep}"] = T.SID.map(f)
    assert T.notna().all().all(); T.to_csv(OUT + f"{tag}_paper_laboratory_folds_20reps.csv", index=False); n_files += 1
    if fam == "SnTe800":                                        # alternative laboratories of s31 (papers sharing >= 2 authors)
        s31 = open("paper/code/s31_lab_physics.py").read(); s31 = s31.split("# ======================================================================= 2.")[0]
        n31 = {}; exec(compile(s31, "s31_setup", "exec"), n31); lab2 = n31["lab2"]; assert sorted(lab2) == sids
        T.insert(2, "laboratory_shared_authors", [lab2[s] for s in sids]); u2 = np.array(sorted(set(lab2.values())))
        for rep in range(20):
            mp = dict(zip(u2, np.random.default_rng(rep).permutation(len(u2)) % 5)); T[f"shared_author_fold_rep{rep}"] = T.SID.map(lambda s: mp[lab2[s]])
        T.to_csv(OUT + f"{tag}_paper_laboratory_folds_20reps.csv", index=False)
    if fam == "SnTe800":                                        # main-dopant and strict element folds of s26a (same records)
        u = np.array(sorted(d.main_dop.unique())); D = pd.DataFrame({"main_dopant": u})
        for rep in range(20): D[f"dopant_fold_rep{rep}"] = np.random.default_rng(rep).permutation(len(u)) % 5
        D.to_csv(OUT + f"{tag}_dopant_folds_20reps.csv", index=False)
        sets = d.others.map(lambda o: set(o)); ue = np.array(sorted({e for s in sets for e in s})); E = pd.DataFrame({"dopant_element": ue})
        for rep in range(20): E[f"element_fold_rep{rep}"] = np.random.default_rng(rep).permutation(len(ue)) % 5
        E.to_csv(OUT + f"{tag}_element_folds_20reps.csv", index=False); n_files += 2
# extended data: paper folds of s26c (sorted papers) and calibration folds of s24c section 4 (papers in order of appearance)
A = pd.read_pickle("paper/results/v16/snte_300_900_corrected.pkl").reset_index(drop=True); pid = arch(A.SID.unique()); us = np.array(sorted(pid))
X = pd.DataFrame({"SID": us})
for rep in range(5): X[f"paper_fold_rep{rep}"] = X.SID.map(dict(zip(us, np.random.default_rng(rep).permutation(len(us)) % 5)))
for rep in range(3): X[f"calibration_fold_rep{rep}"] = X.SID.map(dict(zip(pid, np.random.default_rng(rep).permutation(len(pid)) % 5)))
X.to_csv(OUT + "snte_extended_300_900K_paper_folds.csv", index=False); n_files += 1
print(n_files, "fold maps written to", OUT)
