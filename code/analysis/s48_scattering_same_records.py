"""Scattering assumption of the error decomposition on identical records.

s47 compared acoustic-phonon, neutral-impurity and ionised-impurity scattering on the records with a valid B under each assumption,
so the evaluated records differed (e.g. SnTe 2143, 2087 and 1868 doped records). Here, for each family, eta and B are derived under
all three assumptions, only records with a valid B under all three are kept, and the eta and log B models of every assumption are
trained and evaluated on exactly these records (paper grouping, fold assignments 0-4, seeds as in s34). The record-level decomposition
and the decomposition of the MSE are then computed as in s47, with 95% cluster-bootstrap intervals over papers (2000 resamples, seed 29).
Run from the workspace root (see RUN_ORDER.md)."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
os.chdir(os.environ.get("SNTE_ROOT", os.getcwd())); sys.path.insert(0, "paper/code")
from s34_physics_general import load, mk, folds_by
from s47_decomposition_checks import tables, spb_l, zt_l, analyse
O = "paper/results/v30/"; os.makedirs(O, exist_ok=True); NR = 5
LAM = [(0.0, "acoustic phonon"), (0.5, "neutral impurity"), (2.0, "ionised impurity")]
TAB = {lam: tables(lam) for lam, _ in LAM}
rows = []
for fam in ["SnTe800", "GeTe", "PbTe", "Bi2Te3", "CoSb3"]:
    d, EL = load(fam); X = d[EL + ["T"]].values; Tv = d["T"].values.astype(float); y = d.ZT.values; sids = d.SID.values.astype(str)
    dop = d.n_extra.values > 0; km = {s: s for s in sorted(set(sids))}
    Q = {lam: spb_l(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, Tv, TAB[lam]) for lam, _ in LAM}
    common = np.logical_and.reduce([np.isfinite(Q[lam][1]) for lam, _ in LAM])
    print(fam, "records with a valid B under all three assumptions:", int(common.sum()), "of", len(d), "| doped:", int((common & dop).sum()), flush=True)
    for lam, nm in LAM:
        eta, B = Q[lam]; lB = np.log(np.where(common, B, np.nan)); P = []
        for rep in range(NR):
            pe, pb = np.full(len(d), np.nan), np.full(len(d), np.nan)
            for tr, te in folds_by(d, km, rep):
                pe[te] = mk(rep).fit(X[tr & common], eta[tr & common]).predict(X[te]); pb[te] = mk(rep).fit(X[tr & common], lB[tr & common]).predict(X[te])
            P.append((pe, pb))
        f = (lambda tab: (lambda e, b: zt_l(e, b, tab)))(TAB[lam])
        r = analyse(fam, nm + ", common records", "paper", f, y, eta, np.exp(np.where(common, lB, 0.0)), Tv, sids, sids, P, dop & common)
        rows.append(r)
# where does the negative SnTe cross term come from? stored acoustic models of s34 (trained on all records with a valid B, 20 fold
# assignments) evaluated on the common records and on the doped records excluded from them
from s34_physics_general import zt as zt0, O as O21
d, _ = load("SnTe800"); Z = np.load(O21 + "oof_SnTe800.npz", allow_pickle=True); Tv = d["T"].values.astype(float); sids = d.SID.values.astype(str)
common = np.logical_and.reduce([np.isfinite(spb_l(d.S_uVK.values, d.sigma_Scm.values, d.kappa.values, Tv, TAB[lam])[1]) for lam, _ in LAM])
m = Z["dop"] & Z["okB"]; B = np.exp(np.where(Z["okB"], Z["logB"], 0.0)); preds = [(Z[f"paper|{r}|eta"], Z[f"paper|{r}|lB"]) for r in range(20)]
for nm, mm in [("acoustic, all-record models, common records", m & common), ("acoustic, all-record models, excluded records", m & ~common)]:
    rows.append(analyse("SnTe800", nm, "paper", lambda e, b: zt0(e, b), d.ZT.values, Z["eta"], B, Tv, sids, sids, preds, mm))
R = pd.DataFrame(rows); R.to_csv(O + "scattering_same_records.csv", index=False)
pd.set_option("display.width", 250)
print(R[["dataset", "variant", "records", "share_eta", "share_B", "share_cross", "share_diff", "share_diff_lo", "share_diff_hi", "P_eta_gt_B", "mse_shap_diff", "mse_shap_diff_lo", "mse_shap_diff_hi"]].round(3).to_string(index=False))
