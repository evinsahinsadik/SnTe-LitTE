# SnTe-LitTE: which design rules transfer across laboratories in SnTe thermoelectrics?

Data, code, results and frozen predictions accompanying

> R. Başar Boz, E. Şahin Sadık, U. Aydemir. *Which Design Rules Transfer Across Laboratories in SnTe Thermoelectrics? A
> Physics-Guided Machine-Learning Analysis of Published Data* (submitted).

The study asks which composition–performance relationships learned from published SnTe data survive a change of paper or
laboratory, and why. It combines paper-, laboratory- and composition-grouped validation, a single-parabolic-band analysis of
the reduced Fermi level η and the quality factor B, an exact Shapley attribution of blind-prediction errors in five
thermoelectric families (SnTe, GeTe, PbTe, Bi₂Te₃, CoSb₃), baselines without machine learning, a retrospective temporal
backtest and a literature-supported design with frozen predictions.

## Contents

| Path | Content |
|---|---|
| `data/` | Processed SnTe tables (core 300–600 K and 300–800 K from Starrydata2; extended 300–900 K), the values digitized by the authors from 27 papers, the list of the 39 independent test papers, review peak points, synthesis-route labels, Starrydata2 checksums |
| `data/model_inputs/` | Model-ready input tables (CSV + dtype schema) for all five families, without ESTM rows; `*_order.json` restores the original row order when ESTM rows are added |
| `splits/` | Fold maps of the grouped validations: paper, laboratory (last author), shared-author, main-dopant and element folds (`s75_fold_maps.py`), and the five-repetition paper and dopant folds of `s24b_table1.py` |
| `code/analysis/` | The scripts behind the tables and results of the manuscript (Steps 1–23f of `RUN_ORDER.md`); the figures were drawn from their outputs (plotting code not included) |
| `code/preparation/` | Scripts that built `data/` and the stored intermediate results from the raw databases (documentation; not needed to rerun the steps) |
| `code/make_workspace.py` | Builds a working directory from this package |
| `results/` | Stored inputs and outputs of the steps, in the stage folders the scripts use (`v9`–`v42`); `*.pkl.csv.gz` and `*.pkl.npz` are restored to pickles and `*.bundle.npz` is unpacked by `make_workspace.py` |
| `predictions_table4_v1.1.0/` | **Frozen predictions tested in the manuscript** (matched validation pair and Table 4 candidate set; SHA-256 `a282aefd…`) |
| `CHANGELOG.md` | Changes between releases |

Units: S in µV K⁻¹, σ in S cm⁻¹, κ in W m⁻¹ K⁻¹, T in K, µw in cm² V⁻¹ s⁻¹.

## Reproducing the results

Tested with Python 3.13 and the package versions in `requirements.txt`.

```bash
pip install -r requirements.txt
python code/make_workspace.py WORKDIR [--estm ESTM_DIR]   # builds the working directory from this package
cd WORKDIR
# then run the steps of RUN_ORDER.md in order (Step 1 ... Step 23f); results/ already holds every input a step needs,
# so a single step can also be rerun on its own. Quick check that the setup works (Step 8 alone):
python paper/code/s34_physics_general.py SnTe800 GeTe PbTe Bi2Te3 CoSb3
```

Records taken from ESTM (9 of the 39 independent papers; 222 records of the independent test set and 230 records of the
extended tables) are **not redistributed**. They can be obtained from the original database and added with `--estm`;
without them, analyses that use the independent papers or the extended data run on fewer records, and their numbers differ
slightly from the stored results. Row-level result files have the ESTM rows removed for the same reason; for example,
`results/v38/pairs_doped_doped.csv` holds 1,711 of the 1,729 pairs reported in the article (18 pairs involve ESTM papers).
One of the 27 digitized papers (doi:10.1007/s10854-024-12358-1) is flagged `anomalous` in `data/digitized_27_papers.csv`: its σ rises with temperature and its κ is implausibly low, so it is excluded from all analyses (Supporting Information, Section S1; including it changes the independent-test metrics by at most 0.04, `s73_excluded_paper_sensitivity.py`). The five-family analyses do not use ESTM. Three steps (`s20_hall.py`, `s25_data.py`, `s62_table_s7_873.py`) also need the
raw Starrydata2, ESTM and teMatDb files; their stored outputs are included (see `RUN_ORDER.md`).

## Corrections of the source data

Three labelling errors were corrected, and the composite compositions of the review peak points follow the formula-unit convention
used for all other records (release 1.1.0); every stored result includes these corrections (Supporting Information, Section S1).

* Starrydata2 paper ID 51254 (doi:10.1039/d3ee02482b, (SnTe)0.92(MnCd1−yGeyTe2)0.08): Ge was entered as Gd. The extended tables
  carry the corrected composition; the analysis scripts correct the element fractions when they load the core tables, and
  `code/preparation/m0_corrections.py` does the same for `m2_evaluate.py`, `m3_dopnet.py`, `m4_magpie.py` and `s1_800.py`.
* Starrydata2 paper ID 13043 (doi:10.1021/ja500860m): the ZnS nanoprecipitates in Cd-doped SnTe are written with the
  non-element "Zd"; they are labelled ZnS in the extended tables (`s24c_extended.py`, `s25_data.py`, `s62_table_s7_873.py`,
  `s17_quality_factor.py`). These samples are not in the core tables, because their Starrydata2 formula has no Magpie features.
* Digitized paper doi:10.1021/acssuschemeng.3c00929: the Y-doped samples contain 5 mol% Cu2Te, which is encoded as a Cu2Te
  second phase rather than as Cu doping (same scripts).
* Review peak points with an added phase (for example "Sn0.87Mn0.08Sb0.08Te-5% AgSbTe2"): the phase is mixed in formula units
  (0.95 formula units of the matrix and 0.05 of AgSbTe2), a phase given in wt% is first converted to mol% with the formula weights,
  and carbon nanotubes and graphene count as carbon (`code/preparation/review_comp.py`, `s12b_review_formula_units.py`). The
  composition rule is applied after this conversion; it excludes two review records (Sn1.03Te with 5% MnSb2Se4 and
  Sn0.95Bi0.05Te with 5 wt% graphene), so the extended set holds 4,159 records from 192 papers.

Two problems of the source data remain in the tables and are left unchanged: the Seebeck values of Starrydata2 paper ID 107
(about 2 µV K⁻¹, probably a mislabelled conductivity curve; this paper has no σ curve, so its records never enter an
analysis that needs S, σ and κ together) and five records of paper IDs 2253 and 8609 with κ = 21–40 W m⁻¹ K⁻¹ at 300–400 K,
which pass the consistency check because their ZT is below 0.01. In the extended tables, ZT is recomputed as S²σT/κ from the
interpolated S, σ and κ for every record; the core tables keep the reported ZT.

## Data sources and licences

* Code: MIT licence (`LICENSE`).
* Data produced by the authors (digitized values, processed tables, labels, fold assignments, results, predictions):
  CC BY 4.0 (`LICENSE-DATA.md`).
* Third-party data remain under their own terms and should be cited as such: Starrydata2 (Katsura et al.; snapshot of
  20 November 2026, checksums in `data/`), teMatDb v1.1.6 (Ryu et al., doi:10.5281/zenodo.15518036) and the original
  publications. ESTM data are not included.

## Citation

Please cite the article and this repository (see `CITATION.cff`). The archived version has the DOI given on its Zenodo page.

## Contact

Code and data: Evin Şahin Sadık (Kütahya Dumlupınar University; University of Mons). Corresponding author of the article:
Umut Aydemir (Koç University).
