# Run order (release 1.1.0, December 2026)

All scripts run from the root of the working directory created below (paths as in the scripts). Seeds are fixed in every script
(fold assignments `numpy.random.default_rng(rep)`; bootstrap seeds as stated in each script). XGBoost settings: 400 trees,
depth 4, learning rate 0.04, subsample and column sampling 0.8, min_child_weight 2, reg_lambda 2, `tree_method="hist"`.

## Layout of `code/`

* `code/analysis/` – the scripts of Steps 1–23f below, plus four modules that other steps import or execute
  (`r0_common.py`, `r_year.py`, `s18_lab_variance.py`, `r_paper_order.py`). `r_paper_order.py` holds the paper order of release
  1.0.0 (`results/v16/paper_order_v1.0.0.json`): the papers removed in release 1.1.0 stay in this list without records, so that every
  remaining paper keeps the fold assignment and bootstrap draws of release 1.0.0 (see `CHANGELOG.md`).
* `code/preparation/` – the scripts that built the processed data in `data/` and the stored intermediate results that the
  steps read (see the last section). They need the raw databases or earlier intermediate files and document how these inputs
  were made; they are not needed to rerun Steps 1–23f.
* `code/make_workspace.py` – copies the two folders into one `paper/code` folder of a working directory, where all scripts
  run unchanged.

## Building a working directory from this package

The scripts expect the folder layout used during the study (`paper/code`, `paper/results/<version>`, `work/`, `data/sd/`). `code/make_workspace.py` creates it from the package and restores the model-ready inputs of `data/model_inputs/` losslessly (CSV + dtype schema):

```
pip install -r requirements.txt
python code/make_workspace.py WORKDIR [--estm ESTM_DIR]
cd WORKDIR
# Optional smoke test (Step 8 alone); not part of the sequential rerun of Steps 1–23f below:
python paper/code/s34_physics_general.py SnTe800 GeTe PbTe Bi2Te3 CoSb3
```

ESTM-derived rows (9 papers; 222 records of the independent test set and 230 records of the extended 300–900 K tables) are not redistributed. `ESTM_DIR` holds `estm_new_rows.csv` and `estm_snte_300_900_corrected` / `estm_snte_300_900_phases` (CSV + schema), regenerated from the original ESTM download with `preparation/s7_external_dbs.py`, `preparation/s11_search900.py`, `preparation/s14_phases.py` and `analysis/s24c_extended.py` (the rows with `src == "ESTM"` of the resulting tables, written with `save_table` of `make_workspace.py`); the original row order is restored from the `*_order.json` key lists. Without them, steps that use the 39 independent papers run on 30 papers and steps that use the extended data run on 3,929 of 4,159 records, so their numbers differ from the stored ones (the five-family analyses of Steps 8 and 10 do not use ESTM rows); Step 16 then also selects a slightly different Table 4 candidate set, and `s58_table4_checks.py`, which refers to the published candidates, then stops; it runs on the stored Step 16 results in `results/v40`.

## Scripts behind the results of the manuscript

The figures were drawn from the outputs of these steps; plotting code is not included.

| Step | Script(s) | Produces | Used in (main text / SI) |
|---|---|---|---|
| 1 | `s24c_extended.py` | Corrected extended dataset (300–900 K), Box–Behnken response surface (30 paper-bootstrap models) | Eq 1, Fig. 5, Section S4 |
| 2 | `s24a_core.py`, `s24b_table1.py` | Core-data checks, 39 independent papers, SHAP; SnTe variance shares with the Gd → Ge correction (`results/v16/lab_variance*.csv`) | Table 2, Fig. S3, Table S31 |
| 3 | `s25_data.py`¹ | Cleaning flow, consistency-threshold sensitivity, robustness variants | Table S1; Table S7 (with Step 18) |
| 4 | `s26a_core_validation.py` – `s26d_samepaper_stats.py` | Validation schemes (20 fold assignments), nested CV, benchmarks and Wilcoxon tests, extended-model validation, mixed-model same-paper ratios | Table 2, Table 3, Fig. 2, Tables S2–S4 |
| 5 | `s27_physics.py`, `s30_transport_ratios.py`, `s20_hall.py`¹, `s22_threeband.py` | Single-band and three-band checks, Hall comparison, µw, κL, κe ratios and the values plotted in Figs. 3 and 6 | Table 3, Fig. 3, Fig. 6, Tables S5–S6, Fig. S4 |
| 6 | `s24d_planning.py`, `s28_design.py`, `s29_extra.py` | Synthesis routes, response-surface sensitivity, pair interactions, number of dopant elements | Fig. 5d, Tables S8–S9, Figs. S5–S6 |
| 7 | `s31_lab_physics.py`, `s32_physics_route.py`, `s33_offsets.py` | Laboratory grouping, physics route, calibration with 0–3 samples, offset shares | Table 2, Fig. 4e, Table S12, Fig. S7b–c |
| 7b | `s18_lab_variance.py` | Shares of the ZT variance (composition / paper offset / within paper) in five families (`results/v10/lab_variance*.csv`; the SnTe rows used are those of Step 2) | Results (paper offsets), Table S31 |
| 8 | `s34_physics_general.py SnTe800 GeTe PbTe Bi2Te3 CoSb3` | Out-of-fold predictions for five families, physics route vs direct model, ablations incl. B at its training mean | Fig. 4, Tables S13–S14 |
| 9 | `s35_independent_design.py`, `s36_seebeck300.py`, `s37_carrier_type.py`, `s38_oracle_boot.py`, `s39_independent_oracle.py` | Independent papers, room-temperature Seebeck variant, carrier types, diagnostic contrasts | Fig. 4a–b, Tables S14–S16 |
| 10 | `s41_relative_benchmark.py FAM 10 SCHEMES` (SnTe800 with `paper,laboratory`; GeTe, PbTe, Bi2Te3, CoSb3 with `paper`), then `s42_relative_stats.py` | Relative-learning and mixed-effects benchmark | Tables S17–S18 |
| 11 | `s43_external_rank.py`, `s55_pair_baserate.py`, `s57_rank_baseline.py` | Within-paper ranking in the 39 independent papers; base rate of same-paper signs and sign agreement for pairs of doped samples (identical predictions counted as half correct); dopant-content rule (checks the pair file of `s55`) | Fig. 2c, Table S27; Results (96% of doped samples above pristine; 67% of 1,729 pairs, 95% interval 61–75%, 71% for differences of at least 0.1) |
| 12 | `s45_error_decomposition.py` – `s48_scattering_same_records.py` | Shapley decomposition of the physics-route error and its checks | Fig. 4c–d, Tables S19–S22 |
| 13 | `s44_rsm_magnitude.py`, `s54_rsm_100.py` | Size of the model response over the design range; 100-model surface | Fig. S5b, Section S4 |
| 14 | `s49_route_doe.py`, `s50_hall_feasibility.py`, `s51_loeo_feature_sets.py` | Route-specific design, Hall-input test, leave-one-element-out for three representations | Tables S23–S26 |
| 15 | `s53_coverage_by_source.py` | Interval coverage by data source | Table S31 |
| 16 | `s56_table4_873.py`, `s56b_format_frozen.py`, `s58_table4_checks.py`, `s56c_table4_solubility_limited.py` | Table 4 at 873 K and the matched validation pair (Mn 0.1 + Sb 0.089 without and with 5 mol% AgSbTe2), frozen typical-laboratory predictions (SHA-256 a282aefd…), paired phase gains, ranking stability, 850/900 K, held-out comparison with Liu et al.; the same search restricted to Mn ≤ 0.15 and Zn ≤ 0.01 (`results/v40/solubility_limited_*`) | Table 4, Fig. 6d, Tables S11, S30, Section S12 |
| 17 | `s59_family_rule.py`, `s60_family_rule_pvals.py`, `s61_snte_rule_300_600.py` | Model against the dopant-content rule in five families; SnTe at 300–600 K and Holm-adjusted p values (`results/v41/snte_rule_by_T.json`) | Table S28 |
| 18 | `s62_table_s7_873.py`¹ | Robustness variants at 873 K | Table S7 |
| 19 | `s63_within_paper_eta_B.py` | Pooled vs within-paper transfer of η and log B | Fig. 4a, Table S29 |
| 20 | `s64_specimen_grouped.py`, `s65_kL_cutoff.py` | Specimen-grouped benchmark; effect of the κL cutoff | Table 2 text, Table S31 |
| 21 | `s66_choice_pairs.py`, `s66b_choice_similar.py`, `s67_eta_rank_pairs.py`, `s68_rule_plus_model.py`, `s69_anchor_vs_lookup.py`, `s69b_anchor_vs_lookup_lab.py` | Baselines without ML: choice pairs, rule + model, pristine-anchored model vs literature look-ups (overall, by temperature and per paper; paper- and laboratory-grouped) | Table S32, Section S13; Results (better in 42–49 of 60 papers; 19% for held-out laboratories) |
| 22 | `s70_temporal_design.py` (uses `r_year.py`) | Retrospective temporal backtest (models trained on papers up to 2020) | Table S33 |
| 23 | `s71_validation_power.py` | Statistical properties of the proposed test | Table S10 |
| 23b | `s72_calibration_design.py` | Calibration with 2–3 samples chosen at random or by design (60 papers, current data) | Results (18% / 21%), Fig. S7a |
| 23c | `s73_excluded_paper_sensitivity.py` | Independent-test metrics with the excluded digitized paper included (runs Steps 2, 9 and 11 in a temporary copy) | SI Section S1 |
| 23d | `s74_joint_targets.py` | The ZT > 2 targets applied together in the three-band model (finite κL, 0.40 eV gap), total and multiband Hall hole concentration at the optimum | Results (Quantitative Targets for ZT > 2), Section S3 |
| 23e | `s76_record_flow.py`² | Accounting of the 4,159 extended records (core, independent test set, 850–900 K, review peak points, other Starrydata2 records) | Section S1 |
| 23f | `s75_fold_maps.py` | Fold maps of the grouped validations, written to `splits/` of the working directory (identical to `splits/` of this package when the ESTM rows are added; without them the extended-data folds differ) | Section S2 |
| 23g | `s77_route_samepaper.py`¹ | Same-paper comparisons of identical compositions prepared by different routes (route read from the Starrydata2 sample names; `results/v18/route_samepaper.csv`) | Results (route effects), Table S9 (lower part), Section S5 |

Main-text Tables 1 (literature strategies) and 5 (guidelines) summarize the literature and the results above; they are not produced by a script.

¹ Needs the raw databases (next section); the stored outputs of these steps are in `results/`.

² The split of the other Starrydata2 records by reason (no reported ZT, or a formula without Magpie features) needs the full Starrydata2 table of `0_build_starrydata_table.py`; the stored output includes it.

## Steps that need the raw databases

`s20_hall.py`, `s25_data.py` and `s62_table_s7_873.py` read the raw Starrydata2 curves (`data/sd/ThermoelectricMaterials_curves.csv.gz`
from the Starrydata2 download); `s25_data.py` and `s62_table_s7_873.py` also read ESTM and teMatDb v1.1.6 from `external_dbs/` in the
working directory (`external_dbs/SIMD/dataset/estm.xlsx`, `external_dbs/teMatDb/...`; exact file names in the scripts). Before
them, run `0_build_starrydata_table.py` (full `work/starry_tab.pkl`; the working directory holds only the SnTe subset) and
`s7_external_dbs.py` (`paper/results/v9/external_db_rows.pkl`) from `code/preparation/`. All other steps start from the tables in
`data/` and `results/` restored by `make_workspace.py`.

## Preparation scripts (`code/preparation/`)

| Script(s) | Produced | Stored in this package as |
|---|---|---|
| `0_build_starrydata_table.py` | Interpolated table of all Starrydata2 thermoelectric curves | `data/model_inputs/starrydata_tab_subset` (SnTe papers) |
| `m1_prepare.py`, `m1_prepare_800.py` | Cleaned feature tables of the five families (300–600 K; SnTe 300–800 K) | `data/model_inputs/families/` |
| `s6_merge_new.py`, `s7_external_dbs.py` | Rows of the 27 digitized papers; ESTM and teMatDb rows | `data/model_inputs/extend_new_rows_noESTM` |
| `s11_search900.py`, `s14_phases.py` (uses `composite_rules.py`) | Extended 300–900 K table and its second-phase labels (rules shared with `s12b_review_formula_units.py`, release 1.1.0) | `data/model_inputs/snte_300_900_*_noESTM` |
| `s12_review_points.py` | Peak points of the 2025 review for papers absent from the databases | `data/review_peak_points.csv` |
| `s12b_review_formula_units.py` (uses `review_comp.py`, `composite_rules.py`) | Review composites converted to atomic fractions with the formula-unit convention (mol% of formula units; wt% through the formula weights; carbon nanotubes and graphene as carbon); composition rule applied afterwards; second phases of all records relabelled with the shared rules (release 1.1.0) | `data/review_peak_points.csv` (columns `formula`, `in_family`; previous values in `formula_previous`, `in_family_previous`) and the review rows of `data/model_inputs/snte_300_900_*_noESTM` |
| `m0_corrections.py` | Gd → Ge correction of Starrydata2 paper ID 51254, applied by `m2_evaluate.py`, `m3_dopnet.py`, `m4_magpie.py` and `s1_800.py` when they load the family tables | – |
| `m2_evaluate.py`, `m3_dopnet.py`, `m4_magpie.py` | Benchmark runs (element fractions, physical descriptors, DopNet, Magpie; leave-one-element-out) | `results/families/*/` (`bench`, `dopnet`, `magpie`, `loeo`, `prep_stats`; SnTe predictions as `*.pkl.npz`) |
| `s1_800.py` | Same-paper changes and property models of the 300–800 K core data; content with the highest predicted ZT of each element (`recommended_600.csv`, `recommended_800.csv`; Table 3, last column) | `results/snte800/` |
| `s17_quality_factor.py`, `s21_families_spb.py` | Single-band records and summaries (SnTe; five families) | `results/v10/`, `results/v13/families_spb_by_T.csv` |
| `r1_models.py`, `r2_explain.py` (use `analysis/r0_common.py`) | Candidates, partial dependence and pair interactions at 873 K | `results/planning/` |

The CrabNet benchmark (`results/gpu_summary.csv`) was run with the public CrabNet code on a GPU; only its summary is stored. The
list of formulas with Magpie features (`data/model_inputs/magpie_formulas.json.gz`), which the cleaning steps use as a filter,
replaces the full Magpie feature table. `data/model_inputs/synthesis_route_labels.csv` is the original route-labelling sheet read by
`s28_design.py` (synthesis and consolidation categories, mapped to the route names of the manuscript in the script; summary in `data/synthesis_routes.csv`).
