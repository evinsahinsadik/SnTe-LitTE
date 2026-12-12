# Changelog

## 1.1.0 (11 December 2026)

### Data

* Composite compositions of the review peak points now follow the formula-unit convention used for all other records and for
  the candidate recipes: an added phase in mol% is mixed in formula units (5 mol% AgSbTe2 = 0.95 formula units of the matrix and
  0.05 of AgSbTe2), a phase in wt% is first converted to mol% with the formula weights, and carbon nanotubes and graphene count
  as carbon. Release 1.0.0 had mixed these records in atomic fractions, and the label "SWCNTs" had been read as W and Ts.
  The conversion changes the formula of 18 review entries (`data/review_peak_points.csv`, columns `formula` and `formula_previous`):
  15 records that remain in the extended set, the two records excluded by the composition rule (next item), and one entry
  (2% SnTe in Cu3SbSe4) that lies outside the SnTe family before and after the conversion.
* The composition rule (Sn + Te ≥ 85 at.%) is applied after this conversion. It excludes two review records: Sn1.03Te with
  5% MnSb2Se4 (84.6 at.% Sn + Te) and Sn0.95Bi0.05Te with 5 wt% graphene, which release 1.0.0 had removed by hand. The extended
  set now holds 4,159 records from 192 papers (59 review peak points from 58 papers).
* Second phases of all records are identified with one set of rules (`code/preparation/composite_rules.py`, used by
  `s14_phases.py` and `s12b_review_formula_units.py`): a constituent belongs to the matrix when Sn and Te make up at least 60 at.%
  of it, unless it contains no Sn (for example NiTe2); sesquitellurides such as In2Te3 count as alloying of the matrix; other
  compounds and carbon additives count as second phases. The nanotube composite of the review (SnTe with 1.5 wt% SWCNTs), which
  release 1.0.0 had left without a second-phase label, is now a carbon composite. Relative to release 1.0.0, 46 records from
  9 samples change their second-phase label: two NiTe2 composites and the WSe2 and nanotube composites of the review are now
  labelled as second phases, and five I-doped In2Te3 samples are treated as alloyed matrices.
* Updated: `data/review_peak_points.csv`, `data/snte_extended_300_900K.csv`, `data/model_inputs/snte_300_900_*_noESTM.*` and
  the `*_order.json` key lists (rows removed only; the order of all other rows is unchanged), including the second-phase columns.

### Analysis

* All analyses that use the extended set were rerun. Fold assignments and bootstrap draws use the paper order of release 1.0.0
  (`results/v16/paper_order_v1.0.0.json`, module `r_paper_order.py`); the removed papers stay in this list without records, so
  every remaining paper keeps its folds and draws, and the changes below reflect the data correction rather than new random draws.
  The extended fold map in `splits/` therefore still lists 193 papers. `s28_design.py` now uses the same order for its route
  models, so that they match `s49_route_doe.py`.
* Predicted AgSbTe2 effect at the design center (873 K, typical laboratory): +0.28 (release 1.0.0: +0.27).
* Held-out prediction for Liu et al. (Sn0.87Mn0.08Sb0.08Te with 5 mol% AgSbTe2) with the reported Sn content of 0.87, and a
  matched held-out comparison of the matrix without and with the phase (`results/v41/table4_checks.json`).
* Calibrated interval of same-paper differences (doped minus pristine) now computed at 850–900 K, the temperatures of the other
  intervals: −0.21 to +0.20, 75% coverage (release 1.0.0: −0.24 to +0.17, 78%, pooled over 800–900 K; the pooled values are kept
  in `results/v18/difference_coverage.json`). All interval coverages now carry 95% intervals from resampling whole papers
  (`s26c_extended_validation.py`, `s53_coverage_by_source.py`); the doped–pristine pairs are in `results/v18/difference_pairs.csv`.
* Table 4 candidate set re-selected with the unchanged search rule; all seven candidates exceed a reported solubility limit
  (Zn above about 0.01 or Mn above the MnTe solubility). The prospective test is anchored on the matched pair Sn0.811Mn0.100Sb0.089Te
  without and with 5 mol% AgSbTe2 (within the solubility limits); its statistical properties are in `results/v42/validation_power.json`. A sensitivity check repeats the search restricted to
  Mn ≤ 0.15 and Zn ≤ 0.01 (`s56c_table4_solubility_limited.py`, `results/v40/solubility_limited_*`). The `above_solubility`
  column of `results/v40/table4_873K.csv` now flags Zn as well as Mn (solubility limits `SOL` in `s56_table4_873.py` and
  `s56c_table4_solubility_limited.py`).
* `s56_table4_873.py` no longer writes a checksum of the unformatted prediction file; `results/v40/frozen_predictions_table4_set.sha256`
  was removed. The checksum of the frozen predictions is that of the formatted file (`predictions_table4_v1.1.0/SHA256SUMS.txt`).

### Stored outputs and provenance

* Outputs that were reported but not stored are now included: the variance shares of Table S31 (`s18_lab_variance.py`,
  `results/v10/lab_variance*.csv`; SnTe rows with the Gd → Ge correction from `s24b_table1.py`, `results/v16/lab_variance*.csv`),
  the SnTe rows at 300–600 K and the Holm-adjusted p values of Table S28 (`s61_snte_rule_300_600.py` now writes
  `results/v41/snte_rule_by_T.json`), and the same-paper route comparisons of Table S9 (new script `s77_route_samepaper.py`,
  `results/v18/route_samepaper.csv`). The stored values reproduce those of the manuscript.
* `results/snte800/property_models.csv` and the last column of Table 3 (content with the highest predicted ZT) had been produced
  before the Gd → Ge correction of paper ID 51254. `s1_800.py` with the correction gives Mn 0.09 (instead of 0.10) at 600 K,
  Ag 0.09 (0.085) at 600 K and Sb 0.145 (0.165) at 800 K; the stored files (`property_models.csv`, `recommended_600.csv`,
  `recommended_800.csv`) and the manuscript now use the corrected run.

### Frozen predictions

* `predictions_table4_v1.1.0/` replaces `predictions_table4_2026-12-11/` of release 1.0.0 and adds the matched pair
  (17 compositions, SHA-256 a282aefd5f578c4499364a58c4dc6aa267fabcd5c8d1fd3942b1a9cbad224365). The release 1.0.0 predictions remain
  available in that release.

## 1.0.0 (11 December 2026)

First public release.
