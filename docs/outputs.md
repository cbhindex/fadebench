# Outputs

`output/` and `figure/` are written by the code, except the Figure 2a crops (an
input, see [Data layout](pipeline.md#data-layout)).

## `output/analysis/registration_residual/`

| File | Writer | Contents |
| --- | --- | --- |
| `residual_shift.csv` | `registration_residual.py` | One row per test Original/desres pair: `case_id`, `x_coord`, `y_coord`, `shift_dy`, `shift_dx`, `shift_px` (the shift to apply; zero unless accepted), `est_dy`, `est_dx` (raw estimate), `ncc_before`, `ncc_after`, `shift_status` (`accepted` / `accepted_slide_consistent` / `rejected` / `error`), `error`. `scipy.ndimage.shift(desres, (shift_dy, shift_dx))` aligns desres with the Original. |

## `output/analysis/delta_e_registered/`

| File | Writer | Contents |
| --- | --- | --- |
| `delta_e_<condition>.csv` | `delta_e_batch.py` | One row per test ROI with both the desres and the condition image: `case_id`, `x_coord`, `y_coord`; `delta_e_mean`, `delta_e_std`, `delta_e_median`; `L_mean_ref`, `L_mean_pred`, `a_mean_ref`, `a_mean_pred`, `b_mean_ref`, `b_mean_pred`; `tissue_pixel_count`, `tissue_fraction` (unshifted reference OD support), `he_violation_fraction` (share of the OD support with R < G); `mask_pixel_count` (shifted support inside the valid overlap), `n_sampled`, `mask_beta`, `tissue_fraction_registered`; `shift_dy`, `shift_dx`, `shift_status`, `blur_sigma`; `error` (empty when valid). |
| `run.log` | launcher | run log |
| `delta_e_recovery_roi.csv` | `colour_fidelity` | per core ROI × normaliser: `baseline_delta_e`, `method_delta_e`, `recovery_delta_e`, cohort and severity strata |
| `baseline_delta_e_by_slide.csv`, `baseline_delta_e_quantiles.csv` | `colour_fidelity` | Original ΔE00 per WSI and its distribution summary |
| `delta_e_recovery_by_slide.csv`, `delta_e_recovery_overall_summary.csv` | `colour_fidelity` | per-WSI median recovery; per method the median of WSI medians with its 95% WSI-cluster bootstrap interval and the pooled ROI median and mean |
| `delta_e_recovery_by_slide_and_quartile.csv`, `delta_e_recovery_quartile_summary.csv` | `colour_fidelity` | the same within each severity quartile |
| `delta_e_recovery_tail_by_slide.csv`, `delta_e_recovery_tail_sensitivity_summary.csv` | `colour_fidelity` | the same within the upper 25%, 20% and 10% baseline strata |
| `delta_e_recovery_continuous_summary.csv`, `delta_e_after_normalisation_continuous_summary.csv` | `colour_fidelity` | five-knot restricted cubic-spline fits of recovery and of the method's ΔE00 against the baseline ΔE00 |
| `fig2a_panel_labels.csv` | `qualitative_panel` | the ROI-level ΔE00 behind the Figure 2a labels (the panel prints them to one decimal), with the applied shift |

## `output/evaluation_registered/`

| File | Writer | Contents |
| --- | --- | --- |
| `evaluation_<condition>_ROI_level.csv` | `evaluation.py` | one row per manifest ROI: `case_id`, `x_coords`, `y_coords`, `DQ`, `SQ`, `PQ`, `DICE`, `nr_cell` (reference nuclei inside the overlap), `evaluable`, `status`, `error` |
| `run.log` | launcher | run log |
| `cellvit_agreement_roi.csv` | `detection_quality` | per `eligible_cellvit` ROI × condition: PQ, DQ, SQ, status, `no_detection`, `recovery_PQ`, `recovery_DQ`, `recovery_SQ` |
| `cellvit_baseline_pq_by_slide.csv` | `detection_quality` | Original PQ per WSI |
| `cellvit_pq_recovery_by_slide.csv`, `cellvit_pq_recovery_overall_summary.csv` | `detection_quality` | per-WSI PQ recovery; per method the equal-WSI mean and the ROI-weighted mean, each with a 95% WSI-cluster bootstrap interval |
| `cellvit_pq_recovery_by_slide_and_quartile.csv`, `cellvit_pq_recovery_quartile_summary.csv` | `detection_quality` | the same within each severity quartile |
| `cellvit_agreement_decomposition_summary.csv` | `detection_quality` | per metric (DQ, SQ, PQ) and condition: equal-WSI and ROI-weighted means with 95% WSI-cluster bootstrap intervals |
| `cellvit_no_detection_profile.csv` | `detection_quality` | `no_predicted_nuclei` rate per condition, pooled and as the equal-WSI mean (mean of per-WSI rates) with a 95% WSI-cluster bootstrap interval |
| `by_cohort/<table>_<cohort>.csv` | `detection_quality` | per-cohort versions of the baseline, recovery, overall, decomposition and no-detection tables |

## `output/analysis/stain_vectors/`

| File | Writer | Contents |
| --- | --- | --- |
| `stain_vectors_desres.csv` | `stain_vectors.py --mode reference` | per core ROI: reference axes `reference_axis{1,2}_{r,g,b}`, singular values, `reference_identifiable`, `reference_qc_reason`, `status`, plus algorithm and QC-threshold provenance columns |
| `stain_vectors_<condition>.csv` | `stain_vectors.py --mode full` | the same columns as `stain_vectors_desres.csv` (whose condition columns repeat the reference, with θ = 0), here holding the condition: `condition_axis{1,2}_{r,g,b}`, `theta_axis1_deg`, `theta_axis2_deg` (acute angle to the matched reference axis, 0–90°), `intra_axis_condition_deg`, `intra_axis_reference_deg`, `delta_intra_axis_deg` (separation difference), `assignment_swapped`, `method_failure`, `method_failure_penalized`, `status`, `error` |
| `stain_vector_qc_summary.json` | `stain_vectors.py` | summary of the last published mode: calibration payload, status counts (reference mode: identifiability counts; full mode: method-failure and axis-swap counts) and SHA-256 checksums of the tables and the script |
| `*.candidate.csv`, `*.candidate.part_<start>_<stop>.csv`, `stain_vector_qc_summary.candidate.json` | `stain_vectors.py` | unpublished candidates and checkpoint parts; parts are removed on `--publish` |
| `stain_geometry_recovery_roi.csv` | `stain_chemistry` | per core ROI × normaliser: Original and method angles, `recovery_H_deg`, `recovery_E_deg`, `recovery_separation_magnitude_deg`, failure flags |
| `stain_geometry_recovery_by_slide.csv`, `stain_geometry_recovery_overall_summary.csv` | `stain_chemistry` | per-WSI medians and their median with a 95% WSI-cluster bootstrap interval, for the `primary` and `all_finite` populations |
| `stain_geometry_recovery_by_slide_and_quartile.csv`, `stain_geometry_recovery_quartile_summary.csv` | `stain_chemistry` | the same within each severity quartile (primary population) |
| `stain_geometry_recovery_cohort_summary.csv` | `stain_chemistry` | the same within each cohort (primary population) |
| `stain_separation_signed_by_slide.csv`, `stain_separation_signed_overall_summary.csv` | `stain_chemistry` | signed separation deviation per condition |

## `output/analysis/embeddings/` (written by `foundation_model_recovery.py`)

| File | Contents |
| --- | --- |
| `fm_recovery_roi.csv` | per encoder × normaliser × ROI: `d_original`, `d_method`, `R_log`, `R_cos` (raw cosine-distance difference) |
| `fm_recovery_by_slide.csv`, `fm_recovery_overall_summary.csv` | per-WSI means of R and, per encoder and method, the equal-WSI mean with its 95% WSI-cluster bootstrap interval |
| `fm_recovery_overall_cosine_sensitivity.csv` | the same summary on the raw cosine-distance difference |
| `fm_recovery_by_slide_and_quartile.csv`, `fm_recovery_quartile_summary.csv` | the same within each severity quartile |
| `fm_recovery_cohort_summary.csv` | the same within each cohort |
| `fm_baseline_distance_by_slide.csv`, `fm_baseline_distance_summary.csv` | the Original's cosine distance to the reference per encoder (per WSI; pooled and equal-WSI summaries), with the different-WSI null distance |
| `fm_null_ratio_by_slide.csv`, `fm_null_ratio_summary.csv` | each condition's distance to the reference divided by the encoder's different-WSI null distance; the summary interval re-estimates the null in each bootstrap replicate |
| `fm_displacement_decomposition.csv` | per encoder and condition, the share of the mean squared displacement from the reference carried by the common offset (the mean displacement), bias-corrected, with a basic bootstrap interval; the point and both bounds are clipped to [0, 1] |
| `fm_directionality.csv` | per encoder × method, relative to the Original → reference gap: travel (distance moved), aim (cosine to the gap), share of the gap closed and the margin over the break-even aim (`required_aim` = travel / 2), each with an interval |

## `output/analysis/cross_endpoint/` (written by `cross_endpoint_synthesis.py`)

| File | Contents |
| --- | --- |
| `cross_endpoint_matrix.csv` | one row per endpoint × method: effect, 95% interval, unit, estimator, population, figure of origin and the method's rank on that endpoint (`rank_within_endpoint`, 1 = largest effect); colour, stain H, stain E, stain separation and CellViT are read from the owning figure's summary table; representation is estimated here as the equal-WSI mean of the encoder-averaged per-WSI value, with `encoder_min` / `encoder_max` and the same estimate over the four pathology encoders (`*_without_resnet50`) |
| `cross_endpoint_within_wsi_concordance.csv` | within each WSI, the rank correlation of the five methods between two endpoints, summarised over WSIs: counts of WSIs with a positive and a negative correlation, exact sign test, median, and mean with a bootstrap interval |
| `cross_endpoint_within_wsi_sensitivity.csv` | the same summary recomputed (`analysis`, `subset`): image-versus-CellViT on WSIs with at least 0, 10 and 100 ROIs; every pair with each method left out; representation-versus-CellViT per encoder and over the four pathology encoders |
| `cross_endpoint_selection_contrasts.csv`, `cross_endpoint_selection_composition.csv` | CellViT outcome of each selection strategy (no normalisation, each fixed method, a per-WSI choice by each image endpoint, also with each method left out of the candidates, and the per-WSI best and worst), as paired differences on a shared WSI resample, and the method each rule picks per WSI |
| `cross_endpoint_concordance.csv`, `cross_endpoint_rank_gap.csv`, `cross_endpoint_robustness.csv` | across-method rank correlation, per-method rank gap, and leave-one-cohort / leave-one-endpoint-out checks |

## `output/analysis/slide_age/` (written by `slide_age.py`)

| File | Contents |
| --- | --- |
| `slide_age_by_slide.csv` | one row per cohort-1 and cohort-3 case, cohort 1 first: `slide_id`, `split`, `tumour_type`, `staining_year`, `n_roi_pairs`, `n_roi_used`, `n_excluded_tissue`, `n_excluded_black` (an ROI that fails both rules is counted under tissue), `n_roi_error`, `n_shift_rejected`, `baseline_delta_e_median` (the median ΔE00 of the kept ROIs) |
| `slide_age_summary.csv` | one row per stratum (`stratum_kind` `all`, `tumour_type` or `set` for cohort 1, then `cohort` for cohort 3): the number of cases, the median and range of the staining year, the median and quartiles of `baseline_delta_e_median`, and Spearman's ρ with its 95% bootstrap interval (`spearman_rho`, `rho_ci_low`, `rho_ci_high`, `n_boot_valid`); for `all` the ρ is pooled within tumour types, and it is empty for `other` (several tumour types) and for the `set` rows |

## Figures

Every panel is a separate PDF with vector graphics and text (fonts embedded as
TrueType; the image tiles of Figure 2a are embedded as JPEG) for assembly
elsewhere; all are written on fixed canvases so that the panels of a figure
tile without rescaling. Figures 2–6 and Supplementary Figure 2 are drawn at
printed size (170 mm wide); Supplementary Figure 1's panels are drawn at the
same scale, 56.7 mm each (about 227 mm assembled).

| Experiment | Directory | PDF | Figure / panel |
| --- | --- | --- | --- |
| `qualitative_panel` | `figure/colour_fidelity/` | `qualitative_examples.pdf` | Figure 2a |
| `colour_fidelity` | `figure/colour_fidelity/` | `baseline_delta_e_distribution.pdf` | Figure 2b |
| | | `delta_e_recovery_overall.pdf` | Figure 2c |
| | | `delta_e_recovery_by_quartile.pdf` | Figure 2d |
| | | `delta_e_after_normalisation_by_baseline.pdf` | Figure 2e |
| `stain_chemistry` | `figure/stain_chemistry/` | `od_stain_geometry_schematic.pdf` | Figure 3a |
| | | `stain_vector_H_recovery_overall.pdf` | Figure 3b |
| | | `stain_vector_E_recovery_overall.pdf` | Figure 3c |
| | | `stain_separation_signed_deviation.pdf` | Figure 3d |
| | | `stain_separation_magnitude_recovery.pdf` | Figure 3e |
| | | `stain_geometry_recovery_by_quartile.pdf` | Figure 3f |
| | | `stain_geometry_recovery_by_cohort.pdf` | Figure 3g |
| `detection_quality` | `figure/detection_quality/` | `baseline_pq_distribution.pdf` | Figure 4a |
| | | `no_detection_profile.pdf` | Figure 4b |
| | | `pq_recovery_overall.pdf` | Figure 4c |
| | | `pq_recovery_by_quartile.pdf` | Figure 4d |
| | | `agreement_decomposition.pdf` | Figure 4e |
| | `figure/detection_quality/by_cohort/` | `{baseline_pq_distribution, no_detection_profile, pq_recovery_overall, agreement_decomposition}_<cohort>.pdf` | Supplementary Figure 1 (rows = cohorts) |
| `foundation_model` | `figure/foundation_model/` | `fm_recovery_overall.pdf` | Figure 5a |
| | | `fm_null_ratio.pdf` | Figure 5b |
| | | `fm_displacement_decomposition.pdf` | Figure 5c |
| | | `fm_recovery_by_quartile.pdf` | Figure 5d |
| | `figure/foundation_model/supp/` | `fm_baseline_distance_by_cohort.pdf` | Supplementary Figure 2a |
| | | `fm_recovery_by_cohort.pdf` | Supplementary Figure 2b |
| `cross_endpoint` | `figure/cross_endpoint/` | `cross_endpoint_fidelity_vs_task.pdf` | Figure 6 |

## Tracked metadata files

`metadata/roi_eligibility_manifest.csv` and `metadata/common_eligible_rois.csv`
are written by `analysis/roi_eligibility.py`; `metadata/roi_qc_exclusions.csv` is
curated by hand and read by it. ROIs are keyed by (`case_id`, `x_coord`,
`y_coord`). `analysis/roi_eligibility.py` also writes
`metadata/roi_eligibility_summary.json` (git-ignored, not tracked): the
population definitions and rules, the severity cut points, and the ROI count of
each population (overall and by cohort) and its WSI count.

### `roi_eligibility_manifest.csv`

One row per candidate ROI (test cases only), sorted by ROI key.

| Column(s) | Meaning |
| --- | --- |
| `case_id`, `x_coord`, `y_coord`, `cohort` | ROI key and cohort |
| `baseline_delta_e_mean`, `tissue_fraction` | the Original's ΔE00 and the reference tissue fraction, from `delta_e_original.csv` |
| `has_delta_e_<condition>` | a valid ΔE00 row exists for the condition |
| `eligible_core`, `core_exclusion_reason` | core flag; reason `missing_image_output:<conditions>`, `tissue_fraction_below_floor:<floor>` or `qc_exclusion:<reason>` |
| `severity_quartile`, `global_upper_25pct`, `global_upper_20pct`, `global_upper_10pct` | severity strata on `eligible_core` (empty / false outside it) |
| `has_stain_geometry_all_finite_<condition>` | a finite, error-free matched-axis row exists for the condition (full pass only) |
| `has_stain_geometry_reference_row`, `stain_geometry_reference_identifiable`, `stain_geometry_reference_qc_reason` | the `desres` reference row and its identifiability QC (full pass only) |
| `eligible_stain_geometry_all_finite`, `eligible_stain_geometry_primary`, `stain_geometry_exclusion_reason` | stain-geometry populations; reason `not_core_eligible`, `reference_nonidentifiable:<reason>` or `missing_or_invalid_stain_geometry:<conditions>` (full pass only) |
| `has_cellvit_evaluable_<condition>`, `cellvit_nr_cell_<condition>` | the condition's CellViT row is evaluable, and its reference nuclei count (full pass only) |
| `eligible_cellvit`, `cellvit_exclusion_reason` | CellViT population; reason `not_core_eligible` or `absent_or_not_evaluable_in_cellvit:<conditions>` (full pass only) |

### `common_eligible_rois.csv`

The `eligible_core` rows of the manifest with the columns `case_id`, `x_coord`,
`y_coord`, `cohort`, `baseline_delta_e_mean`, `tissue_fraction`,
`severity_quartile`, `global_upper_25pct`, `global_upper_20pct`,
`global_upper_10pct` and, after the full pass, `eligible_stain_geometry_all_finite`,
`stain_geometry_reference_identifiable`, `eligible_stain_geometry_primary` and
`eligible_cellvit`.

### `roi_qc_exclusions.csv`

The curated list of ROIs removed from `eligible_core` for image artefacts that
the automatic rules do not catch (for example tiles that reach into black
out-of-scan padding, whose black pixels pass the OD tissue mask). Columns:
`case_id`, `x_coord`, `y_coord`, `reason` (copied into
`core_exclusion_reason` as `qc_exclusion:<reason>`), and the free-text `note` and
`decided`, which the code does not read. An ROI already excluded by an automatic
rule keeps that rule's reason.
