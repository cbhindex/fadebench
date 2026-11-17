#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Foundation-model representation recovery (Figure 5) source tables.

Reads the ROI-level tile embeddings produced by ``analysis/extract_embeddings.py``
(one HDF5 per encoder x condition) and writes every table Figure 5 needs into
``output/analysis/embeddings/``.

Question. Does stain normalisation move a faded ROI's foundation-model
representation towards the representation of its paired destained-restained
reference, and is the answer consistent across encoders?

Estimand. Distances are cosine distances to the ROI's own paired reference,
computed inside each encoder's own feature space:

    d_e(c, i) = 1 - cos( emb_e(condition c, ROI i), emb_e(reference, ROI i) )

The primary quantity is the paired log distance ratio

    R_e(m, i) = log2( d_e(original, i) / d_e(method m, i) )

so that positive means the normalised ROI sits closer to its paired reference
than the faded Original does, matching the direction convention of Figures 2-4.
R = -1 means the distance doubled; the panels also report 2^-R as a fold change.

The log ratio expresses proportional distance recovery on a dimensionless
scale across encoders. The raw cosine difference is retained as a within-encoder
sensitivity column.

Estimator. Per-ROI quantities (the log ratio, the raw cosine difference and the
directionality terms) are summarised by the equal-WSI mean (the mean of per-WSI
means), which gives each WSI equal weight. Uncertainty is a 2,000x WSI-cluster
bootstrap. Two supporting quantities are estimated differently:

- the unrelated-ROI null is the mean cosine distance over every ordered pair of
  reference ROIs from different WSIs; the distance-to-null ratio divides the
  equal-WSI mean distance by it, and each bootstrap replicate re-estimates both
  from the resampled WSIs, so the interval carries the null's uncertainty;
- the common-offset share of the displacement (column ``systematic_fraction``)
  is a ratio of sums over the pooled ROIs; resampling inflates its squared mean,
  so it is reported bias-corrected with a basic bootstrap interval (see
  ``_systematic_fraction``).

Population. The ``eligible_core`` manifest (``metadata/common_eligible_rois.csv``,
hold-out WSIs only). Every manifest key must be present in every embedding file
(each encoder x condition, the reference included); a missing key is an error.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ENCODERS = ["uni_v2", "virchow", "conch_v15", "phikon_v2", "resnet50"]
ENCODER_LABEL = {
    "uni_v2": "UNI-v2",
    "virchow": "Virchow",
    "conch_v15": "CONCH-v1.5",
    "phikon_v2": "Phikon-v2",
    "resnet50": "ResNet50",
}
REFERENCE = "desres"
BASELINE = "original"
METHODS = ["reinhard", "macenko", "vahadane", "pix2pix", "stainnet"]
CONDITIONS = [BASELINE] + METHODS
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]

BOOTSTRAP_REPS = 2_000
BOOTSTRAP_SEED = 20_260_827


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def _atomic_write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, float_format="%.8f")
    tmp.replace(path)
    print(f"  -> {Path(*path.parts[-3:])}")


def load_population(workspace: Path):
    """The frozen eligible_core manifest: ROI keys, WSI, cohort, severity stratum."""
    manifest = pd.read_csv(workspace / "metadata" / "common_eligible_rois.csv")
    manifest["key"] = (
        manifest["case_id"].astype(str)
        + "_" + manifest["x_coord"].astype(str)
        + "_" + manifest["y_coord"].astype(str)
    )
    manifest = manifest.sort_values("key").reset_index(drop=True)
    missing = {"case_id", "cohort", "severity_quartile"} - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    return manifest


def _read_matrix(path: Path, keys) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        try:
            return np.stack([np.asarray(handle[k], dtype=np.float32) for k in keys])
        except KeyError as exc:  # a key the manifest expects is absent
            raise KeyError(f"{path.name}: missing ROI key {exc}") from exc


def _unit(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("non-finite or zero-norm embedding encountered")
    return matrix / norm


# ---------------------------------------------------------------------------
# Per-encoder measurement
# ---------------------------------------------------------------------------
def measure_encoder(emb_dir: Path, encoder: str, manifest: pd.DataFrame):
    """Paired distances, the unrelated-ROI (different-WSI) null, and the displacement split.

    Returns (roi_table, absolute, per_slide_distance, null_scalar, null_parts,
    displacement_parts, directionality):

    - ``roi_table``: per ROI x method paired distances and the log/cosine ratios;
    - ``absolute``: per condition, the mean distance to the reference and the
      different-WSI null;
    - ``per_slide_distance``: per condition x WSI mean distance to the reference;
    - ``null_scalar``: the different-WSI null distance for this encoder;
    - ``null_parts``: per WSI pair, the summed distance and the number of ROI
      pairs, so the null can be re-estimated in each bootstrap replicate;
    - ``displacement_parts``: per-WSI partial sums, so the systematic fraction
      can be bootstrapped without re-reading the embeddings;
    - ``directionality``: per ROI x method travel, aim, closed share and the
      break-even margin.
    """
    keys = manifest["key"].tolist()
    case = manifest["case_id"].to_numpy().astype(str)
    slide_order, slide_index = np.unique(case, return_inverse=True)
    slide_counts = np.bincount(slide_index, minlength=len(slide_order)).astype(np.float64)
    root = emb_dir / encoder

    reference = _unit(_read_matrix(root / f"embeddings_{REFERENCE}.h5", keys))

    # Null scale: how far apart are the references of two ROIs from different
    # WSIs? This is a property of the reference set, so it is one scalar per
    # encoder and gives the panels a "distance to unrelated tissue" yardstick: the
    # mean over every ordered pair of ROIs from different WSIs. With s_a the sum of
    # WSI a's unit reference vectors, the summed distance over the ROI pairs of
    # WSIs a != b is n_a n_b - s_a . s_b, so per-WSI-pair sums give the null and
    # let a bootstrap replicate re-estimate it from its resampled WSIs.
    reference_sum = np.zeros((len(slide_order), reference.shape[1]), dtype=np.float64)
    np.add.at(reference_sum, slide_index, reference.astype(np.float64))
    pair_count = np.outer(slide_counts, slide_counts)
    pair_distance = pair_count - reference_sum @ reference_sum.T
    np.fill_diagonal(pair_count, 0.0)       # pairs within one WSI are not unrelated
    np.fill_diagonal(pair_distance, 0.0)
    null_parts = {"pair_distance": pair_distance, "pair_count": pair_count}
    null_scalar = float(pair_distance.sum() / pair_count.sum())
    del reference_sum

    # The faded baseline is needed on its own for the directionality decomposition.
    original = _unit(_read_matrix(root / f"embeddings_{BASELINE}.h5", keys))
    gap = (reference - original).astype(np.float64)          # the Original-to-reference gap
    gap_sq = (gap * gap).sum(1)
    gap_norm = np.sqrt(gap_sq)

    distances = {}
    parts = {}
    direction_rows = []
    for condition in CONDITIONS:
        matrix = _unit(_read_matrix(root / f"embeddings_{condition}.h5", keys))
        distances[condition] = 1.0 - (matrix * reference).sum(1).astype(np.float64)
        if condition != BASELINE:
            # Decompose what normalisation actually did, relative to what would have
            # helped. travel = how far it moved in units of the Original-to-reference
            # gap; aim = cosine of the angle to that gap (1 = perfectly aimed, 0 =
            # unrelated); closed = the share of the gap actually closed.
            change = (matrix - original).astype(np.float64)
            change_norm = np.linalg.norm(change, axis=1)
            projection = (change * gap).sum(1)
            direction_rows.append(pd.DataFrame({
                "encoder": encoder, "method": condition, "key": keys, "case_id": case,
                "travel": change_norm / gap_norm,
                "aim": projection / (change_norm * gap_norm),
                "closed": projection / gap_sq,
            }))
            del change
        # Displacement of this condition from the reference, on the unit sphere.
        # Split into the common offset (the mean displacement over ROIs, which one
        # offset could undo) and the ROI-specific variation around it, via per-WSI
        # partial sums. Grouping is done with numpy so the result does not depend
        # on the pandas version.
        displacement = (matrix - reference).astype(np.float64)
        sum_vec = np.zeros((len(slide_order), displacement.shape[1]), dtype=np.float64)
        np.add.at(sum_vec, slide_index, displacement)
        sum_sq = np.zeros(len(slide_order), dtype=np.float64)
        np.add.at(sum_sq, slide_index, (displacement ** 2).sum(1))
        parts[condition] = {"sum_vec": sum_vec, "sum_sq": sum_sq, "n": slide_counts}
        del matrix, displacement
    del reference, original, gap
    directionality = pd.concat(direction_rows, ignore_index=True)
    # Break-even geometry. Embeddings are L2-normalised, so cosine distance is a
    # monotone function of Euclidean distance on the unit sphere and the condition
    # for a method to land closer to the reference is exact: writing the
    # Original-to-reference gap as g and the change from the Original to the
    # normalised ROI as u, the new squared distance is
    # |u - g|^2 = |g|^2 (travel^2 + 1 - 2 travel aim), which is below
    # |g|^2 exactly when aim > travel / 2. The line aim = travel / 2 is therefore
    # the boundary between getting closer and getting further, per ROI.
    directionality["required_aim"] = directionality["travel"] / 2.0
    directionality["margin"] = directionality["aim"] - directionality["required_aim"]

    baseline = distances[BASELINE]
    rows = []
    for method in METHODS:
        d_method = distances[method]
        rows.append(pd.DataFrame({
            "encoder": encoder,
            "method": method,
            "key": keys,
            "case_id": case,
            "cohort": manifest["cohort"].to_numpy(),
            "severity_quartile": manifest["severity_quartile"].to_numpy(),
            "d_original": baseline,
            "d_method": d_method,
            # primary: positive = closer to the paired reference than Original
            "R_log": np.log2(baseline / d_method),
            # within-encoder sensitivity, same sign convention
            "R_cos": baseline - d_method,
        }))
    roi_table = pd.concat(rows, ignore_index=True)
    if not np.isfinite(roi_table["R_log"]).all():
        raise ValueError(f"{encoder}: non-finite log ratio (a zero distance?)")

    absolute = pd.DataFrame({
        "encoder": encoder,
        "condition": CONDITIONS,
        "null_distance_different_wsi": null_scalar,
    })
    absolute["d_mean"] = [float(distances[c].mean()) for c in CONDITIONS]
    per_slide_distance = pd.concat(
        [pd.DataFrame({"encoder": encoder, "condition": c, "case_id": case,
                       "d": distances[c]}) for c in CONDITIONS],
        ignore_index=True,
    ).groupby(["encoder", "condition", "case_id"], as_index=False)["d"].mean()
    return roi_table, absolute, per_slide_distance, null_scalar, null_parts, parts, directionality


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------
def _cluster_draws(n_slides: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_slides, size=(BOOTSTRAP_REPS, n_slides))


def _equal_wsi_mean(long: pd.DataFrame, value: str, groups, seed: int):
    """Equal-WSI mean (mean of per-WSI means) with a WSI-cluster bootstrap CI.

    Returns the per-WSI means (for the panel scatter) and a per-group summary.
    """
    per_slide = (
        long.groupby(groups + ["case_id"], as_index=False)[value]
        .mean()
        .rename(columns={value: "estimate"})
    )
    slides = sorted(long["case_id"].astype(str).unique())
    draws = _cluster_draws(len(slides), seed=seed)

    summary_rows = []
    for key, block in per_slide.groupby(groups, sort=False):
        values = (
            block.set_index(block["case_id"].astype(str))
            .reindex(slides)["estimate"].to_numpy(dtype=float)
        )
        if not np.isfinite(values).all():
            raise ValueError(f"{key}: a contributing WSI is missing")
        boot = values[draws].mean(axis=1)
        lower, upper = np.quantile(boot, [0.025, 0.975])
        row = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
        row.update({
            "wsi_mean": float(values.mean()),
            "wsi_ci_lower": float(lower),
            "wsi_ci_upper": float(upper),
            "n_slides": int(len(slides)),
            "n_rois": int(block.shape[0] and long.groupby(groups).size().loc[key]),
            "bootstrap_reps": BOOTSTRAP_REPS,
        })
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary["significant"] = (summary["wsi_ci_upper"] < 0) | (summary["wsi_ci_lower"] > 0)
    # Fold change: how many times further from the paired reference.
    summary["fold_further"] = 2.0 ** (-summary["wsi_mean"])
    return per_slide, summary


def _systematic_fraction(parts, encoder: str, slides, draws):
    """Share of the squared displacement carried by the common offset.

    With v_i the displacement of ROI i from its reference, the share is
    ||mean v||^2 / mean ||v||^2 over the pooled ROIs: the part of the mean squared
    displacement that one constant offset (the mean displacement) accounts for.
    100% would mean a pure domain shift that a single offset could undo; the
    remainder is ROI-specific variation around that offset.

    The squared norm of a mean is biased upwards (it adds the variance of the
    mean), and resampling WSIs adds that bias again, so a percentile interval
    would sit above the estimate. The point is therefore the bootstrap
    bias-corrected estimate 2 * theta - mean(theta*), and the interval the basic
    bootstrap interval (2 * theta - q97.5, 2 * theta - q2.5). The share lies in
    [0, 1] by construction, so all three are clipped to that range; a correction
    that crosses a bound is clipped rather than reported outside it.
    """
    rows = []
    for condition, part in parts.items():
        # parts are numpy arrays ordered by sorted case_id, which equals ``slides``
        vec = np.asarray(part["sum_vec"], dtype=float)
        sq = np.asarray(part["sum_sq"], dtype=float)
        n = np.asarray(part["n"], dtype=float)
        if vec.shape[0] != len(slides):
            raise ValueError("slide ordering mismatch in the displacement parts")

        def fraction(idx):
            total_n = n[idx].sum()
            mean_vec = vec[idx].sum(0) / total_n
            return float((mean_vec ** 2).sum() / (sq[idx].sum() / total_n))

        plug_in = fraction(np.arange(len(slides)))
        boot = np.array([fraction(d) for d in draws])
        lower, upper = np.quantile(boot, [0.025, 0.975])
        point, ci_lower, ci_upper = np.clip(
            [2.0 * plug_in - float(boot.mean()), 2.0 * plug_in - float(upper),
             2.0 * plug_in - float(lower)], 0.0, 1.0)
        rows.append({
            "encoder": encoder, "condition": condition,
            "systematic_fraction": float(point),
            "systematic_ci_lower": float(ci_lower),
            "systematic_ci_upper": float(ci_upper),
            "n_slides": len(slides), "bootstrap_reps": len(draws),
        })
    return pd.DataFrame(rows)


def _null_ratio_summary(per_slide_distance: pd.DataFrame, null_parts, slides,
                        n_rois: int, seed: int) -> pd.DataFrame:
    """Distance to the paired reference as a multiple of the unrelated-ROI null.

    The point is the equal-WSI mean distance divided by the null. The null is
    estimated from the same WSIs, so each bootstrap replicate re-estimates it from
    its resampled WSIs together with the numerator; pairs of copies of one WSI
    are not "different WSIs" and are left out (the pair matrices have a zero
    diagonal).
    """
    draws = _cluster_draws(len(slides), seed=seed)
    weights = np.stack([np.bincount(d, minlength=len(slides)) for d in draws]).astype(np.float64)
    rows = []
    for encoder, parts in null_parts.items():
        null = float(parts["pair_distance"].sum() / parts["pair_count"].sum())
        null_boot = (np.einsum("ra,ab,rb->r", weights, parts["pair_distance"], weights)
                     / np.einsum("ra,ab,rb->r", weights, parts["pair_count"], weights))
        block = per_slide_distance.loc[per_slide_distance["encoder"].eq(encoder)]
        for condition in CONDITIONS:
            rows_c = block.loc[block["condition"].eq(condition)]
            values = (rows_c.set_index(rows_c["case_id"].astype(str))
                      .reindex(slides)["d"].to_numpy(dtype=float))
            if not np.isfinite(values).all():
                raise ValueError(f"{encoder} x {condition}: a contributing WSI is missing")
            lower, upper = np.quantile(values[draws].mean(axis=1) / null_boot, [0.025, 0.975])
            rows.append({
                "encoder": encoder, "condition": condition,
                "wsi_mean": float(values.mean() / null),
                "wsi_ci_lower": float(lower), "wsi_ci_upper": float(upper),
                "n_slides": len(slides), "n_rois": n_rois,
                "bootstrap_reps": BOOTSTRAP_REPS,
                "null_distance_different_wsi": null,
            })
    return pd.DataFrame(rows).sort_values(["encoder", "condition"]).reset_index(drop=True)


def build_analysis(emb_dir: Path, workspace: Path, out_dir: Path):
    manifest = load_population(workspace)
    slides = sorted(manifest["case_id"].astype(str).unique())
    print(f"population: {len(manifest):,} ROIs, {len(slides)} WSIs "
          f"(the eligible_core manifest; every key is present in all 35 embedding files)")

    roi_tables, absolutes, per_slide_distances, systematic, directions = [], [], [], [], []
    null_parts = {}
    draws = _cluster_draws(len(slides), seed=BOOTSTRAP_SEED + 90)
    for encoder in ENCODERS:
        print(f"  measuring {ENCODER_LABEL[encoder]} ...", flush=True)
        roi, absolute, per_slide_d, null, null_parts[encoder], parts, direction = measure_encoder(
            emb_dir, encoder, manifest)
        roi_tables.append(roi)
        absolutes.append(absolute)
        per_slide_distances.append(per_slide_d)
        systematic.append(_systematic_fraction(parts, encoder, slides, draws))
        directions.append(direction)
        print(f"    baseline d(Original,Reference) mean={absolute.loc[0,'d_mean']:.4f} "
              f"| different-WSI null={null:.4f}")
    roi = pd.concat(roi_tables, ignore_index=True)
    absolute = pd.concat(absolutes, ignore_index=True)
    per_slide_distance = pd.concat(per_slide_distances, ignore_index=True)
    systematic = pd.concat(systematic, ignore_index=True)

    out: dict[str, pd.DataFrame] = {"roi": roi}

    # Headline recovery: equal-WSI mean of the paired log distance ratio.
    by_slide, overall = _equal_wsi_mean(roi, "R_log", ["encoder", "method"], BOOTSTRAP_SEED)
    out["recovery_by_slide"] = by_slide
    out["recovery_overall"] = overall

    # Within-encoder sensitivity on the raw cosine difference.
    _, overall_cos = _equal_wsi_mean(roi, "R_cos", ["encoder", "method"], BOOTSTRAP_SEED + 1)
    out["recovery_overall_cosine"] = overall_cos.drop(columns=["fold_further"])

    # Recovery by colour-difference quartile (Figure 5d), over the frozen
    # eligible_core quartiles.
    quartile_slide, quartile_summary = [], []
    for index, quartile in enumerate(QUARTILES):
        subset = roi.loc[roi["severity_quartile"].eq(quartile)]
        block_slide, block = _equal_wsi_mean(
            subset, "R_log", ["encoder", "method"], BOOTSTRAP_SEED + 10 + index
        )
        block_slide.insert(0, "severity_quartile", quartile)
        block.insert(0, "severity_quartile", quartile)
        quartile_slide.append(block_slide)
        quartile_summary.append(block)
    out["recovery_by_slide_quartile"] = pd.concat(quartile_slide, ignore_index=True)
    out["recovery_by_quartile"] = pd.concat(quartile_summary, ignore_index=True)

    # Baseline scale per encoder: the Original's distance to its reference, from
    # which R is measured.
    baseline = roi.loc[roi["method"].eq(METHODS[0])]
    out["baseline_distance_by_slide"] = (
        baseline.groupby(["encoder", "case_id"], as_index=False)
        .agg(n_rois=("d_original", "size"), d_mean=("d_original", "mean"),
             d_median=("d_original", "median"))
    )
    # d_mean is the pooled ROI mean; d_mean_equal_wsi is the mean of the per-WSI
    # means over all WSIs. Supplementary Figure 2a draws the per-WSI means
    # (baseline_distance_by_slide) by cohort, with each cohort's own mean.
    out["baseline_distance"] = (
        baseline.groupby("encoder", as_index=False)
        .agg(n_rois=("d_original", "size"), d_mean=("d_original", "mean"),
             d_median=("d_original", "median"), d_p05=("d_original", lambda s: s.quantile(0.05)),
             d_p95=("d_original", lambda s: s.quantile(0.95)))
        .merge(out["baseline_distance_by_slide"].groupby("encoder", as_index=False)
               .agg(n_slides=("d_mean", "size"), d_mean_equal_wsi=("d_mean", "mean")),
               on="encoder")
        .merge(absolute.loc[absolute["condition"].eq(BASELINE),
                            ["encoder", "null_distance_different_wsi"]], on="encoder")
    )

    # Distance relative to the different-WSI null, per condition (Original included).
    # The per-WSI ratios use the point null; the summary interval re-estimates the
    # null in every bootstrap replicate (``_null_ratio_summary``).
    null_map = absolute.drop_duplicates("encoder").set_index("encoder")["null_distance_different_wsi"]
    ratio = per_slide_distance.copy()
    ratio["null_ratio"] = ratio["d"] / ratio["encoder"].map(null_map).to_numpy()
    out["null_ratio_by_slide"] = (
        ratio.groupby(["encoder", "condition", "case_id"], as_index=False)["null_ratio"]
        .mean().rename(columns={"null_ratio": "estimate"})
    )
    out["null_ratio"] = _null_ratio_summary(
        per_slide_distance, null_parts, slides, len(manifest), BOOTSTRAP_SEED + 40
    )

    out["displacement_decomposition"] = systematic

    # Per-cohort replicate of the headline estimand (Supplementary Figure 2b). The
    # train/val split is entirely cohort 1, so cohort 1 is in-distribution for the
    # two learned normalisers and cohorts 2 and 3 are not.
    cohort_summary = []
    for index, cohort in enumerate(sorted(roi["cohort"].astype(str).unique())):
        subset = roi.loc[roi["cohort"].astype(str).eq(cohort)]
        _, block = _equal_wsi_mean(
            subset, "R_log", ["encoder", "method"], BOOTSTRAP_SEED + 70 + index
        )
        block.insert(0, "cohort", cohort)
        cohort_summary.append(block)
    out["recovery_by_cohort"] = pd.concat(cohort_summary, ignore_index=True)

    # Directionality: is the method ranking about moving less, or about aiming better?
    direction = pd.concat(directions, ignore_index=True)
    _, travel = _equal_wsi_mean(direction, "travel", ["encoder", "method"], BOOTSTRAP_SEED + 60)
    _, aim = _equal_wsi_mean(direction, "aim", ["encoder", "method"], BOOTSTRAP_SEED + 61)
    _, closed = _equal_wsi_mean(direction, "closed", ["encoder", "method"], BOOTSTRAP_SEED + 62)
    _, margin = _equal_wsi_mean(direction, "margin", ["encoder", "method"], BOOTSTRAP_SEED + 63)
    keep = ["encoder", "method", "wsi_mean", "wsi_ci_lower", "wsi_ci_upper"]
    out["directionality"] = (
        travel[keep].rename(columns={"wsi_mean": "travel", "wsi_ci_lower": "travel_ci_lower",
                                     "wsi_ci_upper": "travel_ci_upper"})
        .merge(aim[keep].rename(columns={"wsi_mean": "aim", "wsi_ci_lower": "aim_ci_lower",
                                         "wsi_ci_upper": "aim_ci_upper"}),
               on=["encoder", "method"])
        .merge(closed[keep].rename(columns={"wsi_mean": "closed", "wsi_ci_lower": "closed_ci_lower",
                                            "wsi_ci_upper": "closed_ci_upper"}),
               on=["encoder", "method"])
        .merge(margin[keep].rename(columns={"wsi_mean": "margin", "wsi_ci_lower": "margin_ci_lower",
                                            "wsi_ci_upper": "margin_ci_upper"}),
               on=["encoder", "method"])
    )
    out["directionality"]["required_aim"] = out["directionality"]["travel"] / 2.0
    # The break-even rule is an exact identity per ROI, so it is checked rather
    # than tabulated: the run prints how often aim > travel / 2 agrees in sign
    # with landing closer and stops below 99.9% (floating-point ties at the
    # boundary).
    joined = direction.merge(roi[["encoder", "method", "key", "R_log"]],
                             on=["encoder", "method", "key"], how="inner", validate="one_to_one")
    if len(joined) != len(direction):
        raise ValueError("directionality and ROI tables do not align one-to-one")
    agreement = float((np.sign(joined["margin"]) == np.sign(joined["R_log"])).mean())
    print(f"  break-even rule (aim > travel/2) vs measured outcome: "
          f"{agreement:.5f} per-ROI sign agreement over {len(joined):,} rows")
    if agreement < 0.999:
        raise ValueError(f"break-even identity violated: agreement {agreement:.5f}")

    filenames = {
        "roi": "fm_recovery_roi.csv",
        "recovery_by_slide": "fm_recovery_by_slide.csv",
        "recovery_overall": "fm_recovery_overall_summary.csv",
        "recovery_overall_cosine": "fm_recovery_overall_cosine_sensitivity.csv",
        "recovery_by_slide_quartile": "fm_recovery_by_slide_and_quartile.csv",
        "recovery_by_quartile": "fm_recovery_quartile_summary.csv",
        "baseline_distance": "fm_baseline_distance_summary.csv",
        "baseline_distance_by_slide": "fm_baseline_distance_by_slide.csv",
        "null_ratio": "fm_null_ratio_summary.csv",
        "null_ratio_by_slide": "fm_null_ratio_by_slide.csv",
        "displacement_decomposition": "fm_displacement_decomposition.csv",
        "directionality": "fm_directionality.csv",
        "recovery_by_cohort": "fm_recovery_cohort_summary.csv",
    }
    for key, filename in filenames.items():
        _atomic_write_table(out[key], out_dir / filename)
    return out


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build the Figure 5 foundation-model recovery tables.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--workspace", default=str(project_root))
    parser.add_argument(
        "--embeddings_dir",
        default=os.path.join(os.environ.get("FADEBENCH_DATA_ROOT", str(project_root / "data")), "embeddings"),
        help="Directory holding one subdirectory per encoder.",
    )
    parser.add_argument("--out_dir", default=None,
                        help="Defaults to <workspace>/output/analysis/embeddings")
    args = parser.parse_args()

    workspace = Path(args.workspace).expanduser().resolve()
    out_dir = Path(args.out_dir) if args.out_dir else workspace / "output" / "analysis" / "embeddings"
    print("\n=== foundation-model representation recovery (Figure 5) ===")
    build_analysis(Path(args.embeddings_dir).expanduser().resolve(), workspace, out_dir)


if __name__ == "__main__":
    main()
