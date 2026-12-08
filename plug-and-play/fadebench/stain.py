"""Stain-vector geometry: matched optical-density (OD) stain axes per ROI.

Two matched OD stain axes are estimated per ROI with a Macenko-style
two-dimensional SVD plane. The axes are estimated directions, not chemical
measurements and not annotated H/E truth. The reference ROI supplies both the
reference basis and the tissue support (pixels whose maximum-channel OD exceeds
``BETA``); every other condition is measured on exactly that support.

Measurement has two stages:

1. reference: for every ROI of the eligibility core list, the axes of the
   reference ROI, their split-half stability and an identifiability QC are
   written to ``<out>/stain/stain_vectors_reference.csv``;
2. conditions: the baseline and every method are measured on the reference
   support, matched to the reference axes (angle ``theta`` for each axis,
   separation, axis swap, method failure) and written to
   ``<out>/stain/stain_vectors_<condition>.csv``.

``summarise_stain`` turns those tables and the eligibility manifest into the
per-ROI recovery table, per-slide medians and slide-cluster bootstrap
summaries (overall, by severity quartile, by group, and the signed separation
deviation).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from PIL import Image

from fadebench.layout import (
    BASELINE,
    REFERENCE,
    ROI_KEY,
    assign_groups,
    index_roi_dir,
    read_slides,
    resolve_methods,
)


Image.MAX_IMAGE_PIXELS = None

STEP_DIR = "stain"
ELIGIBILITY_DIR = "eligibility"
CORE_LIST_NAME = "common_eligible_rois.csv"
MANIFEST_NAME = "roi_eligibility_manifest.csv"
GROUP = "group"

# Algorithm constants (identical to the study's extraction).
ALGORITHM = "macenko_matched_od_axes"
ALGORITHM_VERSION = "2.2.0"
BETA = 0.15
PERCENTILE_LOW = 1.0
PERCENTILE_HIGH = 99.0
MIN_TISSUE_PIXELS = 200
MIN_REFERENCE_S2_S1 = 0.02
MIN_REFERENCE_SEPARATION_DEG = 10.0
MAX_REFERENCE_STABILITY_DEG = 5.0
MIN_REFERENCE_ANCHOR_MARGIN_DEG = 1.0
METHOD_NO_DIRECTION_ANGLE_DEG = 90.0
# Seeds the split-half hash of the reference stability check.
CALIBRATION_SEED = 20_260_716

# Canonical H/E-like OD directions, used only to order the two matched axes
# consistently across ROIs; they are not treated as biological labels.
AXIS1_ANCHOR = np.asarray([0.650, 0.704, 0.286], dtype=np.float64)
AXIS2_ANCHOR = np.asarray([0.072, 0.990, 0.105], dtype=np.float64)
AXIS1_ANCHOR /= np.linalg.norm(AXIS1_ANCHOR)
AXIS2_ANCHOR /= np.linalg.norm(AXIS2_ANCHOR)

AXIS_IDENTITY_RULE = (
    "matched_axes_ordered_by_fixed_od_anchors_not_independent_biological_labels"
)
METHOD_ASSIGNMENT_RULE = "minimum_total_acute_angle_to_paired_reference_axes"
METHOD_FAILURE_RULE = (
    "rank1_nonzero_mean:duplicate_single_ray;no_direction:theta1=theta2=90deg,separation=0deg"
)
MASK_RULE = "max_channel_od_reference_gt_beta_applied_to_all_conditions"

RAW_FLOAT_FORMAT = "%.12g"
SUMMARY_FLOAT_FORMAT = "%.10g"
FATAL_CONDITION_STATUSES = {
    "missing_method_image",
    "shape_mismatch",
    "method_extraction_error",
    "reference_image_missing",
}
FATAL_REFERENCE_STATUSES = {"reference_image_missing", "reference_extraction_error"}

# Summary constants (identical to the study's summary).
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20_260_718
SEVERITY_QUARTILES = ["Q1", "Q2", "Q3", "Q4"]
ENDPOINT_COLUMNS = {
    "H_recovery": "recovery_H_deg",
    "E_recovery": "recovery_E_deg",
    "separation_magnitude_recovery": "recovery_separation_magnitude_deg",
}
POPULATIONS = [
    ("eligible_stain_geometry_primary", "primary"),
    ("eligible_stain_geometry_all_finite", "all_finite"),
]

PathLike = Union[str, Path]


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AxisEstimate:
    """Ordered pair of matched OD rays and the SVD diagnostics behind them."""

    axis1: Optional[np.ndarray]
    axis2: Optional[np.ndarray]
    singular_values: tuple[float, float, float]
    s2_s1: float
    s3_s2: float
    separation_deg: float
    anchor_cost_deg: float
    anchor_margin_deg: float
    anchor_assignment_swapped: bool
    angular_arc_deg: float
    status: str


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna("").astype(str).str.lower().isin({"true", "1", "yes"})


def _unit(vector: Sequence[float]) -> np.ndarray:
    out = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(out))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Cannot normalise a zero/non-finite vector")
    return out / norm


def _acute_angle_deg(left: Sequence[float], right: Sequence[float]) -> float:
    """Acute angle between two unoriented OD rays, bounded to [0, 90]."""
    u = _unit(left)
    v = _unit(right)
    cosine = float(np.clip(abs(float(np.dot(u, v))), 0.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _orient_ray(vector: Sequence[float], mean_od: Sequence[float]) -> np.ndarray:
    """Choose a deterministic sign without changing the underlying ray."""
    out = _unit(vector)
    mean = np.asarray(mean_od, dtype=np.float64)
    score = float(np.dot(out, mean)) if np.linalg.norm(mean) > 1e-12 else float(out.sum())
    if score < 0:
        out = -out
    return out


def _circular_percentiles(
    angles: np.ndarray,
    lower: float = PERCENTILE_LOW,
    upper: float = PERCENTILE_HIGH,
) -> tuple[float, float, float]:
    """Percentiles after cutting the circle at its largest empty angular gap.

    Direct percentiles on ``[-pi, pi]`` collapse two distinct tails whenever
    the projected OD cloud crosses the branch cut. The largest-gap cut makes
    the result invariant to that arbitrary discontinuity.
    """
    values = np.asarray(angles, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError("Need at least two finite angles")
    wrapped = np.mod(values, 2.0 * np.pi)
    ordered = np.sort(wrapped)
    gaps = np.diff(np.concatenate([ordered, ordered[:1] + 2.0 * np.pi]))
    largest = int(np.argmax(gaps))
    start = float(ordered[(largest + 1) % len(ordered)])
    unwrapped = np.mod(wrapped - start, 2.0 * np.pi) + start
    low, high = np.percentile(unwrapped, [lower, upper])
    return float(low), float(high), float(np.degrees(high - low))


def _assign_pair(
    first: Sequence[float],
    second: Sequence[float],
    target1: Sequence[float],
    target2: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, bool, float, float, float, float]:
    """Assign two unoriented rays to two targets by minimum total angle."""
    first_u = _unit(first)
    second_u = _unit(second)
    no_1 = _acute_angle_deg(first_u, target1)
    no_2 = _acute_angle_deg(second_u, target2)
    sw_1 = _acute_angle_deg(second_u, target1)
    sw_2 = _acute_angle_deg(first_u, target2)
    cost_no = no_1 + no_2
    cost_swap = sw_1 + sw_2
    margin = abs(cost_no - cost_swap)
    if cost_swap < cost_no:
        return second_u, first_u, True, cost_swap, margin, sw_1, sw_2
    return first_u, second_u, False, cost_no, margin, no_1, no_2


def _singular_geometry(centered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return singular values and right-singular vectors via a 3x3 Gram matrix."""
    gram = np.asarray(centered, dtype=np.float64).T @ np.asarray(centered, dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    vectors = eigenvectors[:, order]
    singular_values = np.sqrt(eigenvalues)
    return singular_values, vectors


def _collapsed_axis(od_support: np.ndarray, leading_vector: np.ndarray) -> Optional[np.ndarray]:
    mean = np.asarray(od_support, dtype=np.float64).mean(axis=0)
    if np.linalg.norm(mean) > 1e-9:
        return _orient_ray(mean, mean)
    if np.linalg.norm(leading_vector) > 1e-9:
        return _orient_ray(leading_vector, np.ones(3, dtype=np.float64))
    return None


def estimate_axes(od_support: np.ndarray) -> AxisEstimate:
    """Estimate an ordered pair of matched OD rays on already-fixed support.

    ``od_support`` is an N x 3 array of OD values. Fewer than
    ``MIN_TISSUE_PIXELS`` finite rows give status ``insufficient_support``; a
    rank-1 cloud gives ``rank1_collapsed`` (both axes on one ray) or
    ``no_direction``; otherwise the two axes are the 1st and 99th circular
    percentiles of the projected angles in the leading SVD plane.
    """
    od = np.asarray(od_support, dtype=np.float64)
    if od.ndim != 2 or od.shape[1] != 3:
        raise ValueError(f"Expected N x 3 OD values, got {od.shape}")
    finite = np.isfinite(od).all(axis=1)
    od = od[finite]
    if len(od) < MIN_TISSUE_PIXELS:
        return AxisEstimate(
            None, None, (math.nan, math.nan, math.nan), math.nan, math.nan,
            math.nan, math.nan, math.nan, False, math.nan, "insufficient_support",
        )

    mean = od.mean(axis=0)
    singular_values, vectors = _singular_geometry(od - mean)
    s1, s2, s3 = map(float, singular_values)
    s2_s1 = float(s2 / s1) if s1 > 1e-12 else 0.0
    s3_s2 = float(s3 / s2) if s2 > 1e-12 else math.inf

    if s1 <= 1e-12 or s2_s1 <= 1e-8:
        ray = _collapsed_axis(od, vectors[:, 0])
        if ray is None:
            return AxisEstimate(
                None, None, (s1, s2, s3), s2_s1, s3_s2, math.nan,
                math.nan, math.nan, False, 0.0, "no_direction",
            )
        ordered1, ordered2, swapped, cost, margin, _, _ = _assign_pair(
            ray, ray, AXIS1_ANCHOR, AXIS2_ANCHOR
        )
        return AxisEstimate(
            ordered1, ordered2, (s1, s2, s3), s2_s1, s3_s2, 0.0,
            cost, margin, swapped, 0.0, "rank1_collapsed",
        )

    plane = vectors[:, :2]
    projections = od @ plane
    phi = np.arctan2(projections[:, 1], projections[:, 0])
    phi_low, phi_high, arc_deg = _circular_percentiles(phi)
    raw_low = plane @ np.asarray([np.cos(phi_low), np.sin(phi_low)])
    raw_high = plane @ np.asarray([np.cos(phi_high), np.sin(phi_high)])
    raw_low = _orient_ray(raw_low, mean)
    raw_high = _orient_ray(raw_high, mean)
    axis1, axis2, swapped, cost, margin, _, _ = _assign_pair(
        raw_low, raw_high, AXIS1_ANCHOR, AXIS2_ANCHOR
    )
    separation = _acute_angle_deg(axis1, axis2)
    return AxisEstimate(
        axis1,
        axis2,
        (s1, s2, s3),
        s2_s1,
        s3_s2,
        separation,
        cost,
        margin,
        swapped,
        arc_deg,
        "ok",
    )


def _load_rgb(path: Path) -> np.ndarray:
    # One sequential read of the file; PIL then decodes from memory.
    with Image.open(io.BytesIO(path.read_bytes())) as image:
        return np.asarray(image.convert("RGB"))


def _od_from_rgb_pixels(rgb_pixels: np.ndarray) -> np.ndarray:
    values = np.asarray(rgb_pixels, dtype=np.float32) / 255.0
    return -np.log(np.clip(values, 1.0 / 255.0, 1.0)).astype(np.float64)


def _reference_support(rgb: np.ndarray, beta: float = BETA) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(rgb).reshape(-1, 3)
    # max(OD) > beta is exactly equivalent to min(I/255) < exp(-beta).
    threshold = 255.0 * math.exp(-beta)
    indices = np.flatnonzero(flat.min(axis=1) < threshold)
    return indices, _od_from_rgb_pixels(flat[indices])


def _stable_halves(flat_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(flat_indices, dtype=np.uint64)
    hashed = values * np.uint64(11400714819323198485) + np.uint64(CALIBRATION_SEED)
    first = (hashed >> np.uint64(63)).astype(bool)
    if first.all() or (~first).all():
        first = (np.arange(len(values)) % 2).astype(bool)
    return first, ~first


def _reference_stability(
    od_support: np.ndarray,
    flat_indices: np.ndarray,
    full: AxisEstimate,
) -> tuple[float, float]:
    if full.axis1 is None or full.axis2 is None or full.status != "ok":
        return math.inf, math.inf
    half_a, half_b = _stable_halves(flat_indices)
    per_axis: list[tuple[float, float]] = []
    for mask in [half_a, half_b]:
        estimate = estimate_axes(od_support[mask])
        if estimate.axis1 is None or estimate.axis2 is None:
            return math.inf, math.inf
        _, _, _, _, _, angle1, angle2 = _assign_pair(
            estimate.axis1, estimate.axis2, full.axis1, full.axis2
        )
        per_axis.append((angle1, angle2))
    return max(x[0] for x in per_axis), max(x[1] for x in per_axis)


def _reference_qc(
    estimate: AxisEstimate,
    tissue_pixels: int,
    stability1: float,
    stability2: float,
) -> tuple[bool, str]:
    reasons: list[str] = []
    if estimate.status != "ok":
        reasons.append(f"reference_status:{estimate.status}")
    if tissue_pixels < MIN_TISSUE_PIXELS:
        reasons.append("insufficient_reference_support")
    if not np.isfinite(estimate.s2_s1) or estimate.s2_s1 < MIN_REFERENCE_S2_S1:
        reasons.append("low_reference_s2_s1")
    if (
        not np.isfinite(estimate.separation_deg)
        or estimate.separation_deg < MIN_REFERENCE_SEPARATION_DEG
    ):
        reasons.append("collapsed_reference_separation")
    if (
        not np.isfinite(estimate.anchor_margin_deg)
        or estimate.anchor_margin_deg < MIN_REFERENCE_ANCHOR_MARGIN_DEG
    ):
        reasons.append("ambiguous_reference_anchor_order")
    if (
        not np.isfinite(stability1)
        or not np.isfinite(stability2)
        or max(stability1, stability2) > MAX_REFERENCE_STABILITY_DEG
    ):
        reasons.append("unstable_reference_axes")
    return not reasons, ";".join(reasons)


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------


def _vector_columns(prefix: str, vector: Optional[np.ndarray]) -> dict[str, float]:
    values = [math.nan, math.nan, math.nan] if vector is None else list(map(float, vector))
    return {f"{prefix}_r": values[0], f"{prefix}_g": values[1], f"{prefix}_b": values[2]}


def _estimate_columns(prefix: str, estimate: AxisEstimate) -> dict[str, object]:
    return {
        **_vector_columns(f"{prefix}_axis1", estimate.axis1),
        **_vector_columns(f"{prefix}_axis2", estimate.axis2),
        f"{prefix}_sv1": estimate.singular_values[0],
        f"{prefix}_sv2": estimate.singular_values[1],
        f"{prefix}_sv3": estimate.singular_values[2],
        f"{prefix}_s2_s1": estimate.s2_s1,
        f"{prefix}_s3_s2": estimate.s3_s2,
        f"{prefix}_intra_axis_deg": estimate.separation_deg,
        f"{prefix}_anchor_cost_deg": estimate.anchor_cost_deg,
        f"{prefix}_anchor_margin_deg": estimate.anchor_margin_deg,
        f"{prefix}_anchor_assignment_swapped": estimate.anchor_assignment_swapped,
        f"{prefix}_angular_arc_deg": estimate.angular_arc_deg,
        f"{prefix}_status": estimate.status,
    }


def _provenance_columns() -> dict[str, object]:
    return {
        "algorithm": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "axis_identity_rule": AXIS_IDENTITY_RULE,
        "condition_assignment_rule": METHOD_ASSIGNMENT_RULE,
        "mask_rule": MASK_RULE,
        "method_failure_rule": METHOD_FAILURE_RULE,
        "beta": BETA,
        "angular_percentile_low": PERCENTILE_LOW,
        "angular_percentile_high": PERCENTILE_HIGH,
        "calibration_seed": CALIBRATION_SEED,
        "reference_qc_min_tissue_pixels": MIN_TISSUE_PIXELS,
        "reference_qc_min_s2_s1": MIN_REFERENCE_S2_S1,
        "reference_qc_min_separation_deg": MIN_REFERENCE_SEPARATION_DEG,
        "reference_qc_max_stability_deg": MAX_REFERENCE_STABILITY_DEG,
        "reference_qc_min_anchor_margin_deg": MIN_REFERENCE_ANCHOR_MARGIN_DEG,
        "axis1_anchor_r": float(AXIS1_ANCHOR[0]),
        "axis1_anchor_g": float(AXIS1_ANCHOR[1]),
        "axis1_anchor_b": float(AXIS1_ANCHOR[2]),
        "axis2_anchor_r": float(AXIS2_ANCHOR[0]),
        "axis2_anchor_g": float(AXIS2_ANCHOR[1]),
        "axis2_anchor_b": float(AXIS2_ANCHOR[2]),
    }


def _reference_row(task: tuple[dict[str, object], Optional[str]]) -> dict[str, object]:
    """Measure one reference ROI: axes, split-half stability and identifiability QC."""
    metadata, path_value = task
    row: dict[str, object] = {
        **metadata,
        "condition": REFERENCE,
        "reference_path": path_value or "",
        "condition_path": path_value or "",
        "image_pixel_count": math.nan,
        "tissue_pixel_count": 0,
        "tissue_fraction": math.nan,
        "analysis_pixel_count": 0,
        "reference_axis1_stability_deg": math.inf,
        "reference_axis2_stability_deg": math.inf,
        "reference_identifiable": False,
        "reference_qc_reason": "reference_image_missing",
        "theta_axis1_deg": math.nan,
        "theta_axis2_deg": math.nan,
        "intra_axis_condition_deg": math.nan,
        "intra_axis_reference_deg": math.nan,
        "delta_intra_axis_deg": math.nan,
        "assignment_swapped": False,
        "assignment_cost_deg": math.nan,
        "assignment_margin_deg": math.nan,
        "method_failure": False,
        "method_failure_penalized": False,
        "status": "reference_image_missing",
        "error": "",
        **_provenance_columns(),
    }
    missing = AxisEstimate(
        None, None, (math.nan, math.nan, math.nan), math.nan, math.nan,
        math.nan, math.nan, math.nan, False, math.nan, "reference_image_missing",
    )
    row.update(_estimate_columns("reference", missing))
    row.update(_estimate_columns("condition", missing))
    if path_value is None:
        return row
    try:
        rgb = _load_rgb(Path(path_value))
        indices, od_support = _reference_support(rgb)
        estimate = estimate_axes(od_support)
        stability1, stability2 = _reference_stability(od_support, indices, estimate)
        identifiable, reason = _reference_qc(
            estimate, len(indices), stability1, stability2
        )
        image_pixels = int(rgb.shape[0] * rgb.shape[1])
        row.update(
            {
                "image_pixel_count": image_pixels,
                "tissue_pixel_count": int(len(indices)),
                "tissue_fraction": float(len(indices) / image_pixels),
                "analysis_pixel_count": int(len(indices)),
                "reference_axis1_stability_deg": stability1,
                "reference_axis2_stability_deg": stability2,
                "reference_identifiable": identifiable,
                "reference_qc_reason": reason,
                "theta_axis1_deg": 0.0 if estimate.axis1 is not None else math.nan,
                "theta_axis2_deg": 0.0 if estimate.axis2 is not None else math.nan,
                "intra_axis_condition_deg": estimate.separation_deg,
                "intra_axis_reference_deg": estimate.separation_deg,
                "delta_intra_axis_deg": 0.0 if np.isfinite(estimate.separation_deg) else math.nan,
                "assignment_swapped": False,
                "assignment_cost_deg": 0.0 if estimate.axis1 is not None else math.nan,
                "assignment_margin_deg": math.nan,
                "status": "ok" if estimate.status == "ok" else f"reference_{estimate.status}",
            }
        )
        row.update(_estimate_columns("reference", estimate))
        row.update(_estimate_columns("condition", estimate))
    except Exception as exc:  # an explicit row; the run then stops before writing
        row["status"] = "reference_extraction_error"
        row["reference_qc_reason"] = "reference_extraction_error"
        row["error"] = f"{type(exc).__name__}:{exc}"
    return row


def _estimate_from_reference_record(record: Mapping[str, object]) -> AxisEstimate:
    axis1 = np.asarray(
        [record["reference_axis1_r"], record["reference_axis1_g"], record["reference_axis1_b"]],
        dtype=float,
    )
    axis2 = np.asarray(
        [record["reference_axis2_r"], record["reference_axis2_g"], record["reference_axis2_b"]],
        dtype=float,
    )
    if not np.isfinite(axis1).all() or not np.isfinite(axis2).all():
        axis1_value = None
        axis2_value = None
    else:
        axis1_value = _unit(axis1)
        axis2_value = _unit(axis2)
    return AxisEstimate(
        axis1_value,
        axis2_value,
        (
            float(record["reference_sv1"]),
            float(record["reference_sv2"]),
            float(record["reference_sv3"]),
        ),
        float(record["reference_s2_s1"]),
        float(record["reference_s3_s2"]),
        float(record["reference_intra_axis_deg"]),
        float(record["reference_anchor_cost_deg"]),
        float(record["reference_anchor_margin_deg"]),
        bool(record["reference_anchor_assignment_swapped"]),
        float(record["reference_angular_arc_deg"]),
        str(record["reference_status"]),
    )


def _method_failure_metrics(reference: AxisEstimate) -> dict[str, float]:
    separation = 0.0
    return {
        "theta_axis1_deg": METHOD_NO_DIRECTION_ANGLE_DEG,
        "theta_axis2_deg": METHOD_NO_DIRECTION_ANGLE_DEG,
        "intra_axis_condition_deg": separation,
        "intra_axis_reference_deg": reference.separation_deg,
        "delta_intra_axis_deg": separation - reference.separation_deg,
        "assignment_cost_deg": 2.0 * METHOD_NO_DIRECTION_ANGLE_DEG,
        "assignment_margin_deg": 0.0,
    }


def _condition_row(
    metadata: Mapping[str, object],
    condition: str,
    condition_path: Optional[str],
    reference_record: Mapping[str, object],
    reference_rgb: Optional[np.ndarray],
    support_indices: Optional[np.ndarray],
    support_error: str,
) -> dict[str, object]:
    """Measure one condition ROI on the reference support and match its axes."""
    reference = _estimate_from_reference_record(reference_record)
    # Reference columns are copied exactly from the reference table.
    row: dict[str, object] = {
        **dict(reference_record),
        **metadata,
        "condition": condition,
        "condition_path": condition_path or "",
        "assignment_swapped": False,
        "assignment_cost_deg": math.nan,
        "assignment_margin_deg": math.nan,
        "method_failure": False,
        "method_failure_penalized": False,
        "status": "ok",
        "error": "",
    }
    unavailable = AxisEstimate(
        None, None, (math.nan, math.nan, math.nan), math.nan, math.nan,
        math.nan, math.nan, math.nan, False, math.nan, "unavailable",
    )
    row.update(_estimate_columns("condition", unavailable))

    if support_error:
        row.update(_method_failure_metrics(reference))
        row["method_failure"] = True
        row["method_failure_penalized"] = True
        row["status"] = support_error
        row["error"] = support_error
        return row
    if condition_path is None:
        row.update(_method_failure_metrics(reference))
        row["method_failure"] = True
        row["method_failure_penalized"] = True
        row["status"] = "missing_method_image"
        row["error"] = "method_image_absent"
        return row
    try:
        assert reference_rgb is not None and support_indices is not None
        rgb = _load_rgb(Path(condition_path))
        if rgb.shape != reference_rgb.shape:
            row.update(_method_failure_metrics(reference))
            row["method_failure"] = True
            row["method_failure_penalized"] = True
            row["status"] = "shape_mismatch"
            row["error"] = f"shape_mismatch:{reference_rgb.shape}vs{rgb.shape}"
            return row
        od_support = _od_from_rgb_pixels(rgb.reshape(-1, 3)[support_indices])
        estimate = estimate_axes(od_support)
        row.update(_estimate_columns("condition", estimate))
        row["analysis_pixel_count"] = int(len(support_indices))
        if estimate.axis1 is None or estimate.axis2 is None:
            row.update(_method_failure_metrics(reference))
            row["method_failure"] = True
            row["method_failure_penalized"] = True
            row["status"] = "method_no_direction_penalized"
            return row
        if reference.axis1 is None or reference.axis2 is None:
            row["status"] = "reference_basis_undefined"
            row["theta_axis1_deg"] = math.nan
            row["theta_axis2_deg"] = math.nan
            row["intra_axis_condition_deg"] = estimate.separation_deg
            row["intra_axis_reference_deg"] = reference.separation_deg
            row["delta_intra_axis_deg"] = math.nan
            return row
        axis1, axis2, swapped, cost, margin, theta1, theta2 = _assign_pair(
            estimate.axis1, estimate.axis2, reference.axis1, reference.axis2
        )
        # Orient saved vectors to the matched reference rays for an exact sign audit.
        if float(np.dot(axis1, reference.axis1)) < 0:
            axis1 = -axis1
        if float(np.dot(axis2, reference.axis2)) < 0:
            axis2 = -axis2
        row.update(_vector_columns("condition_axis1", axis1))
        row.update(_vector_columns("condition_axis2", axis2))
        row.update(
            {
                "theta_axis1_deg": theta1,
                "theta_axis2_deg": theta2,
                "intra_axis_condition_deg": _acute_angle_deg(axis1, axis2),
                "intra_axis_reference_deg": reference.separation_deg,
                "delta_intra_axis_deg": _acute_angle_deg(axis1, axis2) - reference.separation_deg,
                "assignment_swapped": swapped,
                "assignment_cost_deg": cost,
                "assignment_margin_deg": margin,
                "method_failure": estimate.status != "ok",
                "status": "ok" if estimate.status == "ok" else f"method_{estimate.status}",
            }
        )
    except Exception as exc:
        row.update(_method_failure_metrics(reference))
        row["method_failure"] = True
        row["method_failure_penalized"] = True
        row["status"] = "method_extraction_error"
        row["error"] = f"{type(exc).__name__}:{exc}"
    return row


def _full_roi_task(task: tuple) -> dict[str, dict[str, object]]:
    """Measure every condition of one ROI on the reference support."""
    metadata, reference_path, condition_paths, reference_record, conditions = task
    reference_rgb: Optional[np.ndarray] = None
    support_indices: Optional[np.ndarray] = None
    support_error = ""
    if reference_path is None:
        support_error = "reference_image_missing"
    else:
        try:
            reference_rgb = _load_rgb(Path(reference_path))
            support_indices, _ = _reference_support(reference_rgb)
            expected_count = int(float(reference_record["tissue_pixel_count"]))
            if len(support_indices) != expected_count:
                support_error = (
                    f"reference_support_count_mismatch:{len(support_indices)}vs{expected_count}"
                )
        except Exception as exc:
            support_error = f"reference_support_error:{type(exc).__name__}:{exc}"
    return {
        condition: _condition_row(
            metadata,
            condition,
            condition_paths.get(condition),
            reference_record,
            reference_rgb,
            support_indices,
            support_error,
        )
        for condition in conditions
    }


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def stain_table_path(out_dir: PathLike, condition: str) -> Path:
    """``<out>/stain/stain_vectors_<condition>.csv``."""
    return Path(out_dir) / STEP_DIR / f"stain_vectors_{condition}.csv"


def read_core_list(path: PathLike) -> pd.DataFrame:
    """Read the eligibility core list: the ROIs to measure, sorted by ROI key.

    Required columns: case_id, x_coord, y_coord, group, severity_quartile. If an
    ``eligible_core`` column is present, only its true rows are kept (so the
    full eligibility manifest can be given as well).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Eligibility core list not found: {path}")
    frame = pd.read_csv(path, dtype={"case_id": str, GROUP: str, "severity_quartile": str})
    required = [*ROI_KEY, GROUP, "severity_quartile"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if "eligible_core" in frame.columns:
        frame = frame.loc[_as_bool(frame["eligible_core"])]
    frame = frame[required].copy()
    frame["case_id"] = frame["case_id"].astype(str)
    for column in ["x_coord", "y_coord"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    if frame.duplicated(ROI_KEY).any():
        raise ValueError(f"{path}: duplicate core ROI keys")
    if frame.empty:
        raise ValueError(f"{path}: no core ROI to measure")
    return frame.sort_values(ROI_KEY).reset_index(drop=True)


def _row_metadata(row: Mapping[str, object]) -> dict[str, object]:
    return {
        "case_id": str(row["case_id"]),
        "x_coord": int(row["x_coord"]),
        "y_coord": int(row["y_coord"]),
        GROUP: str(row[GROUP]),
        "severity_quartile": str(row["severity_quartile"]),
    }


def _key(row: Mapping[str, object]) -> tuple[str, int, int]:
    return str(row["case_id"]), int(row["x_coord"]), int(row["y_coord"])


def _require_images(
    core: pd.DataFrame,
    indexes: Mapping[str, Mapping[tuple[str, int, int], Path]],
    roi_root: Path,
) -> None:
    """Stop before any work if a core ROI lacks an image in any condition."""
    keys = [_key(row) for row in core.to_dict(orient="records")]
    problems = []
    for condition, index in indexes.items():
        absent = [key for key in keys if key not in index]
        if absent:
            shown = ", ".join(f"{c}_{x}_{y}" for c, x, y in absent[:5])
            problems.append(
                f"{roi_root / condition}: {len(absent)} of {len(keys)} core ROIs missing "
                f"(e.g. {shown})"
            )
    if problems:
        raise FileNotFoundError("Missing ROI images; nothing written.\n" + "\n".join(problems))


def _map_tasks(function, tasks: Sequence, workers: int) -> list:
    if workers <= 1 or len(tasks) <= 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, tasks, chunksize=1))


def _validate_raw_table(
    frame: pd.DataFrame,
    expected: pd.DataFrame,
    condition: str,
    source: str,
) -> pd.DataFrame:
    """Check one stain table (as read back from CSV) against the core keys."""
    required = [
        *ROI_KEY,
        "condition",
        "tissue_pixel_count",
        "analysis_pixel_count",
        "reference_axis1_r",
        "reference_axis1_g",
        "reference_axis1_b",
        "reference_axis2_r",
        "reference_axis2_g",
        "reference_axis2_b",
        "theta_axis1_deg",
        "theta_axis2_deg",
        "delta_intra_axis_deg",
        "reference_identifiable",
        "status",
        "error",
        "algorithm",
        "algorithm_version",
    ]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{source}: missing required columns {missing}")
    if len(frame) != len(expected):
        raise ValueError(f"{source}: expected {len(expected)} rows, got {len(frame)}")
    frame = frame.copy()
    frame["case_id"] = frame["case_id"].astype(str)
    for column in ["x_coord", "y_coord"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    if frame.duplicated(ROI_KEY).any():
        raise ValueError(f"{source}: duplicate ROI keys")
    expected_index = pd.MultiIndex.from_frame(expected[ROI_KEY])
    actual_index = pd.MultiIndex.from_frame(frame[ROI_KEY])
    if len(expected_index.difference(actual_index)) or len(actual_index.difference(expected_index)):
        raise ValueError(f"{source}: expected-key mismatch")
    if set(frame["condition"].astype(str)) != {condition}:
        raise ValueError(f"{source}: wrong condition values")
    if set(frame["algorithm"].astype(str)) != {ALGORITHM}:
        raise ValueError(f"{source}: algorithm mismatch")
    if set(frame["algorithm_version"].astype(str)) != {ALGORITHM_VERSION}:
        raise ValueError(f"{source}: algorithm-version mismatch")
    if not np.array_equal(
        pd.to_numeric(frame["tissue_pixel_count"], errors="raise").to_numpy(),
        pd.to_numeric(frame["analysis_pixel_count"], errors="raise").to_numpy(),
    ):
        raise ValueError(f"{source}: fixed-support pixel counts differ")
    for prefix in ["reference_axis1", "reference_axis2"]:
        values = frame[[f"{prefix}_r", f"{prefix}_g", f"{prefix}_b"]].apply(
            pd.to_numeric, errors="coerce"
        )
        finite = np.isfinite(values).all(axis=1)
        norms = np.linalg.norm(values.loc[finite].to_numpy(dtype=float), axis=1)
        if len(norms) and not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError(f"{source}: non-unit {prefix}")
    for column in ["theta_axis1_deg", "theta_axis2_deg"]:
        values = pd.to_numeric(frame[column], errors="coerce")
        finite = values[np.isfinite(values)]
        if ((finite < -1e-8) | (finite > 90.0 + 1e-8)).any():
            raise ValueError(f"{source}: {column} outside [0, 90]")
    return frame.sort_values(ROI_KEY).reset_index(drop=True)


def _read_raw_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"case_id": str})


def _write_validated(
    frames: Mapping[str, pd.DataFrame],
    out_dir: Path,
    expected: pd.DataFrame,
    check: Optional[Callable[[Mapping[str, pd.DataFrame]], None]] = None,
) -> dict[str, pd.DataFrame]:
    """Write each table to a temporary file, validate the file, then put all in place.

    ``check`` runs on the validated tables before anything replaces the
    final files; an exception there leaves the output folder unchanged.
    """
    target_dir = Path(out_dir) / STEP_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    temporary: dict[str, Path] = {}
    validated: dict[str, pd.DataFrame] = {}
    try:
        for condition, frame in frames.items():
            final = stain_table_path(out_dir, condition)
            tmp = final.with_name(final.name + ".tmp")
            frame.to_csv(tmp, index=False, float_format=RAW_FLOAT_FORMAT)
            temporary[condition] = tmp
            validated[condition] = _validate_raw_table(
                _read_raw_csv(tmp), expected, condition, str(final)
            )
        if check is not None:
            check(validated)
        for condition, tmp in temporary.items():
            tmp.replace(stain_table_path(out_dir, condition))
    finally:
        for tmp in temporary.values():
            if tmp.exists():
                tmp.unlink()
    return validated


def _status_problems(frame: pd.DataFrame, statuses: Iterable[str], prefix: str = "") -> pd.DataFrame:
    status = frame["status"].fillna("").astype(str)
    mask = status.isin(set(statuses))
    if prefix:
        mask |= status.str.startswith(prefix)
    return frame.loc[mask, [*ROI_KEY, "status", "error"]]


def measure_reference(
    roi_root: PathLike,
    out_dir: PathLike,
    core_list: Optional[PathLike] = None,
    workers: int = 1,
) -> pd.DataFrame:
    """Reference stage: write ``<out>/stain/stain_vectors_reference.csv``.

    The ROIs are those of the eligibility core list (default
    ``<out>/eligibility/common_eligible_rois.csv``). Returns the table as
    validated after writing.
    """
    roi_root = Path(roi_root)
    out_dir = Path(out_dir)
    core = read_core_list(
        core_list or out_dir / ELIGIBILITY_DIR / CORE_LIST_NAME
    )
    index = index_roi_dir(roi_root / REFERENCE)
    _require_images(core, {REFERENCE: index}, roi_root)
    tasks = []
    for row in core.to_dict(orient="records"):
        key = _key(row)
        tasks.append((_row_metadata(row), str(index[key]) if key in index else None))
    rows = _map_tasks(_reference_row, tasks, workers)
    frame = pd.DataFrame(rows).sort_values(ROI_KEY).reset_index(drop=True)
    problems = _status_problems(frame, FATAL_REFERENCE_STATUSES)
    if len(problems):
        raise RuntimeError(
            f"{len(problems)} reference ROIs could not be measured; nothing written.\n"
            + problems.head(10).to_string(index=False)
        )
    return _write_validated({REFERENCE: frame}, out_dir, core)[REFERENCE]


def _load_reference_records(
    out_dir: Path,
    core: pd.DataFrame,
) -> dict[tuple[str, int, int], dict]:
    path = stain_table_path(out_dir, REFERENCE)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run the reference stage first")
    frame = _validate_raw_table(_read_raw_csv(path), core, REFERENCE, str(path))
    return {_key(row): row for row in frame.to_dict(orient="records")}


def _check_reference_vectors(tables: Mapping[str, pd.DataFrame]) -> None:
    """The reference columns must be identical in every condition table."""
    reference_vectors = [
        f"reference_axis{axis}_{channel}" for axis in [1, 2] for channel in ["r", "g", "b"]
    ]
    names = list(tables)
    first = tables[names[0]]
    for condition in names[1:]:
        if not np.array_equal(
            first[reference_vectors].to_numpy(dtype=float),
            tables[condition][reference_vectors].to_numpy(dtype=float),
            equal_nan=True,
        ):
            raise RuntimeError(f"Reference vectors differ between {names[0]} and {condition}")


def measure_conditions(
    roi_root: PathLike,
    out_dir: PathLike,
    methods: Optional[Sequence[str]] = None,
    core_list: Optional[PathLike] = None,
    workers: int = 1,
) -> dict[str, pd.DataFrame]:
    """Condition stage: write ``stain_vectors_<condition>.csv`` for the baseline and each method.

    Reads the reference table written by :func:`measure_reference`; every
    condition is measured on the reference support. ``methods`` are taken in
    the order given (or discovered under ``roi_root``). Returns the tables as
    validated after writing, keyed by condition.
    """
    roi_root = Path(roi_root)
    out_dir = Path(out_dir)
    methods = resolve_methods(roi_root, methods)
    conditions = [BASELINE, *methods]
    core = read_core_list(
        core_list or out_dir / ELIGIBILITY_DIR / CORE_LIST_NAME
    )
    reference_records = _load_reference_records(out_dir, core)
    indexes = {
        condition: index_roi_dir(roi_root / condition)
        for condition in [REFERENCE, *conditions]
    }
    _require_images(core, indexes, roi_root)
    tasks = []
    for row in core.to_dict(orient="records"):
        key = _key(row)
        reference_path = str(indexes[REFERENCE][key]) if key in indexes[REFERENCE] else None
        condition_paths = {
            condition: str(indexes[condition][key]) if key in indexes[condition] else None
            for condition in conditions
        }
        tasks.append(
            (_row_metadata(row), reference_path, condition_paths, reference_records[key],
             conditions)
        )
    results = _map_tasks(_full_roi_task, tasks, workers)
    frames = {
        condition: pd.DataFrame([result[condition] for result in results])
        .sort_values(ROI_KEY)
        .reset_index(drop=True)
        for condition in conditions
    }
    problems = []
    for condition, frame in frames.items():
        bad = _status_problems(frame, FATAL_CONDITION_STATUSES, prefix="reference_support_")
        if len(bad):
            problems.append(f"{condition}: {len(bad)} ROIs\n{bad.head(5).to_string(index=False)}")
    if problems:
        raise RuntimeError(
            "Unexpected condition statuses; nothing written.\n" + "\n".join(problems)
        )
    return _write_validated(frames, out_dir, core, check=_check_reference_vectors)


def run_stain(
    roi_root: PathLike,
    out_dir: PathLike,
    methods: Optional[Sequence[str]] = None,
    core_list: Optional[PathLike] = None,
    workers: int = 1,
    stage: str = "all",
) -> dict[str, pd.DataFrame]:
    """Run the reference stage, the condition stage, or both (``stage``)."""
    if stage not in {"all", "reference", "conditions"}:
        raise ValueError(f"Unknown stage {stage!r}")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    out: dict[str, pd.DataFrame] = {}
    if stage in {"all", "reference"}:
        if stage == "all":
            # Fail before the reference table is written if any condition lacks a core image.
            names = resolve_methods(roi_root, methods)
            core = read_core_list(core_list or Path(out_dir) / ELIGIBILITY_DIR / CORE_LIST_NAME)
            for condition in (REFERENCE, BASELINE, *names):
                if not (Path(roi_root) / condition).is_dir():
                    raise FileNotFoundError(f"No ROI folder {Path(roi_root) / condition}; nothing written.")
            _require_images(core, {c: index_roi_dir(Path(roi_root) / c)
                                   for c in (REFERENCE, BASELINE, *names)}, Path(roi_root))
        out[REFERENCE] = measure_reference(roi_root, out_dir, core_list, workers)
    if stage in {"all", "conditions"}:
        out.update(measure_conditions(roi_root, out_dir, methods, core_list, workers))
    return out


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------


def _normalise_keys(frame: pd.DataFrame, source: object) -> pd.DataFrame:
    missing = [column for column in ROI_KEY if column not in frame.columns]
    if missing:
        raise ValueError(f"{source}: missing ROI key columns {missing}")
    out = frame.copy()
    out["case_id"] = out["case_id"].astype(str)
    out["x_coord"] = pd.to_numeric(out["x_coord"], errors="raise").astype(int)
    out["y_coord"] = pd.to_numeric(out["y_coord"], errors="raise").astype(int)
    if out.duplicated(ROI_KEY).any():
        raise ValueError(f"{source}: duplicate ROI keys")
    return out.sort_values(ROI_KEY).reset_index(drop=True)


def _read_raw_tables(
    stain_dir: Path,
    manifest: pd.DataFrame,
    methods: Sequence[str],
    manifest_source: object,
) -> dict[str, pd.DataFrame]:
    """Read the reference, baseline and method tables, aligned to the core ROIs."""
    core = _normalise_keys(
        manifest.loc[_as_bool(manifest["eligible_core"])].copy(), manifest_source
    )
    expected_keys = core[ROI_KEY]
    conditions = [BASELINE, *methods]
    required = {
        *ROI_KEY,
        "condition",
        "theta_axis1_deg",
        "theta_axis2_deg",
        "intra_axis_condition_deg",
        "intra_axis_reference_deg",
        "delta_intra_axis_deg",
        "reference_identifiable",
        "reference_qc_reason",
        "tissue_pixel_count",
        "analysis_pixel_count",
        "assignment_swapped",
        "method_failure",
        "method_failure_penalized",
        "status",
        "error",
        "algorithm",
        "algorithm_version",
    }
    reference_vectors = [
        f"reference_axis{axis}_{channel}"
        for axis in [1, 2]
        for channel in ["r", "g", "b"]
    ]
    condition_vectors = [
        f"condition_axis{axis}_{channel}"
        for axis in [1, 2]
        for channel in ["r", "g", "b"]
    ]
    required.update(reference_vectors)
    required.update(condition_vectors)

    tables: dict[str, pd.DataFrame] = {}
    for condition in [REFERENCE, *conditions]:
        path = stain_dir / f"stain_vectors_{condition}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = _normalise_keys(_read_raw_csv(path), path)
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        # A stain table may cover a superset of the core ROIs. Require every
        # core ROI to be present, then restrict and order the table to the
        # core ROIs so all condition tables stay row-aligned.
        frame_index = pd.MultiIndex.from_frame(frame[ROI_KEY])
        expected_index = pd.MultiIndex.from_frame(expected_keys)
        missing_keys = expected_index.difference(frame_index)
        if len(missing_keys):
            raise ValueError(
                f"{path}: {len(missing_keys)} eligible_core ROI keys are missing from the table"
            )
        frame = frame.set_index(ROI_KEY).loc[expected_index].reset_index()
        if set(frame["condition"].astype(str)) != {condition}:
            raise ValueError(f"{path}: condition column mismatch")
        if frame["error"].fillna("").astype(str).str.strip().ne("").any():
            raise ValueError(f"{path}: unexpected non-empty extraction error")
        if len(set(frame["algorithm"].astype(str))) != 1:
            raise ValueError(f"{path}: mixed algorithms")
        if len(set(frame["algorithm_version"].astype(str))) != 1:
            raise ValueError(f"{path}: mixed algorithm versions")
        tables[condition] = frame

    base = tables[REFERENCE]
    for condition in conditions:
        frame = tables[condition]
        if not np.array_equal(
            base[reference_vectors].to_numpy(float),
            frame[reference_vectors].to_numpy(float),
            equal_nan=True,
        ):
            raise ValueError(f"{condition}: reference vectors differ from the reference table")
        if not np.array_equal(
            base["tissue_pixel_count"].to_numpy(),
            frame["analysis_pixel_count"].to_numpy(),
        ):
            raise ValueError(f"{condition}: fixed reference support count mismatch")
        for axis in [1, 2]:
            vectors = frame[
                [f"condition_axis{axis}_{channel}" for channel in ["r", "g", "b"]]
            ].to_numpy(float)
            finite = np.isfinite(vectors).all(axis=1)
            norms = np.linalg.norm(vectors[finite], axis=1)
            if len(norms) and not np.allclose(norms, 1.0, atol=1e-9, rtol=0.0):
                raise ValueError(f"{condition}: non-unit condition axis {axis}")
        bounded = frame[
            [
                "theta_axis1_deg",
                "theta_axis2_deg",
                "intra_axis_condition_deg",
                "intra_axis_reference_deg",
            ]
        ]
        if not ((bounded >= 0.0) & (bounded <= 90.0)).all().all():
            raise ValueError(f"{condition}: angle outside [0, 90]")
        if not frame["delta_intra_axis_deg"].between(-90.0, 90.0).all():
            raise ValueError(f"{condition}: separation deviation outside [-90, 90]")
    return tables


def _metadata_frame(manifest: pd.DataFrame, source: object) -> pd.DataFrame:
    required = [
        *ROI_KEY,
        GROUP,
        "baseline_delta_e_mean",
        "severity_quartile",
        "global_upper_20pct",
        "global_upper_10pct",
        "eligible_core",
        "eligible_stain_geometry_primary",
        "eligible_stain_geometry_all_finite",
    ]
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(
            f"{source} lacks the stain-geometry flags (run the full eligibility step "
            f"after the stain step). Missing: {missing}"
        )
    frame = manifest.loc[_as_bool(manifest["eligible_core"]), required].copy()
    for column in [
        "global_upper_20pct",
        "global_upper_10pct",
        "eligible_stain_geometry_primary",
        "eligible_stain_geometry_all_finite",
    ]:
        frame[column] = _as_bool(frame[column])
    return _normalise_keys(frame, source)


def _build_roi_recovery(
    tables: Mapping[str, pd.DataFrame],
    metadata: pd.DataFrame,
    methods: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per core ROI x method recovery, and per core ROI x condition signed deviation."""
    original = tables[BASELINE]
    rows: list[pd.DataFrame] = []
    for method in methods:
        frame = metadata.copy()
        condition = tables[method]
        frame["method"] = method
        frame["reference_identifiable"] = _as_bool(
            condition["reference_identifiable"]
        ).to_numpy()
        frame["reference_qc_reason"] = condition["reference_qc_reason"].fillna("").to_numpy()
        frame["original_theta_axis1_deg"] = original["theta_axis1_deg"].to_numpy(float)
        frame["original_theta_axis2_deg"] = original["theta_axis2_deg"].to_numpy(float)
        frame["method_theta_axis1_deg"] = condition["theta_axis1_deg"].to_numpy(float)
        frame["method_theta_axis2_deg"] = condition["theta_axis2_deg"].to_numpy(float)
        frame["original_delta_separation_deg"] = original[
            "delta_intra_axis_deg"
        ].to_numpy(float)
        frame["method_delta_separation_deg"] = condition[
            "delta_intra_axis_deg"
        ].to_numpy(float)
        frame["recovery_H_deg"] = (
            frame["original_theta_axis1_deg"] - frame["method_theta_axis1_deg"]
        )
        frame["recovery_E_deg"] = (
            frame["original_theta_axis2_deg"] - frame["method_theta_axis2_deg"]
        )
        frame["recovery_separation_magnitude_deg"] = (
            frame["original_delta_separation_deg"].abs()
            - frame["method_delta_separation_deg"].abs()
        )
        frame["assignment_swapped"] = _as_bool(condition["assignment_swapped"]).to_numpy()
        frame["method_failure"] = _as_bool(condition["method_failure"]).to_numpy()
        frame["method_failure_penalized"] = _as_bool(
            condition["method_failure_penalized"]
        ).to_numpy()
        frame["status"] = condition["status"].astype(str).to_numpy()
        rows.append(frame)
    recovery = pd.concat(rows, ignore_index=True)

    signed_rows: list[pd.DataFrame] = []
    for condition_name in [BASELINE, *methods]:
        frame = metadata.copy()
        condition = tables[condition_name]
        frame["condition"] = condition_name
        frame["delta_separation_deg"] = condition["delta_intra_axis_deg"].to_numpy(float)
        signed_rows.append(frame)
    signed = pd.concat(signed_rows, ignore_index=True)
    return recovery, signed


def _stable_seed(parts: Sequence[object]) -> int:
    token = "|".join(map(str, [BOOTSTRAP_SEED, *parts])).encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def _slide_recovery(
    recovery: pd.DataFrame,
    population_column: str,
    population_label: str,
    extra_groups: Sequence[str] = (),
) -> pd.DataFrame:
    """Per-slide median of each recovery endpoint within one population."""
    subset = recovery.loc[_as_bool(recovery[population_column])].copy()
    long = subset.melt(
        id_vars=["method", "case_id", GROUP, *extra_groups],
        value_vars=list(ENDPOINT_COLUMNS.values()),
        var_name="endpoint_column",
        value_name="roi_recovery_deg",
    )
    reverse = {value: key for key, value in ENDPOINT_COLUMNS.items()}
    long["endpoint"] = long["endpoint_column"].map(reverse)
    grouped = ["method", "case_id", GROUP, "endpoint", *extra_groups]
    out = (
        long.groupby(grouped, observed=True, dropna=False)["roi_recovery_deg"]
        .agg(wsi_median_deg="median", n_roi="size")
        .reset_index()
    )
    out.insert(0, "population", population_label)
    return out


def _slide_signed(
    signed: pd.DataFrame,
    population_column: str,
    population_label: str,
) -> pd.DataFrame:
    """Per-slide median of the signed separation deviation within one population."""
    subset = signed.loc[_as_bool(signed[population_column])].copy()
    out = (
        subset.groupby(["condition", "case_id", GROUP], observed=True)[
            "delta_separation_deg"
        ]
        .agg(wsi_median_deg="median", n_roi="size")
        .reset_index()
    )
    out.insert(0, "population", population_label)
    return out


def _bootstrap_summary(
    slide: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Median of slide medians with a percentile slide-cluster bootstrap interval."""
    rows = []
    for keys, frame in slide.groupby(list(group_columns), observed=True, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        values = pd.to_numeric(frame["wsi_median_deg"], errors="coerce").to_numpy(float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        rng = np.random.default_rng(_stable_seed(keys))
        samples = rng.choice(values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True)
        bootstrap = np.median(samples, axis=1)
        row = dict(zip(group_columns, keys))
        row.update(
            {
                "estimate": float(np.median(values)),
                "ci_low": float(np.quantile(bootstrap, 0.025)),
                "ci_high": float(np.quantile(bootstrap, 0.975)),
                "n_roi": int(frame["n_roi"].sum()),
                "n_wsi": int(frame["case_id"].nunique()),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _write_summary_tables(tables: Mapping[str, pd.DataFrame], target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in tables.items():
        path = target_dir / filename
        temporary = path.with_name(path.name + ".tmp")
        frame.to_csv(temporary, index=False, float_format=SUMMARY_FLOAT_FORMAT)
        check = pd.read_csv(temporary)
        if len(check) != len(frame) or list(check.columns) != list(frame.columns):
            temporary.unlink()
            raise ValueError(f"{path}: written table failed validation")
        temporary.replace(path)


def read_manifest(path: PathLike) -> pd.DataFrame:
    """Read the eligibility manifest (one row per ROI, flags per endpoint)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Eligibility manifest not found: {path}")
    manifest = pd.read_csv(path, dtype={"case_id": str, GROUP: str})
    missing = sorted({*ROI_KEY, "eligible_core"} - set(manifest.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if manifest.duplicated(ROI_KEY).any():
        raise ValueError(f"{path}: duplicate ROI keys")
    return manifest


def summarise_stain(
    out_dir: PathLike,
    methods: Sequence[str],
    slides: Optional[Union[pd.DataFrame, PathLike]] = None,
) -> dict[str, pd.DataFrame]:
    """Write the stain-geometry recovery summaries under ``<out>/stain/``.

    Reads ``<out>/stain/stain_vectors_{reference,original,<method>}.csv`` and
    ``<out>/eligibility/roi_eligibility_manifest.csv``. ``methods`` are taken in
    the order given. With a slides table (DataFrame from
    :func:`fadebench.layout.read_slides` or a CSV path), each core ROI's group
    is taken from it (every core slide must be listed) and the per-group
    summary is written as well; without one, the manifest's ``group`` column
    is used (``all`` if it has none). Returns the written tables by file name.
    """
    out_dir = Path(out_dir)
    stain_dir = out_dir / STEP_DIR
    methods = resolve_methods(None, methods)
    if slides is not None and not isinstance(slides, pd.DataFrame):
        slides = read_slides(Path(slides))
    manifest_path = out_dir / ELIGIBILITY_DIR / MANIFEST_NAME
    manifest = read_manifest(manifest_path).copy()
    core_mask = _as_bool(manifest["eligible_core"])
    if not core_mask.any():
        raise ValueError(f"{manifest_path}: no eligible_core ROI")
    if slides is not None:
        groups = pd.Series("", index=manifest.index, dtype=object)
        groups.loc[core_mask] = assign_groups(manifest.loc[core_mask, "case_id"].astype(str), slides)
        manifest[GROUP] = groups
    elif GROUP not in manifest.columns:
        manifest[GROUP] = "all"

    tables = _read_raw_tables(stain_dir, manifest, methods, manifest_path)
    metadata = _metadata_frame(manifest, manifest_path)
    for column, _ in POPULATIONS:
        if not metadata[column].any():
            raise ValueError(f"{manifest_path}: the population {column} is empty")
    unknown = sorted(set(metadata["severity_quartile"].astype(str)) - set(SEVERITY_QUARTILES))
    if unknown:
        raise ValueError(f"{manifest_path}: unexpected severity_quartile values {unknown}")
    recovery, signed = _build_roi_recovery(tables, metadata, methods)

    slide = pd.concat(
        [_slide_recovery(recovery, column, label) for column, label in POPULATIONS],
        ignore_index=True,
    )
    overall_summary = _bootstrap_summary(slide, ["population", "method", "endpoint"])
    primary_column, primary_label = POPULATIONS[0]
    slide_primary = slide.loc[slide["population"].eq(primary_label)].copy()

    quartile_slide = _slide_recovery(
        recovery,
        primary_column,
        primary_label,
        extra_groups=["severity_quartile"],
    )
    quartile_slide["severity_quartile"] = pd.Categorical(
        quartile_slide["severity_quartile"], categories=SEVERITY_QUARTILES, ordered=True
    )
    quartile_summary = _bootstrap_summary(
        quartile_slide,
        ["population", "severity_quartile", "method", "endpoint"],
    )

    signed_slide = pd.concat(
        [_slide_signed(signed, column, label) for column, label in POPULATIONS],
        ignore_index=True,
    )
    signed_summary = _bootstrap_summary(signed_slide, ["population", "condition"])

    out_tables = {
        "stain_geometry_recovery_roi.csv": recovery,
        "stain_geometry_recovery_by_slide.csv": slide,
        "stain_geometry_recovery_overall_summary.csv": overall_summary,
        "stain_geometry_recovery_by_slide_and_quartile.csv": quartile_slide,
        "stain_geometry_recovery_quartile_summary.csv": quartile_summary,
        "stain_separation_signed_by_slide.csv": signed_slide,
        "stain_separation_signed_overall_summary.csv": signed_summary,
    }
    if slides is not None:
        out_tables["stain_geometry_recovery_group_summary.csv"] = _bootstrap_summary(
            slide_primary, [GROUP, "method", "endpoint"]
        )
    _write_summary_tables(out_tables, stain_dir)
    return out_tables


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _cli(args: argparse.Namespace) -> None:
    run_stain(
        args.rois,
        args.out,
        methods=args.methods,
        core_list=args.core_list,
        workers=args.workers,
        stage=args.stage,
    )


def register(subparsers) -> None:
    """Add the ``stain`` subcommand to an argparse subparsers object."""
    parser = subparsers.add_parser(
        "stain",
        help="matched OD stain axes per ROI (reference, baseline and methods)",
        description=(
            "Measure matched OD stain axes for every ROI of the eligibility core list: "
            "the reference stage writes <out>/stain/stain_vectors_reference.csv, the "
            "conditions stage writes stain_vectors_<condition>.csv for the baseline and "
            "each method, measured on the reference tissue support."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--rois", type=Path, required=True,
                        help="ROI root with reference/, original/ and one folder per method")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="method folders in order (default: every other folder under --rois)")
    parser.add_argument("--core-list", type=Path, default=None,
                        help="ROIs to measure (default <out>/eligibility/common_eligible_rois.csv)")
    parser.add_argument("--stage", choices=["all", "reference", "conditions"], default="all")
    parser.add_argument("--workers", type=int, default=2, help="worker processes")
    parser.set_defaults(func=_cli)
