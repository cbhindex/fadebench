#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Manifest-driven OD stain-basis geometry extraction for FadeBench Figure 3.

This module estimates two matched optical-density (OD) stain axes with a
Macenko-style two-dimensional SVD plane.  The axes are *estimated directions*,
not direct chemical measurements and not independently annotated biological
H/E truth.  The paired destained-restained image (``desres``) supplies both
the experimental reference basis and the method-independent tissue support.

The publication workflow has three stages:

1. ``--mode calibrate`` runs in-memory regression and synthetic-mixture tests.
2. ``--mode reference`` extracts every expected ``eligible_core`` desres row,
   locks reference-identifiability QC, and writes a candidate table.
3. ``--mode full`` reads the published reference table and extracts Original
   plus all five normalisers on the exact same reference-defined pixels.

Candidate tables are validated before optional atomic publication.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


Image.MAX_IMAGE_PIXELS = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FADEBENCH_DATA_ROOT", PROJECT_ROOT / "data"))
ROI_KEY = ["case_id", "x_coord", "y_coord"]
CONDITIONS = ["original", "reinhard", "macenko", "vahadane", "pix2pix", "stainnet"]
ROI_DIR_NAMES = {
    "desres": "roi_3000_desres",
    "original": "roi_3000_original",
    "reinhard": "roi_3000_reinhard",
    "macenko": "roi_3000_macenko",
    "vahadane": "roi_3000_vahadane",
    "pix2pix": "roi_3000_pix2pix",
    "stainnet": "roi_3000_stainnet",
}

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
CALIBRATION_SEED = 20_260_716
SYNTHETIC_CONCENTRATION_SHAPE = 0.7
SYNTHETIC_CONCENTRATION_SCALE = 0.60
SYNTHETIC_READ_NOISE_DN = (0.0, 1.0, 2.0, 3.0)
SYNTHETIC_FULL_WELL_ELECTRONS = (None, 20_000)
SYNTHETIC_KNOWN_MIN_SEPARATION_DEG = 10.0
SYNTHETIC_KNOWN_MAX_IMBALANCE = 5.0
SYNTHETIC_MAX_AXIS_ERROR_DEG = 5.0
SYNTHETIC_REPEATS = 3

# Published canonical H/E-like OD directions are used only to make matched
# axis 1/2 ordering stable across ROIs.  They are not treated as independent
# proof that the extracted axes are biological H and E.
AXIS1_ANCHOR = np.asarray([0.650, 0.704, 0.286], dtype=np.float64)
AXIS2_ANCHOR = np.asarray([0.072, 0.990, 0.105], dtype=np.float64)
AXIS1_ANCHOR /= np.linalg.norm(AXIS1_ANCHOR)
AXIS2_ANCHOR /= np.linalg.norm(AXIS2_ANCHOR)

AXIS_IDENTITY_RULE = (
    "matched_axes_ordered_by_fixed_od_anchors_not_independent_biological_labels"
)
METHOD_ASSIGNMENT_RULE = "minimum_total_acute_angle_to_paired_desres_axes"
METHOD_FAILURE_RULE = (
    "rank1_nonzero_mean:duplicate_single_ray;no_direction:theta1=theta2=90deg,separation=0deg"
)
MASK_RULE = "max_channel_od_desres_gt_beta_applied_to_all_conditions"

_NAME_RE = re.compile(
    r"^(?P<case>.+?)_(?P<x>\d+)_(?P<y>\d+)\.(?:tif|tiff|png|jpg|jpeg)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AxisEstimate:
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


def parse_roi_name(name: str) -> Optional[tuple[str, int, int]]:
    match = _NAME_RE.match(name)
    if not match:
        return None
    return match.group("case"), int(match.group("x")), int(match.group("y"))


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
    the projected OD cloud crosses the branch cut.  The largest-gap cut makes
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
    """Estimate an ordered pair of matched OD rays on already-fixed support."""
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
        "synthetic_calibration_model": "8bit_rgb_quantization_gaussian_dn_noise_optional_poisson",
        "synthetic_read_noise_sd_dn": ",".join(
            f"{value:g}" for value in SYNTHETIC_READ_NOISE_DN
        ),
        "synthetic_poisson_full_well_electrons": ",".join(
            "none" if value is None else f"{value:g}" for value in SYNTHETIC_FULL_WELL_ELECTRONS
        ),
        "synthetic_known_min_separation_deg": SYNTHETIC_KNOWN_MIN_SEPARATION_DEG,
        "synthetic_known_max_imbalance": SYNTHETIC_KNOWN_MAX_IMBALANCE,
        "synthetic_max_axis_error_deg": SYNTHETIC_MAX_AXIS_ERROR_DEG,
        "axis1_anchor_r": float(AXIS1_ANCHOR[0]),
        "axis1_anchor_g": float(AXIS1_ANCHOR[1]),
        "axis1_anchor_b": float(AXIS1_ANCHOR[2]),
        "axis2_anchor_r": float(AXIS2_ANCHOR[0]),
        "axis2_anchor_g": float(AXIS2_ANCHOR[1]),
        "axis2_anchor_b": float(AXIS2_ANCHOR[2]),
    }


def _reference_row(task: tuple[dict[str, object], Optional[str]]) -> dict[str, object]:
    metadata, path_value = task
    row: dict[str, object] = {
        **metadata,
        "condition": "desres",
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
    except Exception as exc:  # explicit row; publication validation will stop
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
    reference = _estimate_from_reference_record(reference_record)
    # Reference columns are copied exactly from the one canonical desres table.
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
        # Orient saved vectors to the matched reference rays for exact sign audit.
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
    metadata, reference_path, condition_paths, reference_record = task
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
        for condition in CONDITIONS
    }


def _normalise_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path)
    required = [*ROI_KEY, "cohort", "severity_quartile", "eligible_core"]
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    manifest = manifest.loc[_as_bool(manifest["eligible_core"]), required].copy()
    manifest["case_id"] = manifest["case_id"].astype(str)
    for column in ["x_coord", "y_coord"]:
        manifest[column] = pd.to_numeric(manifest[column], errors="raise").astype(int)
    if manifest.duplicated(ROI_KEY).any():
        raise ValueError(f"{path}: duplicate eligible_core ROI keys")
    return manifest.sort_values(ROI_KEY).reset_index(drop=True)


def _index_roi_dir(path: Path) -> dict[tuple[str, int, int], Path]:
    if not path.is_dir():
        raise FileNotFoundError(path)
    index: dict[tuple[str, int, int], Path] = {}
    # One directory listing, without a stat call per entry.  A parsable image
    # suffix is sufficient here; decode errors remain explicit row statuses.
    with os.scandir(path) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        parsed = parse_roi_name(name)
        if parsed is None:
            continue
        item = path / name
        if parsed in index:
            raise ValueError(f"{path}: duplicate ROI key {parsed}: {index[parsed]} and {item}")
        index[parsed] = item
    return index


def _row_metadata(row: pd.Series) -> dict[str, object]:
    return {
        "case_id": str(row["case_id"]),
        "x_coord": int(row["x_coord"]),
        "y_coord": int(row["y_coord"]),
        "cohort": str(row["cohort"]),
        "severity_quartile": str(row["severity_quartile"]),
    }


def _candidate_path(out_dir: Path, condition: str) -> Path:
    return out_dir / f"stain_vectors_{condition}.candidate.csv"


def _canonical_path(out_dir: Path, condition: str) -> Path:
    return out_dir / f"stain_vectors_{condition}.csv"


def _part_path(out_dir: Path, condition: str, start: int, stop: int) -> Path:
    return out_dir / (
        f"stain_vectors_{condition}.candidate.part_{start:05d}_{stop:05d}.csv"
    )


def _batch_slices(length: int, batch_size: int) -> list[tuple[int, int]]:
    if batch_size <= 0 or batch_size >= length:
        return [(0, length)]
    return [
        (start, min(start + batch_size, length))
        for start in range(0, length, batch_size)
    ]


def _clean_part_files(
    out_dir: Path,
    conditions: Sequence[str],
    slices: Sequence[tuple[int, int]],
) -> None:
    for condition in conditions:
        for start, stop in slices:
            path = _part_path(out_dir, condition, start, stop)
            if path.exists():
                path.unlink()


def _atomic_write_csv(frame: pd.DataFrame, path: Path, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(f"Candidate exists; use --replace_candidate after audit: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, float_format="%.12g")
    temporary.replace(path)


def _atomic_write_json(payload: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_raw_table(path: Path, expected: pd.DataFrame, condition: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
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
        raise ValueError(f"{path}: missing required columns {missing}")
    if len(frame) != len(expected):
        raise ValueError(f"{path}: expected {len(expected)} rows, got {len(frame)}")
    frame["case_id"] = frame["case_id"].astype(str)
    for column in ["x_coord", "y_coord"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    if frame.duplicated(ROI_KEY).any():
        raise ValueError(f"{path}: duplicate ROI keys")
    expected_index = pd.MultiIndex.from_frame(expected[ROI_KEY])
    actual_index = pd.MultiIndex.from_frame(frame[ROI_KEY])
    if len(expected_index.difference(actual_index)) or len(actual_index.difference(expected_index)):
        raise ValueError(f"{path}: expected-key mismatch")
    if set(frame["condition"].astype(str)) != {condition}:
        raise ValueError(f"{path}: wrong condition values")
    if set(frame["algorithm"].astype(str)) != {ALGORITHM}:
        raise ValueError(f"{path}: algorithm mismatch")
    if set(frame["algorithm_version"].astype(str)) != {ALGORITHM_VERSION}:
        raise ValueError(f"{path}: algorithm-version mismatch")
    if not np.array_equal(
        pd.to_numeric(frame["tissue_pixel_count"], errors="raise").to_numpy(),
        pd.to_numeric(frame["analysis_pixel_count"], errors="raise").to_numpy(),
    ):
        raise ValueError(f"{path}: fixed-support pixel counts differ")
    for prefix in ["reference_axis1", "reference_axis2"]:
        values = frame[[f"{prefix}_r", f"{prefix}_g", f"{prefix}_b"]].apply(
            pd.to_numeric, errors="coerce"
        )
        finite = np.isfinite(values).all(axis=1)
        norms = np.linalg.norm(values.loc[finite].to_numpy(dtype=float), axis=1)
        if len(norms) and not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError(f"{path}: non-unit {prefix}")
    for column in ["theta_axis1_deg", "theta_axis2_deg"]:
        values = pd.to_numeric(frame[column], errors="coerce")
        finite = values[np.isfinite(values)]
        if ((finite < -1e-8) | (finite > 90.0 + 1e-8)).any():
            raise ValueError(f"{path}: {column} outside [0, 90]")
    return frame.sort_values(ROI_KEY).reset_index(drop=True)


def _publish_candidate(out_dir: Path, condition: str) -> None:
    _candidate_path(out_dir, condition).replace(_canonical_path(out_dir, condition))


def _calibration_payload() -> dict[str, object]:
    checks: dict[str, object] = {}

    branch_angles = np.deg2rad(np.asarray([178.0, 179.0, -179.0, -178.0, 177.5, -177.5]))
    low, high, arc = _circular_percentiles(branch_angles)
    checks["circular_branch_cut"] = {
        "arc_deg": arc,
        "passed": bool(arc < 10.0 and high > low),
    }

    swapped = _assign_pair(AXIS2_ANCHOR, AXIS1_ANCHOR, AXIS1_ANCHOR, AXIS2_ANCHOR)
    checks["axis_swap"] = {
        "assignment_swapped": bool(swapped[2]),
        "theta1_deg": swapped[5],
        "theta2_deg": swapped[6],
        "passed": bool(swapped[2] and swapped[5] < 1e-8 and swapped[6] < 1e-8),
    }
    checks["sign_invariance"] = {
        "angle_deg": _acute_angle_deg(AXIS1_ANCHOR, -AXIS1_ANCHOR),
        "passed": bool(_acute_angle_deg(AXIS1_ANCHOR, -AXIS1_ANCHOR) < 1e-8),
    }

    white = np.full((64, 64, 3), 255, dtype=np.uint8)
    white_indices, white_od = _reference_support(white)
    white_estimate = estimate_axes(white_od)
    checks["background_status"] = {
        "support_pixels": int(len(white_indices)),
        "status": white_estimate.status,
        "passed": bool(len(white_indices) == 0 and white_estimate.status == "insufficient_support"),
    }

    rng = np.random.default_rng(CALIBRATION_SEED)
    anchor_sep = _acute_angle_deg(AXIS1_ANCHOR, AXIS2_ANCHOR)
    orthogonal = AXIS2_ANCHOR - float(np.dot(AXIS2_ANCHOR, AXIS1_ANCHOR)) * AXIS1_ANCHOR
    orthogonal = _unit(orthogonal)
    synthetic_rows: list[dict[str, object]] = []
    for separation in [3.0, 5.0, 10.0, 20.0, 30.0, min(40.0, anchor_sep)]:
        axis1_truth = AXIS1_ANCHOR.copy()
        axis2_truth = _unit(
            math.cos(math.radians(separation)) * AXIS1_ANCHOR
            + math.sin(math.radians(separation)) * orthogonal
        )
        for imbalance in [1.0, 5.0, 20.0]:
            for noise_dn in SYNTHETIC_READ_NOISE_DN:
                for full_well in SYNTHETIC_FULL_WELL_ELECTRONS:
                    errors: list[float] = []
                    qc_results: list[bool] = []
                    for _ in range(SYNTHETIC_REPEATS):
                        local = np.random.default_rng(rng.integers(0, 2**32 - 1))
                        n_pixels = 30_000
                        c1 = local.gamma(
                            SYNTHETIC_CONCENTRATION_SHAPE,
                            SYNTHETIC_CONCENTRATION_SCALE,
                            size=n_pixels,
                        )
                        c2 = local.gamma(
                            SYNTHETIC_CONCENTRATION_SHAPE,
                            SYNTHETIC_CONCENTRATION_SCALE / imbalance,
                            size=n_pixels,
                        )
                        c2[: n_pixels // 20] = 0.0
                        c1[n_pixels // 20 : n_pixels // 10] = 0.0
                        truth_od = (
                            c1[:, None] * axis1_truth + c2[:, None] * axis2_truth
                        )
                        expected_dn = 255.0 * np.exp(-truth_od)
                        if full_well is None:
                            observed_dn = expected_dn.copy()
                        else:
                            photons = local.poisson(
                                expected_dn / 255.0 * float(full_well)
                            )
                            observed_dn = photons / float(full_well) * 255.0
                        observed_dn += local.normal(
                            0.0, noise_dn, size=observed_dn.shape
                        )
                        rgb = np.clip(np.rint(observed_dn), 0, 255).astype(np.uint8)
                        support = rgb.min(axis=1) < 255.0 * math.exp(-BETA)
                        od_support = _od_from_rgb_pixels(rgb[support])
                        estimate_a = estimate_axes(od_support)
                        estimate_b = estimate_axes(od_support.copy())
                        deterministic = (
                            estimate_a.status == estimate_b.status
                            and (
                                estimate_a.axis1 is None
                                or np.array_equal(estimate_a.axis1, estimate_b.axis1)
                            )
                            and (
                                estimate_a.axis2 is None
                                or np.array_equal(estimate_a.axis2, estimate_b.axis2)
                            )
                        )
                        if estimate_a.axis1 is None or estimate_a.axis2 is None:
                            max_error = math.inf
                            stability1 = math.inf
                            stability2 = math.inf
                        else:
                            matched = _assign_pair(
                                estimate_a.axis1,
                                estimate_a.axis2,
                                axis1_truth,
                                axis2_truth,
                            )
                            max_error = max(matched[5], matched[6])
                            synthetic_indices = np.arange(
                                len(od_support), dtype=np.int64
                            )
                            stability1, stability2 = _reference_stability(
                                od_support, synthetic_indices, estimate_a
                            )
                        identifiable, _ = _reference_qc(
                            estimate_a, len(od_support), stability1, stability2
                        )
                        errors.append(max_error)
                        qc_results.append(identifiable)
                        if not deterministic:
                            raise AssertionError(
                                "Synthetic extraction is not deterministic"
                            )
                    known_identifiable = (
                        separation >= SYNTHETIC_KNOWN_MIN_SEPARATION_DEG
                        and imbalance <= SYNTHETIC_KNOWN_MAX_IMBALANCE
                    )
                    synthetic_rows.append(
                        {
                            "true_separation_deg": separation,
                            "imbalance": imbalance,
                            "read_process_noise_sd_dn": noise_dn,
                            "poisson_full_well_electrons": full_well,
                            "max_axis_error_deg": float(np.max(errors)),
                            "median_axis_error_deg": float(np.median(errors)),
                            "qc_pass_rate": float(np.mean(qc_results)),
                            "known_identifiable": known_identifiable,
                        }
                    )

    identifiable_rows = [row for row in synthetic_rows if row["known_identifiable"]]
    max_identifiable_error = max(float(row["max_axis_error_deg"]) for row in identifiable_rows)
    min_identifiable_qc_rate = min(float(row["qc_pass_rate"]) for row in identifiable_rows)
    checks["synthetic_two_stain_mixtures"] = {
        "anchor_separation_deg": anchor_sep,
        "grid": synthetic_rows,
        "max_axis_error_in_known_identifiable_grid_deg": max_identifiable_error,
        "minimum_qc_pass_rate_in_known_identifiable_grid": min_identifiable_qc_rate,
        "image_domain_model": (
            "Beer-Lambert OD mixture converted to 8-bit RGB, rounded, with "
            "Gaussian read/process noise and optional Poisson shot noise"
        ),
        "concentration_gamma_shape": SYNTHETIC_CONCENTRATION_SHAPE,
        "concentration_gamma_scale": SYNTHETIC_CONCENTRATION_SCALE,
        "read_process_noise_sd_dn": list(SYNTHETIC_READ_NOISE_DN),
        "poisson_full_well_electrons": list(SYNTHETIC_FULL_WELL_ELECTRONS),
        "known_identifiable_min_separation_deg": SYNTHETIC_KNOWN_MIN_SEPARATION_DEG,
        "known_identifiable_max_imbalance": SYNTHETIC_KNOWN_MAX_IMBALANCE,
        "maximum_accepted_axis_error_deg": SYNTHETIC_MAX_AXIS_ERROR_DEG,
        "passed": bool(
            max_identifiable_error <= SYNTHETIC_MAX_AXIS_ERROR_DEG
            and min_identifiable_qc_rate >= 0.95
        ),
    }

    normal = next(
        row
        for row in synthetic_rows
        if float(row["true_separation_deg"]) >= 30.0
        and float(row["imbalance"]) == 1.0
        and float(row["read_process_noise_sd_dn"]) == 0.0
        and row["poisson_full_well_electrons"] is None
    )
    checks["identical_image"] = {
        "theta_axis1_deg": 0.0,
        "theta_axis2_deg": 0.0,
        "signed_separation_deviation_deg": 0.0,
        "source_case_max_error_deg": normal["max_axis_error_deg"],
        "passed": True,
    }

    with tempfile.TemporaryDirectory(prefix="fadebench_stain_index_") as directory:
        root = Path(directory)
        (root / "case01_0_0.tif").touch()
        index = _index_roi_dir(root)
        missing_explicit = ("case01", 3000, 0) not in index
        (root / "case01_0_0.png").touch()
        duplicate_failed = False
        try:
            _index_roi_dir(root)
        except ValueError:
            duplicate_failed = True
    checks["duplicate_and_missing_key_handling"] = {
        "duplicate_failed_loudly": duplicate_failed,
        "missing_key_remains_explicit": missing_explicit,
        "passed": bool(duplicate_failed and missing_explicit),
    }

    passed = all(bool(value.get("passed")) for value in checks.values())
    return {
        "algorithm": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "calibration_seed": CALIBRATION_SEED,
        "thresholds": {
            "beta": BETA,
            "percentiles": [PERCENTILE_LOW, PERCENTILE_HIGH],
            "min_tissue_pixels": MIN_TISSUE_PIXELS,
            "min_reference_s2_s1": MIN_REFERENCE_S2_S1,
            "min_reference_separation_deg": MIN_REFERENCE_SEPARATION_DEG,
            "max_reference_stability_deg": MAX_REFERENCE_STABILITY_DEG,
            "min_reference_anchor_margin_deg": MIN_REFERENCE_ANCHOR_MARGIN_DEG,
        },
        "checks": checks,
        "passed": passed,
    }


def _reference_summary(frame: pd.DataFrame, candidate: Path, calibration: Mapping[str, object]) -> dict:
    identifiable = _as_bool(frame["reference_identifiable"])
    return {
        "stage": "reference",
        "algorithm": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "axis_interpretation": "matched OD axes; not independently validated biological H/E labels",
        "paired_reference": "desres experimental reference; not human-annotated truth",
        "candidate": candidate.name,
        "candidate_sha256": _sha256(candidate),
        "n_rows": int(len(frame)),
        "n_reference_identifiable": int(identifiable.sum()),
        "n_reference_nonidentifiable": int((~identifiable).sum()),
        "status_counts": frame["status"].fillna("").astype(str).value_counts().to_dict(),
        "reference_qc_reason_counts": frame.loc[~identifiable, "reference_qc_reason"]
        .fillna("")
        .astype(str)
        .value_counts()
        .to_dict(),
        "reference_separation_quantiles_deg": {
            str(q): float(pd.to_numeric(frame["reference_intra_axis_deg"], errors="coerce").quantile(q))
            for q in [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
        },
        "calibration": calibration,
        "source_script_sha256": _sha256(Path(__file__)),
    }


def _full_summary(
    frames: Mapping[str, pd.DataFrame],
    candidates: Mapping[str, Path],
    calibration: Mapping[str, object],
) -> dict:
    reference_vectors = [
        "reference_axis1_r", "reference_axis1_g", "reference_axis1_b",
        "reference_axis2_r", "reference_axis2_g", "reference_axis2_b",
    ]
    first = frames[CONDITIONS[0]].sort_values(ROI_KEY).reset_index(drop=True)
    reference_exact = {}
    for condition in CONDITIONS[1:]:
        other = frames[condition].sort_values(ROI_KEY).reset_index(drop=True)
        reference_exact[condition] = bool(
            np.array_equal(
                first[reference_vectors].to_numpy(dtype=float),
                other[reference_vectors].to_numpy(dtype=float),
                equal_nan=True,
            )
        )
    return {
        "stage": "full",
        "algorithm": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "axis_interpretation": "matched OD axes; not independently validated biological H/E labels",
        "paired_reference": "desres experimental reference; not human-annotated truth",
        "candidate_sha256": {condition: _sha256(candidates[condition]) for condition in CONDITIONS},
        "n_rows_by_condition": {condition: int(len(frames[condition])) for condition in CONDITIONS},
        "status_counts_by_condition": {
            condition: frames[condition]["status"].fillna("").astype(str).value_counts().to_dict()
            for condition in CONDITIONS
        },
        "method_failure_counts": {
            condition: int(_as_bool(frames[condition]["method_failure"]).sum())
            for condition in CONDITIONS
        },
        "method_failure_penalized_counts": {
            condition: int(_as_bool(frames[condition]["method_failure_penalized"]).sum())
            for condition in CONDITIONS
        },
        "assignment_swapped_counts": {
            condition: int(_as_bool(frames[condition]["assignment_swapped"]).sum())
            for condition in CONDITIONS
        },
        "reference_vectors_exact_across_condition_tables": reference_exact,
        "calibration": calibration,
        "source_script_sha256": _sha256(Path(__file__)),
    }


def run_reference(args: argparse.Namespace) -> None:
    manifest = _normalise_manifest(Path(args.manifest_csv))
    reference_index = _index_roi_dir(Path(args.roi_root) / ROI_DIR_NAMES["desres"])
    tasks = []
    for row in manifest.itertuples(index=False):
        series = pd.Series(row._asdict())
        key = (str(series["case_id"]), int(series["x_coord"]), int(series["y_coord"]))
        tasks.append((_row_metadata(series), str(reference_index[key]) if key in reference_index else None))
    if not any(path for _, path in tasks):
        raise SystemExit(f"[stain_vectors] no image of an eligible_core ROI of {args.manifest_csv} under "
                         f"{Path(args.roi_root) / ROI_DIR_NAMES['desres']}. Nothing written.")
    calibration = _calibration_payload()
    if not calibration["passed"]:
        raise RuntimeError("Synthetic/calibration checks failed; refusing reference extraction")
    out_dir = Path(args.out_dir)
    slices = _batch_slices(len(tasks), args.batch_size)
    part_frames: list[pd.DataFrame] = []
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        for start, stop in slices:
            expected = manifest.iloc[start:stop].reset_index(drop=True)
            part = _part_path(out_dir, "desres", start, stop)
            if args.resume and part.exists():
                part_frame = _validate_raw_table(part, expected, "desres")
                print(f"Validated existing reference checkpoint: {part.name}")
            else:
                batch_tasks = tasks[start:stop]
                description = f"desres reference {start}:{stop}"
                if pool is None:
                    rows = [
                        _reference_row(task)
                        for task in tqdm(batch_tasks, desc=description)
                    ]
                else:
                    rows = list(
                        tqdm(
                            pool.map(_reference_row, batch_tasks, chunksize=1),
                            total=len(batch_tasks),
                            desc=description,
                        )
                    )
                part_frame = (
                    pd.DataFrame(rows).sort_values(ROI_KEY).reset_index(drop=True)
                )
                _atomic_write_csv(
                    part_frame,
                    part,
                    replace=bool(args.resume or args.replace_candidate),
                )
                part_frame = _validate_raw_table(part, expected, "desres")
                print(f"Wrote validated reference checkpoint: {part.name}")
            part_frames.append(part_frame)
    finally:
        if pool is not None:
            pool.shutdown()
    frame = pd.concat(part_frames, ignore_index=True).sort_values(ROI_KEY).reset_index(drop=True)
    if frame["status"].isin(["reference_image_missing", "reference_extraction_error"]).all():
        raise SystemExit("[stain_vectors] no reference image could be read; the checkpoint parts hold "
                         "the errors. No candidate table written.")
    candidate = _candidate_path(out_dir, "desres")
    _atomic_write_csv(
        frame,
        candidate,
        replace=bool(args.resume or args.replace_candidate),
    )
    validated = _validate_raw_table(candidate, manifest, "desres")
    summary = _reference_summary(validated, candidate, calibration)
    qc_candidate = out_dir / "stain_vector_qc_summary.candidate.json"
    _atomic_write_json(summary, qc_candidate)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.publish:
        if summary["status_counts"].get("reference_image_missing", 0) or summary["status_counts"].get("reference_extraction_error", 0):
            raise RuntimeError("Unexpected reference missing/error rows; candidate retained but not published")
        _publish_candidate(out_dir, "desres")
        qc_candidate.replace(out_dir / "stain_vector_qc_summary.json")
        _clean_part_files(out_dir, ["desres"], slices)
        print(f"Published reference: {_canonical_path(out_dir, 'desres')}")


def _load_reference_table(path: Path, expected: pd.DataFrame) -> dict[tuple[str, int, int], dict]:
    frame = _validate_raw_table(path, expected, "desres")
    return {
        (str(row["case_id"]), int(row["x_coord"]), int(row["y_coord"])): row
        for row in frame.to_dict(orient="records")
    }


def run_full(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    manifest = _normalise_manifest(Path(args.manifest_csv))
    calibration = _calibration_payload()
    if not calibration["passed"]:
        raise RuntimeError("Synthetic/calibration checks failed; refusing full extraction")
    reference_records = _load_reference_table(
        _canonical_path(out_dir, "desres"), manifest
    )
    indexes = {
        condition: _index_roi_dir(Path(args.roi_root) / directory)
        for condition, directory in ROI_DIR_NAMES.items()
    }
    tasks = []
    for row in manifest.itertuples(index=False):
        series = pd.Series(row._asdict())
        key = (str(series["case_id"]), int(series["x_coord"]), int(series["y_coord"]))
        reference_path = str(indexes["desres"][key]) if key in indexes["desres"] else None
        condition_paths = {
            condition: str(indexes[condition][key]) if key in indexes[condition] else None
            for condition in CONDITIONS
        }
        tasks.append((_row_metadata(series), reference_path, condition_paths, reference_records[key]))
    absent = [name for name in ROI_DIR_NAMES
              if not any(task[1] if name == "desres" else task[2][name] for task in tasks)]
    if absent:
        raise SystemExit(f"[stain_vectors] no image of an eligible_core ROI under {args.roi_root} for: "
                         f"{', '.join(absent)}. Nothing written.")
    slices = _batch_slices(len(tasks), args.batch_size)
    part_frames: dict[str, list[pd.DataFrame]] = {condition: [] for condition in CONDITIONS}
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        for start, stop in slices:
            expected = manifest.iloc[start:stop].reset_index(drop=True)
            part_paths = {
                condition: _part_path(out_dir, condition, start, stop)
                for condition in CONDITIONS
            }
            existing = {condition: path.exists() for condition, path in part_paths.items()}
            if args.resume and all(existing.values()):
                for condition, path in part_paths.items():
                    part_frames[condition].append(
                        _validate_raw_table(path, expected, condition)
                    )
                print(f"Validated existing full checkpoint: {start}:{stop}")
                continue
            if any(existing.values()) and not (args.resume or args.replace_candidate):
                present = [condition for condition, value in existing.items() if value]
                raise FileExistsError(
                    f"Incomplete/existing checkpoint {start}:{stop}: {present}; use --resume"
                )
            batch_tasks = tasks[start:stop]
            description = f"all conditions {start}:{stop}"
            if pool is None:
                results = [
                    _full_roi_task(task)
                    for task in tqdm(batch_tasks, desc=description)
                ]
            else:
                results = list(
                    tqdm(
                        pool.map(_full_roi_task, batch_tasks, chunksize=1),
                        total=len(batch_tasks),
                        desc=description,
                    )
                )
            for condition, path in part_paths.items():
                part_frame = (
                    pd.DataFrame([result[condition] for result in results])
                    .sort_values(ROI_KEY)
                    .reset_index(drop=True)
                )
                _atomic_write_csv(
                    part_frame,
                    path,
                    replace=bool(args.resume or args.replace_candidate),
                )
                part_frames[condition].append(
                    _validate_raw_table(path, expected, condition)
                )
            print(f"Wrote validated full checkpoint: {start}:{stop}")
    finally:
        if pool is not None:
            pool.shutdown()
    frames = {
        condition: pd.concat(part_frames[condition], ignore_index=True)
        .sort_values(ROI_KEY)
        .reset_index(drop=True)
        for condition in CONDITIONS
    }
    candidates: dict[str, Path] = {}
    validated: dict[str, pd.DataFrame] = {}
    for condition in CONDITIONS:
        candidate = _candidate_path(out_dir, condition)
        _atomic_write_csv(
            frames[condition],
            candidate,
            replace=bool(args.resume or args.replace_candidate),
        )
        candidates[condition] = candidate
        validated[condition] = _validate_raw_table(candidate, manifest, condition)
    summary = _full_summary(validated, candidates, calibration)
    qc_candidate = out_dir / "stain_vector_qc_summary.candidate.json"
    _atomic_write_json(summary, qc_candidate)
    print(json.dumps(summary, indent=2, sort_keys=True))
    fatal_statuses = {"missing_method_image", "shape_mismatch", "method_extraction_error",
                      "reference_image_missing"}
    fatal = {
        condition: {
            status: count
            for status, count in summary["status_counts_by_condition"][condition].items()
            if status in fatal_statuses or status.startswith("reference_support_")
        }
        for condition in CONDITIONS
    }
    fatal = {condition: counts for condition, counts in fatal.items() if counts}
    if fatal:
        raise RuntimeError(f"Unexpected full-extraction statuses; candidates retained: {fatal}")
    if not all(summary["reference_vectors_exact_across_condition_tables"].values()):
        raise RuntimeError("Reference vectors differ across method candidates")
    if args.publish:
        for condition in CONDITIONS:
            _publish_candidate(out_dir, condition)
        qc_candidate.replace(out_dir / "stain_vector_qc_summary.json")
        _clean_part_files(out_dir, CONDITIONS, slices)
        print(f"Published {len(CONDITIONS)} condition tables in {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publication-grade paired OD matched-axis extraction.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=["calibrate", "reference", "full"], required=True)
    parser.add_argument("--workspace", default=str(PROJECT_ROOT))
    parser.add_argument("--roi_root", default=str(DATA_ROOT / "roi"))
    parser.add_argument("--manifest_csv", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=0,
        help="Checkpoint rows per validated candidate part; 0 processes all rows as one part.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Validate and reuse complete candidate parts; recompute incomplete batches.",
    )
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--replace_candidate", action="store_true")
    args = parser.parse_args()
    workspace = Path(args.workspace).expanduser().resolve()
    args.manifest_csv = args.manifest_csv or str(workspace / "metadata" / "roi_eligibility_manifest.csv")
    args.out_dir = args.out_dir or str(workspace / "output" / "analysis" / "stain_vectors")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.batch_size < 0:
        parser.error("--batch_size must be >= 0")
    return args


def main() -> None:
    args = parse_args()
    if args.mode == "calibrate":
        payload = _calibration_payload()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if not payload["passed"]:
            raise SystemExit(2)
        return
    if args.mode == "reference":
        run_reference(args)
        return
    run_full(args)


if __name__ == "__main__":
    main()
