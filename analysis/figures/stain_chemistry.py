#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate paired estimated OD stain-basis geometry analyses and figures."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, FancyArrowPatch

from analysis.figures.common import (
    BOX_ROWS,
    METHOD_COLORS,
    METHOD_LABEL,
    METHODS_WITH_PRED,
    require_test_cases,
    save_figure,
)
from analysis.roi_eligibility import load_eligibility_manifest


ROI_KEY = ["case_id", "x_coord", "y_coord"]
CONDITIONS = BOX_ROWS
METHODS = METHODS_WITH_PRED
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]
COHORTS = ["cohort1", "cohort2", "cohort3"]
COHORT_NAME = {
    "cohort1": "Cohort 1 (internal)",
    "cohort2": "Cohort 2 (external)",
    "cohort3": "Cohort 3 (external)",
}
COHORT_MARKERS = {"cohort1": "o", "cohort2": "s", "cohort3": "^"}  # panel g WSI points
# Panels are drawn at printed size: the assembled figure is 170 mm wide, so every
# font size is the printed size (text >= 7 pt; a label holding a subscript is
# 9 pt, so the subscript, drawn at 70%, stays above 6 pt). Rows: a | b | c,
# d | e, f, g; d is wider than e so the per-category pitch matches (6 categories
# in d, 5 in e), and f and g are equally tall. Saved with tight_bbox=False so the
# panels tile without rescaling.
ROW_WIDTH = 170 / 25.4
PANEL_SIZE = {
    "a": (ROW_WIDTH / 3, 2.05),
    "b": (ROW_WIDTH / 3, 2.05),
    "c": (ROW_WIDTH / 3, 2.05),
    "d": (ROW_WIDTH * 6 / 11, 2.2),
    "e": (ROW_WIDTH * 5 / 11, 2.2),
    "f": (ROW_WIDTH, 2.5),
    "g": (ROW_WIDTH, 2.5),
}
KEY_FONTSIZE = 7.5     # the strata key below panels f and g
KEY_SPACE = 0.11       # figure fraction kept free for that key
QUARTILE_STEP = 0.19   # x spacing of the Q1-Q4 estimates inside a method group (f)
COHORT_STEP = 0.26     # x spacing of the three cohorts inside a method group (g)
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20_260_718
ENDPOINT_COLUMNS = {
    "H_recovery": "recovery_H_deg",
    "E_recovery": "recovery_E_deg",
    "separation_magnitude_recovery": "recovery_separation_magnitude_deg",
}
ENDPOINT_LABELS = {
    "H_recovery": "H-like recovery $\\mathbfit{R}_{\\mathbfit{H}}$ (°)\n(+ = closer)",
    "E_recovery": "E-like recovery $\\mathbfit{R}_{\\mathbfit{E}}$ (°)\n(+ = closer)",
    "separation_magnitude_recovery": (
        "Separation-magnitude\nrecovery $\\mathbfit{R}_{\\mathbfit{Sep}}$ (°)\n(+ = closer)"
    ),
}
SIGNED_LABEL = "Separation deviation\n$\\mathbf{\\Delta}_{\\mathbfit{Sep}}$ (°)\n(0 = reference, + = wider)"


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna("").astype(str).str.lower().isin({"true", "1", "yes"})


def _normalise_keys(frame: pd.DataFrame, source: Path) -> pd.DataFrame:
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
    test_cases: set[str],
) -> dict[str, pd.DataFrame]:
    core = _normalise_keys(
        manifest.loc[_as_bool(manifest["eligible_core"])].copy(),
        stain_dir.parents[2] / "metadata" / "roi_eligibility_manifest.csv",
    )
    if not set(core["case_id"]).issubset(test_cases):
        raise ValueError("eligible_core manifest contains non-test cases")
    expected_keys = core[ROI_KEY]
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
    for condition in ["desres", *CONDITIONS]:
        path = stain_dir / f"stain_vectors_{condition}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = _normalise_keys(pd.read_csv(path), path)
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{path}: missing publication columns {missing}")
        # A stain-vector table may cover a superset of eligible_core. Require every
        # eligible ROI to be present, then restrict and order the table to
        # eligible_core so all condition tables stay row-aligned.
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

    base = tables["desres"]
    for condition in CONDITIONS:
        frame = tables[condition]
        if not np.array_equal(
            base[reference_vectors].to_numpy(float),
            frame[reference_vectors].to_numpy(float),
            equal_nan=True,
        ):
            raise ValueError(f"{condition}: reference vectors differ from desres table")
        if not np.array_equal(
            base["tissue_pixel_count"].to_numpy(),
            frame["analysis_pixel_count"].to_numpy(),
        ):
            raise ValueError(f"{condition}: fixed desres support count mismatch")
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


def _metadata_frame(manifest: pd.DataFrame) -> pd.DataFrame:
    required = [
        *ROI_KEY,
        "cohort",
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
            "Eligibility manifest lacks final stain-geometry flags. Run "
            f"analysis/roi_eligibility.py after extraction. Missing: {missing}"
        )
    frame = manifest.loc[_as_bool(manifest["eligible_core"]), required].copy()
    for column in [
        "global_upper_20pct",
        "global_upper_10pct",
        "eligible_stain_geometry_primary",
        "eligible_stain_geometry_all_finite",
    ]:
        frame[column] = _as_bool(frame[column])
    return _normalise_keys(frame, Path("roi_eligibility_manifest.csv"))


def _build_roi_recovery(
    tables: Mapping[str, pd.DataFrame],
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = _metadata_frame(manifest)
    original = tables["original"]
    rows: list[pd.DataFrame] = []
    for method in METHODS:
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
    for condition_name in CONDITIONS:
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
    subset = recovery.loc[_as_bool(recovery[population_column])].copy()
    long = subset.melt(
        id_vars=["method", "case_id", "cohort", *extra_groups],
        value_vars=list(ENDPOINT_COLUMNS.values()),
        var_name="endpoint_column",
        value_name="roi_recovery_deg",
    )
    reverse = {value: key for key, value in ENDPOINT_COLUMNS.items()}
    long["endpoint"] = long["endpoint_column"].map(reverse)
    grouped = ["method", "case_id", "cohort", "endpoint", *extra_groups]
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
    subset = signed.loc[_as_bool(signed[population_column])].copy()
    out = (
        subset.groupby(["condition", "case_id", "cohort"], observed=True)[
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


def _atomic_publish_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f"{path.stem}.candidate.csv")
    temporary = candidate.with_suffix(candidate.suffix + ".tmp")
    frame.to_csv(temporary, index=False, float_format="%.10g")
    temporary.replace(candidate)
    check = pd.read_csv(candidate)
    if len(check) != len(frame) or list(check.columns) != list(frame.columns):
        raise ValueError(f"{candidate}: candidate table validation failed")
    candidate.replace(path)
    print(f"  -> {path}")


def _draw_estimate(ax, x: float, row, color, cap: float, marker: str = "D") -> None:
    """Black capped 95% CI and a marker (a diamond unless panel g marks the
    cohort) filled in the method colour for the median of WSI medians."""
    ax.vlines(x, row.ci_low, row.ci_high, color="black", linewidth=1.0, zorder=4)
    ax.hlines([row.ci_low, row.ci_high], x - cap, x + cap, color="black", linewidth=0.8, zorder=4)
    ax.scatter(x, row.estimate, marker=marker, s=18, facecolor=color, edgecolor="black",
               linewidth=0.55, zorder=5)


def _category_axis(ax, labels: Sequence[str]) -> None:
    # Method names are rotated: five horizontal names do not fit a third of 170 mm.
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", rotation_mode="anchor", fontweight="bold")
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.axhline(0.0, color="0.35", linewidth=0.7, linestyle="--", zorder=1)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    ax.set_title("")


def _summary_row(summary: pd.DataFrame, **keys):
    mask = np.ones(len(summary), dtype=bool)
    for column, value in keys.items():
        mask &= summary[column].eq(value).to_numpy()
    if mask.sum() != 1:
        raise ValueError(f"Expected one summary row for {keys}")
    return summary.loc[mask].iloc[0]


def _plot_wsi_effect(
    ax,
    slide: pd.DataFrame,
    summary: pd.DataFrame,
    endpoint: str,
    order: Sequence[str],
    label_map: Mapping[str, str],
    group_column: str,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
) -> None:
    # Same visual grammar as Figure 2: filled WSI-median points, a black
    # capped 95% CI, and a filled diamond for the median of WSI medians.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for index, group in enumerate(order):
        points = slide.loc[
            slide[group_column].eq(group) & slide["endpoint"].eq(endpoint)
        ].sort_values("case_id")
        values = points["wsi_median_deg"].to_numpy(float)
        jitter = rng.uniform(-0.14, 0.14, size=len(values))
        ax.scatter(np.full(len(values), index) + jitter, values, s=7,
                   color=METHOD_COLORS[group], alpha=0.5, linewidths=0, zorder=2)
        row = _summary_row(summary, **{group_column: group, "endpoint": endpoint})
        _draw_estimate(ax, index, row, METHOD_COLORS[group], cap=0.07)
    _category_axis(ax, [label_map[item] for item in order])
    ax.set_ylabel(ylabel, fontweight="bold")
    if ylim is not None:
        ax.set_ylim(*ylim)


def _effect_ylim(slide: pd.DataFrame, summary: pd.DataFrame, endpoints: Sequence[str]) -> tuple[float, float]:
    values = slide.loc[slide["endpoint"].isin(endpoints), "wsi_median_deg"].to_numpy(float)
    ci = summary.loc[summary["endpoint"].isin(endpoints), ["ci_low", "ci_high"]].to_numpy(float).ravel()
    values = np.concatenate([values[np.isfinite(values)], ci[np.isfinite(ci)], [0.0]])
    low, high = float(values.min()), float(values.max())
    pad = max(1.0, 0.08 * (high - low if high > low else 1.0))
    return low - pad, high + pad


def _plot_quartiles(axes, summary: pd.DataFrame) -> str:
    """Panel f: inside each method group the four quartile estimates sit left to
    right (Q1 -> Q4). Quartiles are separate estimates on partly different WSI
    sets, so nothing joins them, and 20 estimates per facet leave no room for
    per-WSI points. Returns the key text."""
    offsets = (np.arange(len(QUARTILES)) - (len(QUARTILES) - 1) / 2) * QUARTILE_STEP
    for ax, endpoint in zip(axes, ENDPOINT_COLUMNS):
        for index, method in enumerate(METHODS):
            for offset, quartile in zip(offsets, QUARTILES):
                row = _summary_row(summary, method=method, endpoint=endpoint,
                                   severity_quartile=quartile)
                _draw_estimate(ax, index + offset, row, METHOD_COLORS[method], cap=0.045)
        _category_axis(ax, [METHOD_LABEL[method] for method in METHODS])
        ax.set_ylabel(ENDPOINT_LABELS[endpoint], fontweight="bold")
    counts = [int(_summary_row(summary, method=METHODS[0], endpoint="H_recovery",
                               severity_quartile=quartile).n_wsi) for quartile in QUARTILES]
    return ("Left to right within each method: "
            + " · ".join(f"{q} ({n} WSIs)" for q, n in zip(QUARTILES, counts)))


def _plot_schematic(ax) -> None:
    """Schematic of the estimated OD stain-basis geometry (picture only, no data).

    The estimands are defined in words in the caption, and their formulas and
    the axis matching in the Methods; the y labels and the caption say positive =
    closer to the reference. The axes are locked
    to equal aspect so the drawn angles are true, and the x/y spans carry the
    panel a canvas ratio so the drawing fills the panel without letterboxing.
    The generic "Method" is neutral grey, not a method colour, so the schematic
    cannot be misread as one particular normaliser.
    """
    width, height = PANEL_SIZE["a"]
    span_x = 1.2485
    bottom = -0.22  # room for the line-style key below the origin
    ax.set_xlim(-span_x / 2, span_x / 2)
    ax.set_ylim(bottom, bottom + span_x * height / width)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title("")

    origin = np.array([0.0, 0.0])
    grey_orig, grey_meth = "0.55", "0.25"
    # Separation is an acute angle (at most 90°), so every drawn pair stays
    # below it: reference 40°, Method 68°, Original 84°.
    ref_h, ref_e = 110.0, 70.0       # paired reference axes
    met_h, met_e = 124.0, 56.0       # a generic normalisation method
    org_h, org_e = 132.0, 48.0       # the faded Original
    len_ref, len_ray = 0.78, 0.66
    r_letter, r_sep_arc, r_sep_lab = 0.855, 0.720, 0.800
    r_theta_arc, r_theta_lab = 0.500, 0.605

    def polar(angle_deg: float, radius: float) -> np.ndarray:
        radians = math.radians(angle_deg)
        return origin + radius * np.asarray([math.cos(radians), math.sin(radians)])

    for angle, letter in ((ref_h, "H"), (ref_e, "E")):
        ax.add_patch(FancyArrowPatch(
            origin, polar(angle, len_ref), arrowstyle="-|>", mutation_scale=7,
            lw=1.2, color="black", shrinkA=0, shrinkB=0, zorder=3,
        ))
        label_x, label_y = polar(angle, r_letter)
        ax.text(label_x, label_y, letter, fontsize=9, color="black",
                ha="center", va="center", zorder=4)

    for angles, color, style in (
        ((org_h, org_e), grey_orig, (0, (4, 2.2))),
        ((met_h, met_e), grey_meth, (0, (5, 1.8, 1, 1.8))),
    ):
        for angle in angles:
            tip = polar(angle, len_ray)
            ax.plot([origin[0], tip[0]], [origin[1], tip[1]], color=color,
                    ls=style, lw=1.0, zorder=2, solid_capstyle="butt")

    ax.plot([origin[0]], [origin[1]], marker="o", ms=2.2, color="black", zorder=5)

    # theta wedges: a light fill makes the measured angle unmistakable, with the
    # arc drawn on top and the label placed polar at the wedge mid-angle.
    for angle_lo, angle_hi, label in (
        (ref_h, met_h, r"$\theta_H$"),
        (met_e, ref_e, r"$\theta_E$"),
    ):
        sweep = np.radians(np.linspace(angle_lo, angle_hi, 48))
        ax.fill(
            np.concatenate([[origin[0]], origin[0] + r_theta_arc * np.cos(sweep)]),
            np.concatenate([[origin[1]], origin[1] + r_theta_arc * np.sin(sweep)]),
            color=grey_meth, alpha=0.13, lw=0, zorder=0,
        )
        ax.add_patch(Arc(origin, 2 * r_theta_arc, 2 * r_theta_arc, theta1=angle_lo,
                         theta2=angle_hi, color=grey_meth, lw=0.9, zorder=2))
        mid_x, mid_y = polar(0.5 * (angle_lo + angle_hi), r_theta_lab)
        ax.text(mid_x, mid_y, label, color=grey_meth, fontsize=9,
                ha="center", va="center", zorder=4)

    ax.add_patch(Arc(origin, 2 * r_sep_arc, 2 * r_sep_arc, theta1=ref_e,
                     theta2=ref_h, color="black", lw=0.8, zorder=2))
    sep_x, sep_y = polar(0.5 * (ref_e + ref_h), r_sep_lab)
    ax.text(sep_x, sep_y, "reference\nseparation", fontsize=7.5, color="black",
            ha="center", va="center", linespacing=1.3, zorder=4)

    ax.legend(
        handles=[
            Line2D([], [], color="black", lw=1.2, ls="-", label="Reference"),
            Line2D([], [], color=grey_orig, lw=1.0, ls=(0, (4, 2.2)), label="Original"),
            Line2D([], [], color=grey_meth, lw=1.0, ls=(0, (5, 1.8, 1, 1.8)), label="Method"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
        fontsize=7.5, handlelength=1.8, handletextpad=0.4, columnspacing=0.9,
        borderpad=0.0,
    )


def _plot_cohorts(axes, slide: pd.DataFrame, summary: pd.DataFrame) -> list:
    """Panel g: inside each method group the three cohorts sit left to right, each
    with its per-WSI medians (7-13 WSIs per cohort, few enough to show every one),
    the median of WSI medians and its 95% CI; the cohort's shape marks both the
    points and the median. Returns the key handles."""
    offsets = (np.arange(len(COHORTS)) - (len(COHORTS) - 1) / 2) * COHORT_STEP
    for ax, endpoint in zip(axes, ENDPOINT_COLUMNS):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        for index, method in enumerate(METHODS):
            for offset, cohort in zip(offsets, COHORTS):
                values = slide.loc[
                    slide["method"].eq(method) & slide["endpoint"].eq(endpoint)
                    & slide["cohort"].eq(cohort)
                ].sort_values("case_id")["wsi_median_deg"].to_numpy(float)
                jitter = rng.uniform(-0.055, 0.055, size=len(values))
                ax.scatter(index + offset + jitter, values, s=6, marker=COHORT_MARKERS[cohort],
                           color=METHOD_COLORS[method], alpha=0.5, linewidths=0, zorder=2)
                row = _summary_row(summary, cohort=cohort, method=method, endpoint=endpoint)
                _draw_estimate(ax, index + offset, row, METHOD_COLORS[method], cap=0.05,
                               marker=COHORT_MARKERS[cohort])
        _category_axis(ax, [METHOD_LABEL[method] for method in METHODS])
        ax.set_ylabel(ENDPOINT_LABELS[endpoint], fontweight="bold")
    handles = []
    for cohort in COHORTS:
        row = _summary_row(summary, cohort=cohort, method=METHODS[0], endpoint="H_recovery")
        handles.append(Line2D(
            [], [], linestyle="none", marker=COHORT_MARKERS[cohort], markersize=4.5,
            markerfacecolor="0.6", markeredgecolor="black", markeredgewidth=0.55,
            label=f"{COHORT_NAME[cohort]}: {int(row.n_wsi)} WSIs, {int(row.n_roi):,} ROIs",
        ))
    return handles


def _make_figures(
    out_dir: Path,
    slide_primary: pd.DataFrame,
    overall_primary: pd.DataFrame,
    signed_primary: pd.DataFrame,
    signed_summary_primary: pd.DataFrame,
    quartile_summary: pd.DataFrame,
    cohort_summary: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_ylim = _effect_ylim(
        slide_primary,
        overall_primary,
        ["H_recovery", "E_recovery"],
    )

    fig, ax = plt.subplots(figsize=PANEL_SIZE["a"])
    _plot_schematic(ax)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    save_figure(fig, out_dir / "od_stain_geometry_schematic.pdf", tight_bbox=False)

    for endpoint, filename, panel_key in [
        ("H_recovery", "stain_vector_H_recovery_overall.pdf", "b"),
        ("E_recovery", "stain_vector_E_recovery_overall.pdf", "c"),
    ]:
        fig, ax = plt.subplots(figsize=PANEL_SIZE[panel_key])
        _plot_wsi_effect(
            ax,
            slide_primary,
            overall_primary,
            endpoint,
            METHODS,
            METHOD_LABEL,
            "method",
            ENDPOINT_LABELS[endpoint],
            ylim=shared_ylim,
        )
        fig.tight_layout()
        save_figure(fig, out_dir / filename, tight_bbox=False)

    fig, ax = plt.subplots(figsize=PANEL_SIZE["d"])
    signed_for_plot = signed_primary.rename(columns={"condition": "method"}).copy()
    signed_for_plot["endpoint"] = "signed_separation"
    signed_summary_for_plot = signed_summary_primary.rename(columns={"condition": "method"}).copy()
    signed_summary_for_plot["endpoint"] = "signed_separation"
    _plot_wsi_effect(
        ax,
        signed_for_plot,
        signed_summary_for_plot,
        "signed_separation",
        CONDITIONS,
        METHOD_LABEL,
        "method",
        SIGNED_LABEL,
    )
    fig.tight_layout()
    save_figure(fig, out_dir / "stain_separation_signed_deviation.pdf", tight_bbox=False)

    fig, ax = plt.subplots(figsize=PANEL_SIZE["e"])
    _plot_wsi_effect(
        ax,
        slide_primary,
        overall_primary,
        "separation_magnitude_recovery",
        METHODS,
        METHOD_LABEL,
        "method",
        ENDPOINT_LABELS["separation_magnitude_recovery"],
    )
    fig.tight_layout()
    save_figure(fig, out_dir / "stain_separation_magnitude_recovery.pdf", tight_bbox=False)

    # f and g: three facets with independent y scales (read within a facet), the
    # strata key below them (one line in f; in g a title line over the three
    # cohort entries).
    fig, axes = plt.subplots(1, 3, figsize=PANEL_SIZE["f"])
    key = _plot_quartiles(axes, quartile_summary)
    fig.tight_layout(rect=(0, KEY_SPACE, 1, 1), w_pad=0.6)
    fig.text(0.5, 0.035, key, ha="center", va="bottom", fontsize=KEY_FONTSIZE)
    save_figure(fig, out_dir / "stain_geometry_recovery_by_quartile.pdf", tight_bbox=False)

    fig, axes = plt.subplots(1, 3, figsize=PANEL_SIZE["g"])
    handles = _plot_cohorts(axes, slide_primary, cohort_summary)
    fig.tight_layout(rect=(0, KEY_SPACE, 1, 1), w_pad=0.6)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(COHORTS),
               frameon=False, fontsize=KEY_FONTSIZE, handletextpad=0.2, columnspacing=1.2,
               title="Left to right within each method:", title_fontsize=KEY_FONTSIZE,
               borderaxespad=0.15)
    save_figure(fig, out_dir / "stain_geometry_recovery_by_cohort.pdf", tight_bbox=False)


def run(workspace: Path, split_csv: Path, cohorts):
    test_cases = require_test_cases(split_csv)
    stain_dir = workspace / "output" / "analysis" / "stain_vectors"
    out_dir = workspace / "figure" / "stain_chemistry"
    manifest = load_eligibility_manifest(workspace)
    tables = _read_raw_tables(stain_dir, manifest, test_cases)
    recovery, signed = _build_roi_recovery(tables, manifest)

    slide_frames = [
        _slide_recovery(recovery, "eligible_stain_geometry_primary", "primary"),
        _slide_recovery(recovery, "eligible_stain_geometry_all_finite", "all_finite"),
    ]
    slide = pd.concat(slide_frames, ignore_index=True)
    overall_summary = _bootstrap_summary(slide, ["population", "method", "endpoint"])
    slide_primary = slide.loc[slide["population"].eq("primary")].copy()
    overall_primary = overall_summary.loc[overall_summary["population"].eq("primary")].copy()

    quartile_slide = _slide_recovery(
        recovery,
        "eligible_stain_geometry_primary",
        "primary",
        extra_groups=["severity_quartile"],
    )
    quartile_slide["severity_quartile"] = pd.Categorical(
        quartile_slide["severity_quartile"], categories=QUARTILES, ordered=True
    )
    quartile_summary = _bootstrap_summary(
        quartile_slide,
        ["population", "severity_quartile", "method", "endpoint"],
    )

    signed_slide = pd.concat(
        [
            _slide_signed(signed, "eligible_stain_geometry_primary", "primary"),
            _slide_signed(signed, "eligible_stain_geometry_all_finite", "all_finite"),
        ],
        ignore_index=True,
    )
    signed_summary = _bootstrap_summary(signed_slide, ["population", "condition"])
    signed_primary = signed_slide.loc[signed_slide["population"].eq("primary")].copy()
    signed_summary_primary = signed_summary.loc[signed_summary["population"].eq("primary")].copy()

    # Panel g is part of Figure 3, so it always covers every cohort.
    cohort_slide = slide_primary.loc[slide_primary["cohort"].isin(COHORTS)]
    cohort_summary = _bootstrap_summary(cohort_slide, ["cohort", "method", "endpoint"])

    table_map = {
        "stain_geometry_recovery_roi.csv": recovery,
        "stain_geometry_recovery_by_slide.csv": slide,
        "stain_geometry_recovery_overall_summary.csv": overall_summary,
        "stain_geometry_recovery_by_slide_and_quartile.csv": quartile_slide,
        "stain_geometry_recovery_quartile_summary.csv": quartile_summary,
        "stain_separation_signed_by_slide.csv": signed_slide,
        "stain_separation_signed_overall_summary.csv": signed_summary,
        "stain_geometry_recovery_cohort_summary.csv": cohort_summary,
    }
    for filename, frame in table_map.items():
        _atomic_publish_table(frame, stain_dir / filename)

    _make_figures(
        out_dir,
        slide_primary,
        overall_primary,
        signed_primary,
        signed_summary_primary,
        quartile_summary,
        cohort_summary,
    )
    print(
        json.dumps(
            {
                "primary_roi": int(
                    _metadata_frame(manifest)["eligible_stain_geometry_primary"].sum()
                ),
                "all_finite_roi": int(
                    _metadata_frame(manifest)["eligible_stain_geometry_all_finite"].sum()
                ),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
            indent=2,
        )
    )
