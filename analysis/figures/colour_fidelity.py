#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate colour-fidelity (Figure 2) paper panels.

This module draws panels b-e into figure/colour_fidelity/ on fixed canvases (see
PANEL_SIZE) so they tile without rescaling; panel a is drawn by
analysis/figures/qualitative_panel.py.
"""

from __future__ import annotations

from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.stats import gaussian_kde

from analysis.figures.common import (
    BOX_ROWS,
    METHODS_WITH_PRED,
    METHOD_COLORS,
    METHOD_LABEL,
    filter_test,
    require_test_cases,
    save_figure,
)
from analysis.roi_eligibility import (
    ROI_KEY,
    filter_eligible_rois,
    load_eligibility_manifest,
)


BOOTSTRAP_REPS = 2_000
SPLINE_BOOTSTRAP_REPS = 1_000
BOOTSTRAP_SEED = 20_260_715
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]
RECOVERY_DISPLAY_LIMITS = (-10.0, 3.0)
# Per-WSI medians beyond the display limits are drawn as triangles inside a thin band
# just outside the limits, where no in-range point can sit.
EDGE_BAND = 0.5


# Axes fraction just above the lower edge band, for legends placed at the bottom.
LEGEND_ABOVE_BAND = (EDGE_BAND + 0.3) / (RECOVERY_DISPLAY_LIMITS[1] - RECOVERY_DISPLAY_LIMITS[0] + 2 * EDGE_BAND)


def _set_recovery_ylim(ax) -> None:
    lower_limit, upper_limit = RECOVERY_DISPLAY_LIMITS
    ax.set_ylim(lower_limit - EDGE_BAND, upper_limit + EDGE_BAND)
    ax.set_yticks(np.arange(lower_limit, upper_limit + 0.01, 2.0))
    # faint separators mark both display limits, so the edge bands read as off-scale
    for limit in RECOVERY_DISPLAY_LIMITS:
        ax.axhline(limit, color="0.8", linewidth=0.5, zorder=1)
# Tail-sensitivity strata, written to delta_e_recovery_tail_*.csv and not drawn.
TAIL_SPECS = [
    ("All", None),
    ("Upper 25%", "global_upper_25pct"),
    ("Upper 20%", "global_upper_20pct"),
    ("Upper 10%", "global_upper_10pct"),
]


def _atomic_write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary, index=False, float_format="%.8f")
    temporary.replace(path)
    print(f"  -> {path.relative_to(path.parents[2])}")


def _cluster_draws(
    n_slides: int,
    seed: int = BOOTSTRAP_SEED,
    n_reps: int = BOOTSTRAP_REPS,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_slides, size=(n_reps, n_slides))


def load_colour_recovery(
    delta_e_dir: Path,
    test: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the exact common-key Delta-E data and construct positive recovery."""
    workspace = delta_e_dir.parents[2]
    manifest = load_eligibility_manifest(workspace)
    required_manifest = [
        *ROI_KEY,
        "cohort",
        "baseline_delta_e_mean",
        "severity_quartile",
        "global_upper_25pct",
        "global_upper_20pct",
        "global_upper_10pct",
        "eligible_core",
    ]
    missing_manifest = [c for c in required_manifest if c not in manifest.columns]
    if missing_manifest:
        raise ValueError(f"Eligibility manifest is missing {missing_manifest}")

    eligible = manifest.loc[
        manifest["eligible_core"].astype(bool)
        & manifest["case_id"].astype(str).isin(test),
        required_manifest[:-1],
    ].copy()
    eligible["case_id"] = eligible["case_id"].astype(str)
    for column in ["x_coord", "y_coord"]:
        eligible[column] = pd.to_numeric(eligible[column], errors="raise").astype(int)
    eligible = eligible.sort_values(ROI_KEY).reset_index(drop=True)
    expected_index = pd.MultiIndex.from_frame(eligible[ROI_KEY])
    if expected_index.has_duplicates:
        raise ValueError("eligible_core contains duplicate ROI keys")

    wide = eligible.copy()
    for method in BOX_ROWS:
        path = delta_e_dir / f"delta_e_{method}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        df = filter_test(df, test)
        df = filter_eligible_rois(df, workspace, endpoint="eligible_core")
        df["case_id"] = df["case_id"].astype(str)
        for column in ["x_coord", "y_coord"]:
            df[column] = pd.to_numeric(df[column], errors="raise").astype(int)
        if df.duplicated(ROI_KEY).any():
            raise ValueError(f"{path}: duplicate ROI keys")
        df["delta_e_mean"] = pd.to_numeric(df["delta_e_mean"], errors="coerce")
        valid = np.isfinite(df["delta_e_mean"])
        if "error" in df.columns:
            valid &= df["error"].fillna("").astype(str).str.strip().eq("")
        df = df.loc[valid, [*ROI_KEY, "delta_e_mean"]]
        actual_index = pd.MultiIndex.from_frame(df[ROI_KEY])
        missing = expected_index.difference(actual_index)
        extra = actual_index.difference(expected_index)
        if len(missing) or len(extra):
            raise ValueError(
                f"{path}: expected exact eligible_core keys; "
                f"missing={len(missing)}, extra={len(extra)}"
            )
        values = df.set_index(ROI_KEY)["delta_e_mean"].reindex(expected_index)
        if values.isna().any():
            raise ValueError(f"{path}: missing Delta-E after common-key reindex")
        wide[f"delta_e_{method}"] = values.to_numpy(dtype=float)

    mismatch = np.abs(
        wide["delta_e_original"].to_numpy(dtype=float)
        - wide["baseline_delta_e_mean"].to_numpy(dtype=float)
    )
    if mismatch.max(initial=0.0) > 1e-6:
        raise ValueError("Manifest baseline Delta-E differs from canonical original CSV")
    wide["baseline_delta_e"] = wide["delta_e_original"].astype(float)

    common_columns = [
        *ROI_KEY,
        "cohort",
        "severity_quartile",
        "global_upper_25pct",
        "global_upper_20pct",
        "global_upper_10pct",
        "baseline_delta_e",
    ]
    rows = []
    for method in METHODS_WITH_PRED:
        frame = wide[common_columns].copy()
        frame["method"] = method
        frame["method_delta_e"] = wide[f"delta_e_{method}"].to_numpy(dtype=float)
        frame["recovery_delta_e"] = (
            frame["baseline_delta_e"] - frame["method_delta_e"]
        )
        rows.append(frame)
    long = pd.concat(rows, ignore_index=True)
    return wide, long


def _restricted_cubic_basis(values: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Five-knot natural/restricted cubic-spline design matrix."""
    values = np.asarray(values, dtype=float)
    knots = np.asarray(knots, dtype=float)
    if len(knots) < 4 or not np.all(np.diff(knots) > 0):
        raise ValueError("Restricted cubic-spline knots must be strictly increasing")

    def positive_cube(knot: float) -> np.ndarray:
        return np.maximum(values - knot, 0.0) ** 3

    first, penultimate, last = knots[0], knots[-2], knots[-1]
    scale = (last - first) ** 2
    columns = [np.ones_like(values), values]
    for knot in knots[:-2]:
        nonlinear = (
            positive_cube(knot)
            - positive_cube(penultimate) * (last - knot) / (last - penultimate)
            + positive_cube(last) * (penultimate - knot) / (last - penultimate)
        ) / scale
        columns.append(nonlinear)
    return np.column_stack(columns)


def _weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    probability: float,
) -> float:
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[keep]
    weights = weights[keep]
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    cutoff = probability * cumulative[-1]
    return float(values[min(np.searchsorted(cumulative, cutoff), len(values) - 1)])


def _weighted_huber_spline_prediction(
    design: np.ndarray,
    outcome: np.ndarray,
    weights: np.ndarray,
    grid_design: np.ndarray,
) -> np.ndarray:
    """Equal-WSI Huber M-estimate, refitted for every cluster bootstrap."""
    keep = np.isfinite(outcome) & np.isfinite(weights) & (weights > 0)
    x = design[keep]
    y = outcome[keep]
    base_weight = weights[keep]

    def solve(current_weight: np.ndarray) -> np.ndarray:
        root_weight = np.sqrt(current_weight)
        return np.linalg.lstsq(
            x * root_weight[:, None],
            y * root_weight,
            rcond=None,
        )[0]

    beta = solve(base_weight)
    for _ in range(30):
        residual = y - x @ beta
        centre = _weighted_quantile(residual, base_weight, 0.5)
        mad = _weighted_quantile(np.abs(residual - centre), base_weight, 0.5)
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale < 1e-10:
            break
        cutoff = 1.345 * scale
        absolute = np.abs(residual)
        robust_weight = np.ones_like(absolute)
        outside = absolute > cutoff
        robust_weight[outside] = cutoff / absolute[outside]
        updated = solve(base_weight * robust_weight)
        if np.max(np.abs(updated - beta)) <= 1e-8 * (
            1.0 + np.max(np.abs(beta))
        ):
            beta = updated
            break
        beta = updated
    return grid_design @ beta


def _continuous_severity_summary(wide: pd.DataFrame) -> pd.DataFrame:
    """Fit the descriptive continuous severity model on the recovery scale.

    The absolute post-normalisation ΔE00 scale drawn in panel e is derived from
    this fit by the exact transform in ``_method_distance_from_recovery_summary``
    and is never refitted.
    """
    baseline = wide["baseline_delta_e"].to_numpy(dtype=float)
    centre = float(np.median(baseline))
    scale = float(np.quantile(baseline, 0.75) - np.quantile(baseline, 0.25))
    if scale <= 0:
        raise ValueError("Baseline Delta-E has no usable spread")
    z = (baseline - centre) / scale

    knot_probabilities = np.array([0.05, 0.275, 0.50, 0.725, 0.95])
    knots_delta_e = np.quantile(baseline, knot_probabilities)
    knots_z = (knots_delta_e - centre) / scale
    grid = np.linspace(
        float(np.quantile(baseline, 0.01)),
        float(np.quantile(baseline, 0.99)),
        120,
    )
    design = _restricted_cubic_basis(z, knots_z)
    grid_design = _restricted_cubic_basis((grid - centre) / scale, knots_z)

    slides = sorted(wide["case_id"].astype(str).unique())
    slide_codes = pd.Categorical(wide["case_id"], categories=slides).codes
    counts = np.bincount(slide_codes, minlength=len(slides))
    base_weights = 1.0 / counts[slide_codes]
    draws = _cluster_draws(
        len(slides),
        seed=BOOTSTRAP_SEED + 1,
        n_reps=SPLINE_BOOTSTRAP_REPS,
    )
    multiplicities = np.vstack(
        [np.bincount(draw, minlength=len(slides)) for draw in draws]
    )

    records = []
    for method in METHODS_WITH_PRED:
        response = baseline - wide[f"delta_e_{method}"].to_numpy(dtype=float)
        estimate = _weighted_huber_spline_prediction(
            design, response, base_weights, grid_design
        )
        bootstrap = np.empty((SPLINE_BOOTSTRAP_REPS, len(grid)), dtype=float)
        for i in range(SPLINE_BOOTSTRAP_REPS):
            weights = base_weights * multiplicities[i, slide_codes]
            bootstrap[i] = _weighted_huber_spline_prediction(
                design, response, weights, grid_design
            )
        if not np.isfinite(estimate).all() or not np.isfinite(bootstrap).all():
            raise ValueError(f"{method}: non-finite continuous severity estimate")
        lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
        estimate_column = "recovery_estimate"
        for x_value, point, low, high in zip(grid, estimate, lower, upper):
            records.append(
                {
                    "method": method,
                    "baseline_delta_e": x_value,
                    estimate_column: point,
                    "ci95_lower": low,
                    "ci95_upper": high,
                    "n_rois": len(wide),
                    "n_slides": len(slides),
                    "bootstrap_reps": SPLINE_BOOTSTRAP_REPS,
                    **{
                        f"knot_{j + 1}": value
                        for j, value in enumerate(knots_delta_e)
                    },
                }
            )
    return pd.DataFrame.from_records(records)


def _method_distance_from_recovery_summary(
    recovery: pd.DataFrame,
) -> pd.DataFrame:
    """Express the fitted recovery curve on the absolute method-distance scale.

    The spline design contains baseline Delta-E as an exact linear term. Huber
    regression is equivariant to adding that modelled term, so fitting
    ``method_distance = baseline - recovery`` with the same weights and
    bootstrap draws is exactly the following transformation. The interval
    bounds reverse because of the subtraction.
    """
    required = {
        "baseline_delta_e",
        "recovery_estimate",
        "ci95_lower",
        "ci95_upper",
    }
    missing = required.difference(recovery.columns)
    if missing:
        raise ValueError(f"Continuous recovery summary is missing {sorted(missing)}")

    absolute = recovery.drop(columns="recovery_estimate").copy()
    baseline = recovery["baseline_delta_e"].to_numpy(dtype=float)
    absolute.insert(
        2,
        "method_delta_e_estimate",
        baseline - recovery["recovery_estimate"].to_numpy(dtype=float),
    )
    absolute["ci95_lower"] = baseline - recovery["ci95_upper"].to_numpy(
        dtype=float
    )
    absolute["ci95_upper"] = baseline - recovery["ci95_lower"].to_numpy(
        dtype=float
    )
    numeric = absolute.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite absolute continuous Delta-E summary")
    if (
        absolute[["method_delta_e_estimate", "ci95_lower", "ci95_upper"]]
        .lt(0)
        .any()
        .any()
    ):
        raise ValueError("Absolute continuous Delta-E summary is negative")
    return absolute


def build_colour_recovery_analysis(
    delta_e_dir: Path,
    test: set[str],
) -> dict[str, pd.DataFrame]:
    """Create all numerical tables of the colour-fidelity analysis."""
    wide, long = load_colour_recovery(delta_e_dir, test)
    slides = sorted(wide["case_id"].astype(str).unique())
    draws = _cluster_draws(len(slides))

    baseline_by_slide = (
        wide.groupby(["case_id", "cohort"], as_index=False)
        .agg(
            n_rois=("baseline_delta_e", "size"),
            baseline_median=("baseline_delta_e", "median"),
            baseline_q25=("baseline_delta_e", lambda s: s.quantile(0.25)),
            baseline_q75=("baseline_delta_e", lambda s: s.quantile(0.75)),
        )
        .sort_values("baseline_median")
        .reset_index(drop=True)
    )
    quantile_specs = [
        ("min", 0.00),
        ("p01", 0.01),
        ("p05", 0.05),
        ("p10", 0.10),
        ("q25", 0.25),
        ("q50", 0.50),
        ("q75", 0.75),
        ("p80", 0.80),
        ("p90", 0.90),
        ("p95", 0.95),
        ("p99", 0.99),
        ("max", 1.00),
    ]
    baseline_quantiles = pd.DataFrame(
        [
            {
                "quantile": label,
                "probability": probability,
                "baseline_delta_e": wide["baseline_delta_e"].quantile(probability),
                "n_rois": len(wide),
                "n_slides": len(slides),
            }
            for label, probability in quantile_specs
        ]
    )

    recovery_by_slide = (
        long.groupby(["case_id", "cohort", "method"], as_index=False, sort=False)
        .agg(
            n_rois=("recovery_delta_e", "size"),
            recovery_mean=("recovery_delta_e", "mean"),
            recovery_median=("recovery_delta_e", "median"),
            recovery_q25=("recovery_delta_e", lambda s: s.quantile(0.25)),
            recovery_q75=("recovery_delta_e", lambda s: s.quantile(0.75)),
        )
    )
    pivot = recovery_by_slide.pivot(
        index="case_id", columns="method", values="recovery_median"
    ).reindex(index=slides, columns=METHODS_WITH_PRED)
    if pivot.isna().any().any():
        raise ValueError("Overall recovery is not available for every method and WSI")
    bootstrap_overall = np.median(pivot.to_numpy()[draws], axis=1)
    overall_rows = []
    for j, method in enumerate(METHODS_WITH_PRED):
        roi_values = long.loc[long["method"].eq(method), "recovery_delta_e"]
        lower, upper = np.quantile(bootstrap_overall[:, j], [0.025, 0.975])
        overall_rows.append(
            {
                "method": method,
                "wsi_median_recovery": float(pivot[method].median()),
                "ci95_lower": lower,
                "ci95_upper": upper,
                "pooled_roi_median": float(roi_values.median()),
                "pooled_roi_mean": float(roi_values.mean()),
                "n_rois": int(len(roi_values)),
                "n_slides": int(pivot[method].notna().sum()),
                "bootstrap_reps": BOOTSTRAP_REPS,
            }
        )
    recovery_overall = pd.DataFrame(overall_rows)

    recovery_by_slide_quartile = (
        long.groupby(
            ["severity_quartile", "case_id", "cohort", "method"],
            as_index=False,
            sort=False,
            observed=True,
        )
        .agg(
            n_rois=("recovery_delta_e", "size"),
            recovery_median=("recovery_delta_e", "median"),
        )
    )
    quartile_rows = []
    for quartile_index, quartile in enumerate(QUARTILES):
        contributing_slides = sorted(
            recovery_by_slide_quartile.loc[
                recovery_by_slide_quartile["severity_quartile"].eq(quartile),
                "case_id",
            ]
            .astype(str)
            .unique()
        )
        stratum_draws = _cluster_draws(
            len(contributing_slides),
            seed=BOOTSTRAP_SEED + 10 + quartile_index,
        )
        for method in METHODS_WITH_PRED:
            slide_values = (
                recovery_by_slide_quartile.loc[
                    recovery_by_slide_quartile["severity_quartile"].eq(quartile)
                    & recovery_by_slide_quartile["method"].eq(method)
                ]
                .set_index("case_id")["recovery_median"]
                .reindex(contributing_slides)
                .to_numpy(dtype=float)
            )
            if not np.isfinite(slide_values).all():
                raise ValueError(
                    f"{quartile}: method is missing a contributing WSI summary"
                )
            bootstrap = np.median(slide_values[stratum_draws], axis=1)
            lower, upper = np.quantile(bootstrap, [0.025, 0.975])
            subset = long.loc[
                long["severity_quartile"].eq(quartile)
                & long["method"].eq(method)
            ]
            quartile_rows.append(
                {
                    "severity_quartile": quartile,
                    "method": method,
                    "wsi_median_recovery": float(np.nanmedian(slide_values)),
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                    "n_rois": int(len(subset)),
                    "n_slides": int(np.isfinite(slide_values).sum()),
                    "bootstrap_reps": BOOTSTRAP_REPS,
                }
            )
    recovery_by_quartile = pd.DataFrame(quartile_rows)

    tail_slide_frames = []
    tail_summary_rows = []
    for stratum_index, (label, flag) in enumerate(TAIL_SPECS):
        subset = long if flag is None else long.loc[long[flag].astype(bool)]
        slide_frame = (
            subset.groupby(["case_id", "cohort", "method"], as_index=False, sort=False)
            .agg(
                n_rois=("recovery_delta_e", "size"),
                recovery_median=("recovery_delta_e", "median"),
            )
        )
        slide_frame.insert(0, "stratum", label)
        tail_slide_frames.append(slide_frame)
        contributing_slides = sorted(slide_frame["case_id"].astype(str).unique())
        stratum_draws = _cluster_draws(
            len(contributing_slides),
            seed=BOOTSTRAP_SEED + 20 + stratum_index,
        )
        for method in METHODS_WITH_PRED:
            slide_values = (
                slide_frame.loc[slide_frame["method"].eq(method)]
                .set_index("case_id")["recovery_median"]
                .reindex(contributing_slides)
                .to_numpy(dtype=float)
            )
            if not np.isfinite(slide_values).all():
                raise ValueError(
                    f"{label}: method is missing a contributing WSI summary"
                )
            bootstrap = np.median(slide_values[stratum_draws], axis=1)
            lower, upper = np.quantile(bootstrap, [0.025, 0.975])
            method_subset = subset.loc[subset["method"].eq(method)]
            tail_summary_rows.append(
                {
                    "stratum": label,
                    "method": method,
                    "wsi_median_recovery": float(np.nanmedian(slide_values)),
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                    "n_rois": int(len(method_subset)),
                    "n_slides": int(np.isfinite(slide_values).sum()),
                    "bootstrap_reps": BOOTSTRAP_REPS,
                }
            )
    recovery_tail_by_slide = pd.concat(tail_slide_frames, ignore_index=True)
    recovery_tail_summary = pd.DataFrame(tail_summary_rows)
    recovery_continuous = _continuous_severity_summary(wide)
    method_distance_continuous = _method_distance_from_recovery_summary(
        recovery_continuous
    )

    outputs = {
        "roi": long,
        "baseline_by_slide": baseline_by_slide,
        "baseline_quantiles": baseline_quantiles,
        "recovery_by_slide": recovery_by_slide,
        "recovery_overall": recovery_overall,
        "recovery_by_slide_quartile": recovery_by_slide_quartile,
        "recovery_by_quartile": recovery_by_quartile,
        "recovery_tail_by_slide": recovery_tail_by_slide,
        "recovery_tail_summary": recovery_tail_summary,
        "recovery_continuous": recovery_continuous,
        "method_distance_continuous": method_distance_continuous,
    }
    filenames = {
        "roi": "delta_e_recovery_roi.csv",
        "baseline_by_slide": "baseline_delta_e_by_slide.csv",
        "baseline_quantiles": "baseline_delta_e_quantiles.csv",
        "recovery_by_slide": "delta_e_recovery_by_slide.csv",
        "recovery_overall": "delta_e_recovery_overall_summary.csv",
        "recovery_by_slide_quartile": "delta_e_recovery_by_slide_and_quartile.csv",
        "recovery_by_quartile": "delta_e_recovery_quartile_summary.csv",
        "recovery_tail_by_slide": "delta_e_recovery_tail_by_slide.csv",
        "recovery_tail_summary": "delta_e_recovery_tail_sensitivity_summary.csv",
        "recovery_continuous": "delta_e_recovery_continuous_summary.csv",
        "method_distance_continuous": (
            "delta_e_after_normalisation_continuous_summary.csv"
        ),
    }
    for key, filename in filenames.items():
        _atomic_write_table(outputs[key], delta_e_dir / filename)
    return outputs


# Panels are drawn at printed size: every row is 170 mm wide, so every font size
# is the printed size (text >= 7 pt). Row 2 = b | c (half width each), rows 3 and
# 4 = d and e (full width). Saved with tight_bbox=False so the panels tile without
# rescaling; panel e, whose x label sits higher, is cropped below it to the bottom
# margin of b-d.
ROW_WIDTH = 170 / 25.4
PANEL_SIZE = {
    "b": (ROW_WIDTH / 2, 2.1),
    "c": (ROW_WIDTH / 2, 2.1),
    "d": (ROW_WIDTH, 2.1),
    "e": (ROW_WIDTH, 2.0),
}
SMALL_FONTSIZE = 7.5  # annotations, legends and keys
COUNT_ROW_PAD = 15.5  # pt below the axis: the n WSIs row under the quartile names (d)
BOTTOM_MARGIN = 0.14  # in, white below the lowest text of panels b-d


def fig_baseline_delta_e_distribution(
    analysis: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    wide = analysis["roi"].loc[
        analysis["roi"]["method"].eq(METHODS_WITH_PRED[0])
    ].copy()
    values = wide["baseline_delta_e"].to_numpy(dtype=float)
    slide_sizes = wide.groupby("case_id")["case_id"].transform("size").to_numpy()
    equal_wsi_weights = 1.0 / slide_sizes
    # Display range: a handful of extreme ROIs would otherwise squeeze the bulk into a
    # quarter of the axis; they stay in every statistic and are counted in a note at
    # the right edge.
    x_cap = min(float(values.max()), float(np.quantile(values, 0.995)) * 1.3)
    n_beyond = int((values > x_cap).sum())
    # Drawn from 0, like the histogram bins, so the curve tapers instead of starting
    # in mid-air at the smallest baseline.
    grid = np.linspace(0.0, x_cap, 300)
    balanced_density = gaussian_kde(values, weights=equal_wsi_weights)(grid)
    slide_medians = analysis["baseline_by_slide"]["baseline_median"].to_numpy()
    quantiles = (
        analysis["baseline_quantiles"]
        .set_index("quantile")["baseline_delta_e"]
        .to_dict()
    )

    fig, ax = plt.subplots(figsize=PANEL_SIZE["b"])
    inside = values[values <= x_cap]
    bin_width = x_cap / 42
    histogram_density, _, _ = ax.hist(
        inside,
        bins=np.linspace(0.0, x_cap, 43),
        weights=np.full(len(inside), 1.0 / (len(values) * bin_width)),  # density over all ROIs
        color=METHOD_COLORS["original"],
        alpha=0.22,
        edgecolor="white",
        linewidth=0.35,
        label=f"ROIs (n = {len(values):,})",
    )
    ax.plot(
        grid,
        balanced_density,
        color="black",
        linewidth=1.0,
        linestyle="--",
        label="WSI-weighted density",
    )
    peak = max(float(histogram_density.max()), float(balanced_density.max()))
    ymax = peak * 1.22
    # Labels staggered away from their lines: the quartiles sit close together.
    for label, linestyle, ha, dx in [("q25", ":", "right", -0.08), ("q50", "-", "center", 0.0),
                                     ("q75", ":", "left", 0.08)]:
        ax.axvline(
            quantiles[label],
            color="0.35",
            linewidth=0.7,
            linestyle=linestyle,
        )
        ax.text(
            quantiles[label] + dx,
            peak * 1.03,  # just above the tallest bar, below the per-WSI rug
            label.upper(),
            ha=ha,
            va="bottom",
            fontsize=SMALL_FONTSIZE,
            color="0.25",
            # white box so the solid median line does not strike through "Q50"
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
        )
    ax.vlines(
        slide_medians,
        ymax * 0.965,
        ymax,
        color="0.2",
        linewidth=0.5,
        alpha=0.8,
    )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="0.2", linewidth=1.0))
    labels.append(f"Per-WSI medians ({len(slide_medians)})")
    # below the per-WSI rug, which occupies the top 3.5% of the axis
    ax.legend(handles, labels, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.95), fontsize=SMALL_FONTSIZE)
    ax.set_xlabel("Baseline ΔE00: Original vs paired reference", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_xlim(0, x_cap * 1.02)
    ax.set_ylim(0, ymax)
    if n_beyond:
        # two lines in the empty right tail, below the key
        ax.text(0.995, 0.45, f"{n_beyond} ROIs > {x_cap:.1f} not drawn\n(max {values.max():.1f})",
                transform=ax.transAxes, ha="right", va="top", fontsize=SMALL_FONTSIZE, color="0.35")
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    fig.tight_layout()
    save_figure(fig, out_dir / "baseline_delta_e_distribution.pdf", tight_bbox=False)


def _scatter_wsi_recovery(
    ax,
    position: float,
    values: np.ndarray,
    color,
    rng: np.random.Generator,
) -> np.ndarray:
    """Plot WSI medians; observations outside the shared display range are drawn as
    triangles at the edge they cross (down below the floor, up above the ceiling).
    Returns [n_below, n_above]."""
    values = np.asarray(values, dtype=float)
    jitter = rng.uniform(-0.14, 0.14, size=len(values))
    lower_limit, upper_limit = RECOVERY_DISPLAY_LIMITS
    visible = (values >= lower_limit) & (values <= upper_limit)
    ax.scatter(
        position + jitter[visible],
        values[visible],
        s=7,
        color=color,
        alpha=0.48,
        linewidths=0,
        zorder=2,
    )
    counts = np.zeros(2, dtype=int)
    for k, (mask, y, marker) in enumerate([
        (values < lower_limit, lower_limit - EDGE_BAND / 2, "v"),
        (values > upper_limit, upper_limit + EDGE_BAND / 2, "^"),
    ]):
        if mask.any():
            ax.scatter(
                position + jitter[mask],
                np.full(int(mask.sum()), y),
                marker=marker,
                s=10,
                facecolor=color,
                edgecolor="black",
                linewidth=0.35,
                alpha=0.70,
                zorder=3,
            )
            counts[k] = int(mask.sum())
    return counts


def _clip_legend_handles(counts: np.ndarray) -> list:
    """Legend keys for the edge triangles actually drawn."""
    handles = []
    for n, marker, label in [
        (counts[0], "v", f"WSI median < {RECOVERY_DISPLAY_LIMITS[0]:g}"),
        (counts[1], "^", f"WSI median > +{RECOVERY_DISPLAY_LIMITS[1]:g}"),
    ]:
        if n:
            handles.append(Line2D([0], [0], marker=marker, color="none", markerfacecolor="0.65",
                                  markeredgecolor="black", markeredgewidth=0.35, markersize=3.5,
                                  label=label))
    return handles


def fig_delta_e_recovery_overall(
    analysis: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    by_slide = analysis["recovery_by_slide"]
    summary = analysis["recovery_overall"].set_index("method")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    positions = np.arange(len(METHODS_WITH_PRED), dtype=float)

    fig, ax = plt.subplots(figsize=PANEL_SIZE["c"])
    n_clipped = np.zeros(2, dtype=int)
    for position, method in zip(positions, METHODS_WITH_PRED):
        values = by_slide.loc[
            by_slide["method"].eq(method), "recovery_median"
        ].to_numpy(dtype=float)
        n_clipped += _scatter_wsi_recovery(
            ax,
            position,
            values,
            METHOD_COLORS[method],
            rng,
        )
        point = float(summary.at[method, "wsi_median_recovery"])
        lower = float(summary.at[method, "ci95_lower"])
        upper = float(summary.at[method, "ci95_upper"])
        ax.vlines(position, lower, upper, color="black", linewidth=1.0, zorder=4)
        ax.hlines([lower, upper], position - 0.07, position + 0.07, color="black", linewidth=0.8, zorder=4)
        ax.scatter(
            position,
            point,
            marker="D",
            s=18,
            facecolor=METHOD_COLORS[method],
            edgecolor="black",
            linewidth=0.55,
            zorder=5,
        )
    ax.axhline(0, color="0.25", linewidth=0.7, linestyle="--")
    ax.set_xticks(positions)
    ax.set_xticklabels([METHOD_LABEL[m] for m in METHODS_WITH_PRED], fontweight="bold",
                       rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("ΔE00 recovery vs Original\n(positive = closer)", fontweight="bold")
    _set_recovery_ylim(ax)
    ax.set_xlim(-0.5, len(positions) - 0.5)
    if n_clipped.any():
        ax.legend(
            handles=_clip_legend_handles(n_clipped),
            frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
            loc="lower right",
            bbox_to_anchor=(1.0, LEGEND_ABOVE_BAND),
            fontsize=SMALL_FONTSIZE,
            handletextpad=0.3,
        )
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    fig.tight_layout()
    save_figure(fig, out_dir / "delta_e_recovery_overall.pdf", tight_bbox=False)

def fig_delta_e_after_normalisation_by_baseline(
    analysis: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    continuous = analysis["method_distance_continuous"]
    quantiles = (
        analysis["baseline_quantiles"]
        .set_index("quantile")["baseline_delta_e"]
        .to_dict()
    )
    bounds = np.concatenate(
        [
            continuous["ci95_lower"].to_numpy(dtype=float),
            continuous["ci95_upper"].to_numpy(dtype=float),
        ]
    )
    y_min, y_max = float(bounds.min()), float(bounds.max())
    padding = max(0.5, 0.06 * (y_max - y_min))

    fig, axes = plt.subplots(
        1,
        len(METHODS_WITH_PRED),
        figsize=PANEL_SIZE["e"],
        sharex=True,
        sharey=True,
    )
    for ax, method in zip(axes, METHODS_WITH_PRED):
        ax.set_xticks(_facet_ticks(float(continuous["baseline_delta_e"].min()),
                                   float(continuous["baseline_delta_e"].max())))
        # explicit ticks: on the 170 mm row auto ticks collide at facet edges
        frame = continuous.loc[continuous["method"].eq(method)].sort_values(
            "baseline_delta_e"
        )
        x = frame["baseline_delta_e"].to_numpy(dtype=float)
        ax.fill_between(
            x,
            frame["ci95_lower"].to_numpy(dtype=float),
            frame["ci95_upper"].to_numpy(dtype=float),
            color=METHOD_COLORS[method],
            alpha=0.18,
            linewidth=0,
        )
        ax.plot(
            x,
            frame["method_delta_e_estimate"].to_numpy(dtype=float),
            color=METHOD_COLORS[method],
            linewidth=1.1,
        )
        ax.plot(
            [float(x.min()), float(x.max())],
            [float(x.min()), float(x.max())],
            color="0.25",
            linewidth=0.7,
            linestyle="--",
        )
        for label in ["q25", "q50", "q75"]:
            ax.axvline(
                quantiles[label],
                color="0.75",
                linewidth=0.6,
                linestyle=":" if label != "q50" else "-",
            )
        ax.text(
            0.05,
            0.95,
            METHOD_LABEL[method],
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=METHOD_COLORS[method],
            fontsize=SMALL_FONTSIZE,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
        )
        ax.set_xlim(float(x.min()), float(x.max()))
        ax.set_ylim(y_min - padding, y_max + padding)
        ax.xaxis.grid(False)
        ax.yaxis.grid(True)
    axes[0].legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="0.25",
                linewidth=0.7,
                linestyle="--",
                label="Same as Original",
            )
        ],
        frameon=False,
        loc="lower right",
        fontsize=SMALL_FONTSIZE,
        handlelength=1.6,
        handletextpad=0.35,
    )
    axes[0].set_ylabel("Post-normalisation ΔE00\n(method vs reference)", fontweight="bold")
    fig.supxlabel("Baseline ΔE00: Original vs paired reference", fontsize=9, fontweight="bold",
                  y=BOTTOM_MARGIN / PANEL_SIZE["e"][1], va="bottom")
    fig.tight_layout(w_pad=0.5)
    bottom = max(0.0, fig.get_tightbbox(fig.canvas.get_renderer()).y0 - BOTTOM_MARGIN)
    save_figure(fig, out_dir / "delta_e_after_normalisation_by_baseline.pdf", tight_bbox=False,
                bbox=Bbox.from_extents(0, bottom, *fig.get_size_inches()))

def fig_delta_e_recovery_by_quartile(
    analysis: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    by_slide = analysis["recovery_by_slide_quartile"]
    summary = analysis["recovery_by_quartile"]
    counts = []
    for quartile in QUARTILES:
        n_slides = int(
            summary.loc[
                summary["severity_quartile"].eq(quartile)
                & summary["method"].eq(METHODS_WITH_PRED[0]),
                "n_slides",
            ].iloc[0]
        )
        counts.append(str(n_slides))

    rng = np.random.default_rng(BOOTSTRAP_SEED + 2)
    positions = np.arange(len(QUARTILES), dtype=float)
    fig, axes = plt.subplots(
        1,
        len(METHODS_WITH_PRED),
        figsize=PANEL_SIZE["d"],
        sharex=True,
        sharey=True,
    )
    n_clipped = np.zeros(2, dtype=int)
    for ax, method in zip(axes, METHODS_WITH_PRED):
        ax.axvspan(2.5, 3.5, color="0.94", zorder=0)
        method_summary = summary.loc[summary["method"].eq(method)].set_index(
            "severity_quartile"
        )
        for position, quartile in zip(positions, QUARTILES):
            values = by_slide.loc[
                by_slide["method"].eq(method)
                & by_slide["severity_quartile"].eq(quartile),
                "recovery_median",
            ].to_numpy(dtype=float)
            n_clipped += _scatter_wsi_recovery(
                ax,
                position,
                values,
                METHOD_COLORS[method],
                rng,
            )
            point = float(method_summary.at[quartile, "wsi_median_recovery"])
            lower = float(method_summary.at[quartile, "ci95_lower"])
            upper = float(method_summary.at[quartile, "ci95_upper"])
            ax.vlines(position, lower, upper, color="black", linewidth=1.0, zorder=4)
            ax.hlines(
                [lower, upper],
                position - 0.07,
                position + 0.07,
                color="black",
                linewidth=0.8,
                zorder=4,
            )
            ax.scatter(
                position,
                point,
                marker="D",
                s=16,
                facecolor=METHOD_COLORS[method],
                edgecolor="black",
                linewidth=0.55,
                zorder=5,
            )
        ax.axhline(0, color="0.25", linewidth=0.7, linestyle="--")
        ax.text(
            0.05,
            0.95,
            METHOD_LABEL[method],
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=METHOD_COLORS[method],
            fontsize=SMALL_FONTSIZE,
            fontweight="bold",
        )
        # quartile names (bold), with the n WSIs as a regular second row: minor
        # tick labels at the same positions, padded below the major ones
        ax.set_xticks(positions)
        ax.set_xticklabels(QUARTILES, fontsize=SMALL_FONTSIZE, fontweight="bold")
        ax.xaxis.remove_overlapping_locs = False
        ax.set_xticks(positions, minor=True)
        ax.set_xticklabels(counts, minor=True, fontsize=SMALL_FONTSIZE)
        ax.tick_params(axis="x", which="minor", length=0, pad=COUNT_ROW_PAD)
        ax.set_xlim(-0.5, len(QUARTILES) - 0.5)
        _set_recovery_ylim(ax)
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
    axes[0].set_ylabel("ΔE00 recovery vs Original\n(positive = closer)", fontweight="bold")
    if n_clipped.any():
        axes[-1].legend(
            handles=_clip_legend_handles(n_clipped),
            frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
            loc="lower right",
            bbox_to_anchor=(1.0, LEGEND_ABOVE_BAND),
            fontsize=SMALL_FONTSIZE,
            handletextpad=0.3,
        )
    fig.supxlabel("Baseline ΔE00 quartile", fontsize=9, fontweight="bold",
                  y=BOTTOM_MARGIN / PANEL_SIZE["d"][1], va="bottom")
    fig.tight_layout(w_pad=0.15)
    fig.subplots_adjust(wspace=0.05)  # facets share y: keep them close
    # row header for the counts, right-aligned at the first facet's left edge
    renderer = fig.canvas.get_renderer()
    count_box = axes[0].xaxis.get_minorticklabels()[0].get_window_extent(renderer)
    left = axes[0].get_window_extent(renderer).x0
    width, height = fig.canvas.get_width_height()
    fig.text((left - 2) / width, (count_box.y0 + count_box.y1) / 2 / height, "WSIs (N)",
             ha="right", va="center", fontsize=SMALL_FONTSIZE)
    save_figure(fig, out_dir / "delta_e_recovery_by_quartile.pdf", tight_bbox=False)

def _facet_ticks(lo: float, hi: float) -> list[float]:
    """Three or more round ticks inside [lo, hi]: the largest step in (5, 4, 2) that
    still fits three; failing that, the midpoint and hi."""
    for step in (5.0, 4.0, 2.0):
        ticks = [t for t in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step) if t > lo]
        if len(ticks) >= 3:
            return ticks
    return list(np.linspace(lo, hi, 3)[1:])


def run(workspace: Path, split_csv: Path, cohorts):
    test = require_test_cases(split_csv)
    # Tissue-masked ΔE00 with the residual Original->desres shift compensated and a
    # sigma-2 low-pass (analysis/delta_e_batch.py).
    delta_e_dir = workspace / "output" / "analysis" / "delta_e_registered"
    out_dir = workspace / "figure" / "colour_fidelity"

    print("\n=== colour_fidelity headline analysis ===")
    analysis = build_colour_recovery_analysis(delta_e_dir, test)
    fig_baseline_delta_e_distribution(analysis, out_dir)
    fig_delta_e_recovery_overall(analysis, out_dir)
    fig_delta_e_recovery_by_quartile(analysis, out_dir)
    fig_delta_e_after_normalisation_by_baseline(analysis, out_dir)
