#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate multi-foundation-model representation (Figure 5) paper panels.

Source tables come from ``analysis/foundation_model_recovery.py``. Five
tile-level encoders (UNI-v2, Virchow, CONCH-v1.5, Phikon-v2 and an ImageNet
ResNet50 baseline) each embed all seven conditions of the same hold-out ROIs
(the ``eligible_core`` manifest).

Estimand. Cosine distance to the ROI's own paired destained-restained reference,
inside each encoder's own space. The primary quantity is the paired log distance
ratio R = log2(d(Original) / d(Method)), so positive means the normalised ROI is
closer to its paired reference than the faded Original is, matching Figures 2-4.
R = -1 means the distance doubled. The log ratio expresses proportional
distance recovery on a dimensionless scale across encoders, while the raw
difference is kept as a within-encoder sensitivity table.

Estimators (``foundation_model_recovery.py``). R (Figure 5a and d,
Supplementary Figure 2b) is an equal-WSI mean (mean of per-WSI means) with a
2,000x WSI-cluster bootstrap. Figure 5b divides the
equal-WSI mean distance by the unrelated-ROI null, and its interval re-estimates
that null in every replicate; Figure 5c is a ratio of ROI-pooled sums,
bias-corrected, with a basic bootstrap interval. In Supplementary Figure 2a the
bars are the equal-WSI means of the Original's distance within each cohort and
the dashed lines the unrelated-ROI null.

Layout. Figure 5 and Supplementary Figure 2 are drawn at printed size: every row
is 170 mm wide, so every font size is the printed size (text >= 7 pt: axis titles
9 pt and tick labels 8 pt from the paper style, so a subscript, drawn at 70%,
stays above 6 pt; legends, keys and facet names 7.5 pt; axis titles and method,
encoder and facet names bold). Figure 5 rows: a; b | c (half the row each); d.
Supplementary Figure 2 rows: a; b. Panels are saved on fixed canvases (no tight
bounding box), so they tile without rescaling. No estimate or CI is printed in a
panel; the values are in the source tables.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from analysis.figures.common import (
    METHODS_WITH_PRED,
    METHOD_COLORS,
    METHOD_LABEL,
    save_figure,
)
from analysis.foundation_model_recovery import (
    BASELINE,
    BOOTSTRAP_SEED,
    CONDITIONS,
    ENCODER_LABEL,
    ENCODERS,
    QUARTILES,
    load_population,
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
ROW_WIDTH = 170 / 25.4
PANEL_SIZE = {
    "a": (ROW_WIDTH, 2.3),      # headline recovery, one facet per encoder
    "b": (ROW_WIDTH / 2, 2.3),  # distance relative to the unrelated-ROI null
    "c": (ROW_WIDTH / 2, 2.3),  # common-offset share of the displacement
    "d": (ROW_WIDTH, 2.5),      # recovery by colour-difference quartile, one facet per encoder
}
assert abs(PANEL_SIZE["b"][0] + PANEL_SIZE["c"][0] - ROW_WIDTH) < 1e-9
assert PANEL_SIZE["a"][0] == PANEL_SIZE["d"][0] == ROW_WIDTH
SUPP_PANEL_SIZE = {
    "a": (ROW_WIDTH, 2.3),  # the Original's distance to its reference, by encoder and cohort
    "b": (ROW_WIDTH, 2.5),  # recovery by cohort, one facet per encoder
}
SMALL_FONTSIZE = 7.5   # legends, keys and facet (encoder) names
KEY_SPACE = 0.11       # figure fraction kept free for the strata key below Figure 5d and Supp 2b
SUPP_A_KEY_SPACE = 0.13  # the same below Supplementary Figure 2a, a shorter canvas
# The facets of the five-facet rows (Figure 5a and d, Supp 2b) share their y axis,
# so they are packed close, as in Figure 4d, to give each method group more room.
FACET_WSPACE = 0.06
# At 30° the five method names under one of those facets collide, so those rows
# rotate them 45°; the encoder names of Figure 5b and c keep 30°, and those of
# Supplementary Figure 2a, a full row, are horizontal.
FACET_LABEL_ROTATION = 45
# Strata nested inside a method group, as in Figures 3f and 3g, spaced wider and
# drawn smaller than there because a facet here is about half as wide.
QUARTILE_STEP = 0.23   # x spacing of Q1-Q4 inside a method group (Figure 5d)
COHORT_STEP = 0.29     # x spacing of the three cohorts inside a method group (Supp 2b)
ENCODER_COHORT_STEP = 0.27  # x spacing of the three cohorts inside an encoder group (Supp 2a)
NESTED_SIZE = 12       # marker size of a nested estimate (Figure 5d, Supp 2b)
CONDITION_STEP = 0.15  # x spacing of the six conditions inside an encoder group (Figure 5b, c)
POINT_SIZE = 7         # per-WSI points, as in Figures 2-4
DIAMOND = {"size": 18, "lw": 1.0, "cap_lw": 0.8, "edge_lw": 0.55}  # estimate and 95% CI, as in Figures 3 and 4
COHORTS = ["cohort1", "cohort2", "cohort3"]
COHORT_NAME = {  # as in Figure 3g and Supplementary Figure 1
    "cohort1": "Cohort 1 (internal)",
    "cohort2": "Cohort 2 (external)",
    "cohort3": "Cohort 3 (external)",
}
COHORT_MARKERS = {"cohort1": "o", "cohort2": "s", "cohort3": "^"}  # as in Figure 3g
RECOVERY_LABEL = "Recovery $\\mathbfit{R}$ vs Original\n(log$_{\\mathbf{2}}$ ratio; + = closer)"
DISTANCE_LABEL = "Original–reference\ncosine distance $\\mathbfit{d}$"
NULL_STYLE = {"color": "0.35", "linewidth": 1.1, "linestyle": (0, (3, 1.6))}  # unrelated-ROI null


# ---------------------------------------------------------------------------
# Shared plotting helpers (the grammar of Figures 3 and 4)
# ---------------------------------------------------------------------------
def _scatter_wsi(ax, position, values, color, rng, marker="o", size=POINT_SIZE, spread=0.14):
    values = np.asarray(values, dtype=float)
    jitter = rng.uniform(-spread, spread, size=len(values))
    ax.scatter(position + jitter, values, s=size, marker=marker, color=color, alpha=0.48,
               linewidths=0, zorder=2)


def _point_ci(ax, position, point, lower, upper, color, marker="D", cap=0.07,
              size=DIAMOND["size"]):
    """Black capped 95% CI and the estimate, filled in the method colour."""
    ax.vlines(position, lower, upper, color="black", linewidth=DIAMOND["lw"], zorder=4)
    ax.hlines([lower, upper], position - cap, position + cap, color="black",
              linewidth=DIAMOND["cap_lw"], zorder=4)
    ax.scatter(position, point, marker=marker, s=size, facecolor=color,
               edgecolor="black", linewidth=DIAMOND["edge_lw"], zorder=5)


def _autoscale(values, floor_pad=0.02):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    lo, hi = float(values.min()), float(values.max())
    pad = max(floor_pad, 0.08 * (hi - lo))
    return lo - pad, hi + pad


def _category_axis(ax, labels, rotation: int = 30) -> None:
    """Bold category names, rotated where they do not fit horizontally (under a
    facet, or in half of 170 mm); horizontal names are centred on their ticks."""
    ax.set_xticks(np.arange(len(labels), dtype=float))
    if rotation:
        ax.set_xticklabels(labels, fontweight="bold", rotation=rotation, ha="right",
                           rotation_mode="anchor")
    else:
        ax.set_xticklabels(labels, fontweight="bold")
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)


def _method_axis(ax) -> None:
    """Method names under a facet of the five-facet rows."""
    _category_axis(ax, [METHOD_LABEL[m] for m in METHODS_WITH_PRED], FACET_LABEL_ROTATION)


def _integer_yticks(ax, y_lo: float, y_hi: float) -> np.ndarray:
    """A tick at every whole R, so Figure 5a's left axis lines up with its
    fold-change axis."""
    ticks = np.arange(np.ceil(y_lo), np.floor(y_hi) + 1.0)
    ax.set_yticks(ticks)
    return ticks


def _encoder_axis(ax, rotation: int = 30) -> None:
    _category_axis(ax, [ENCODER_LABEL[e] for e in ENCODERS], rotation)


def _facet_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=SMALL_FONTSIZE, fontweight="bold", pad=3)


def _distance_log_axis(ax) -> None:
    """Log axis of the Original's cosine distance, one axis for all five encoders
    whatever their distance scale. The floor sits below the lowest per-WSI mean, with
    room for the key above it."""
    ax.set_yscale("log")
    ax.set_ylim(0.002, 1.0)
    ax.set_yticks([0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    ax.set_yticklabels(["0.003", "0.01", "0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()


def _condition_grid(ax, table, value, lower, upper) -> None:
    """Figure 5b and c: encoders on x; inside each encoder group the six
    conditions sit left to right (the Original, then the five methods), each a
    circle with its 95% CI. The Original, each encoder's starting point, is an
    open circle."""
    offsets = (np.arange(len(CONDITIONS)) - (len(CONDITIONS) - 1) / 2) * CONDITION_STEP
    positions = np.arange(len(ENCODERS), dtype=float)
    indexed = table.set_index(["encoder", "condition"])
    for offset, condition in zip(offsets, CONDITIONS):
        point = np.array([indexed.at[(e, condition), value] for e in ENCODERS], dtype=float)
        lo = np.array([indexed.at[(e, condition), lower] for e in ENCODERS], dtype=float)
        hi = np.array([indexed.at[(e, condition), upper] for e in ENCODERS], dtype=float)
        ax.errorbar(positions + offset, point, yerr=np.vstack([point - lo, hi - point]),
                    fmt="none", ecolor="0.35", elinewidth=0.7, capsize=1.2, capthick=0.6,
                    zorder=2)
        original = condition == BASELINE
        ax.scatter(positions + offset, point, marker="o", s=14,
                   facecolor="white" if original else METHOD_COLORS[condition],
                   edgecolor=METHOD_COLORS[condition] if original else "black",
                   linewidth=1.0 if original else 0.45, zorder=3)
    _encoder_axis(ax)


def _condition_handles() -> list:
    """Key of Figure 5b and c, drawn in c: the open Original circle, then the
    five methods."""
    handles = []
    for condition in CONDITIONS:
        original = condition == BASELINE
        handles.append(Line2D(
            [0], [0], marker="o", linestyle="none", markersize=4.2,
            markerfacecolor="white" if original else METHOD_COLORS[condition],
            markeredgecolor=METHOD_COLORS[condition] if original else "black",
            markeredgewidth=1.0 if original else 0.45, label=METHOD_LABEL[condition],
        ))
    return handles


def _cohort_handles(table) -> list:
    """Cohort key, by shape: name, WSIs and ROIs."""
    handles = []
    for cohort in COHORTS:
        row = table.loc[table["cohort"].eq(cohort)].iloc[0]
        handles.append(Line2D(
            [], [], linestyle="none", marker=COHORT_MARKERS[cohort], markersize=4.5,
            markerfacecolor="0.6", markeredgecolor="black", markeredgewidth=0.55,
            label=f"{COHORT_NAME[cohort]}: {int(row['n_slides'])} WSIs, {int(row['n_rois']):,} ROIs",
        ))
    return handles


def _cohort_key(fig, handles, title: str) -> None:
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=len(handles), frameon=False, fontsize=SMALL_FONTSIZE, handletextpad=0.2,
               columnspacing=1.2, title=title, title_fontsize=SMALL_FONTSIZE,
               borderaxespad=0.15)


# ---------------------------------------------------------------------------
# Figure 5 panels
# ---------------------------------------------------------------------------
def fig_recovery_overall(analysis, out_dir: Path) -> None:
    """5a: paired log-distance-ratio recovery, one facet per encoder (headline).

    Per-WSI means behind the equal-WSI mean (diamond) and its 95% CI. The
    right-hand axis reads R as the fold change of the distance (2^-R).
    """
    by_slide = analysis["recovery_by_slide"]
    summary = analysis["recovery_overall"].set_index(["encoder", "method"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    positions = np.arange(len(METHODS_WITH_PRED), dtype=float)
    y_lo, y_hi = _autoscale(np.concatenate([
        by_slide["estimate"].to_numpy(dtype=float),
        summary["wsi_ci_lower"].to_numpy(dtype=float),
        summary["wsi_ci_upper"].to_numpy(dtype=float),
        np.array([0.0]),
    ]))

    fig, axes = plt.subplots(1, len(ENCODERS), figsize=PANEL_SIZE["a"],
                             sharex=True, sharey=True)
    for ax, encoder in zip(axes, ENCODERS):
        block = by_slide.loc[by_slide["encoder"].eq(encoder)]
        for position, method in zip(positions, METHODS_WITH_PRED):
            values = block.loc[block["method"].eq(method), "estimate"].to_numpy(dtype=float)
            _scatter_wsi(ax, position, values, METHOD_COLORS[method], rng)
            _point_ci(ax, position,
                      float(summary.at[(encoder, method), "wsi_mean"]),
                      float(summary.at[(encoder, method), "wsi_ci_lower"]),
                      float(summary.at[(encoder, method), "wsi_ci_upper"]),
                      METHOD_COLORS[method])
        ax.axhline(0, color="0.35", linewidth=0.7, linestyle="--")
        _facet_title(ax, ENCODER_LABEL[encoder])
        _method_axis(ax)
        ax.set_ylim(y_lo, y_hi)
    axes[0].set_ylabel(RECOVERY_LABEL, fontweight="bold")
    ticks = _integer_yticks(axes[0], y_lo, y_hi)
    # Right-hand fold-change scale at every whole R: R = -1 is twice as far from
    # the reference as the Original, -2 four times, +1 half as far.
    twin = axes[-1].twinx()
    twin.set_ylim(y_lo, y_hi)
    twin.set_yticks(ticks)
    twin.set_yticklabels([f"{2.0 ** (-t):g}×" for t in ticks])
    twin.set_ylabel("Distance vs Original", fontweight="bold")
    twin.spines["right"].set_visible(True)
    twin.grid(False)
    fig.tight_layout(w_pad=0.3)
    fig.subplots_adjust(wspace=FACET_WSPACE)
    save_figure(fig, out_dir / "fm_recovery_overall.pdf", tight_bbox=False)


def fig_null_ratio(analysis, out_dir: Path) -> None:
    """5b: distance to the paired reference as a multiple of the unrelated-ROI null.

    1.0 (dashed) means a condition sits as far from its own paired reference as
    the references of ROIs from different WSIs sit from each other. The interval
    re-estimates the null in every bootstrap replicate. The key is in c.
    """
    table = analysis["null_ratio"]
    fig, ax = plt.subplots(figsize=PANEL_SIZE["b"])
    _condition_grid(ax, table, "wsi_mean", "wsi_ci_lower", "wsi_ci_upper")
    ax.axhline(1.0, color="0.35", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_ylabel("Distance to reference\n(unrelated ROIs = 1)", fontweight="bold")
    ax.set_ylim(0, float(table["wsi_ci_upper"].max()) * 1.06)
    fig.tight_layout()
    save_figure(fig, out_dir / "fm_null_ratio.pdf", tight_bbox=False)


def fig_displacement_decomposition(analysis, out_dir: Path) -> None:
    """5c: share of the squared displacement carried by the common offset.

    The squared length of the mean displacement from the reference as a share of
    the mean squared displacement (bias-corrected, basic bootstrap interval).
    100% (dashed) would be a pure domain shift that one offset could undo; the
    lower the share, the more ROI-specific the displacement. The key, in three
    columns above the points, serves b and c.
    """
    table = analysis["displacement_decomposition"].copy()
    for column in ["systematic_fraction", "systematic_ci_lower", "systematic_ci_upper"]:
        table[column] = table[column] * 100.0

    fig, ax = plt.subplots(figsize=PANEL_SIZE["c"])
    _condition_grid(ax, table, "systematic_fraction",
                    "systematic_ci_lower", "systematic_ci_upper")
    ax.axhline(100, color="0.35", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_ylabel("Common-offset share of\nsquared displacement (%)", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.legend(handles=_condition_handles(), frameon=False, loc="upper left", ncol=3,
              fontsize=SMALL_FONTSIZE, handletextpad=0.1, labelspacing=0.25,
              columnspacing=0.8, borderaxespad=0.4, borderpad=0.2)
    fig.tight_layout()
    save_figure(fig, out_dir / "fm_displacement_decomposition.pdf", tight_bbox=False)


def fig_recovery_by_quartile(analysis, out_dir: Path) -> None:
    """5d: recovery across the colour-difference quartiles, one facet per encoder.

    Inside each method group the four quartile estimates sit left to right
    (Q1 -> Q4), as in Figure 3f. Quartiles are separate estimates on partly
    different WSI sets, so nothing joins them, and 20 estimates per facet leave no
    room for per-WSI points. The key below gives each quartile's WSIs.
    """
    table = analysis["recovery_by_quartile"]
    summary = table.set_index(["encoder", "method", "severity_quartile"])
    counts = table.groupby("severity_quartile")["n_slides"].first()
    offsets = (np.arange(len(QUARTILES)) - (len(QUARTILES) - 1) / 2) * QUARTILE_STEP
    y_lo, y_hi = _autoscale(np.concatenate([
        table["wsi_ci_lower"].to_numpy(dtype=float),
        table["wsi_ci_upper"].to_numpy(dtype=float),
        np.array([0.0]),
    ]))

    fig, axes = plt.subplots(1, len(ENCODERS), figsize=PANEL_SIZE["d"],
                             sharex=True, sharey=True)
    for ax, encoder in zip(axes, ENCODERS):
        for index, method in enumerate(METHODS_WITH_PRED):
            for offset, quartile in zip(offsets, QUARTILES):
                row = summary.loc[(encoder, method, quartile)]
                _point_ci(ax, index + offset, float(row["wsi_mean"]),
                          float(row["wsi_ci_lower"]), float(row["wsi_ci_upper"]),
                          METHOD_COLORS[method], cap=0.045, size=NESTED_SIZE)
        ax.axhline(0, color="0.35", linewidth=0.7, linestyle="--", zorder=1)
        _facet_title(ax, ENCODER_LABEL[encoder])
        _method_axis(ax)
        ax.set_ylim(y_lo, y_hi)
    axes[0].set_ylabel(RECOVERY_LABEL, fontweight="bold")
    fig.tight_layout(rect=(0, KEY_SPACE, 1, 1), w_pad=0.3)
    fig.subplots_adjust(wspace=FACET_WSPACE)
    key = ("Left to right within each method: "
           + " · ".join(f"{q} ({int(counts[q])} WSIs)" for q in QUARTILES))
    fig.text(0.5, 0.035, key, ha="center", va="bottom", fontsize=SMALL_FONTSIZE)
    save_figure(fig, out_dir / "fm_recovery_by_quartile.pdf", tight_bbox=False)


# ---------------------------------------------------------------------------
def load_analysis(emb_dir: Path, workspace: Path) -> dict[str, pd.DataFrame]:
    filenames = {
        "recovery_by_slide": "fm_recovery_by_slide.csv",
        "recovery_overall": "fm_recovery_overall_summary.csv",
        "recovery_by_quartile": "fm_recovery_quartile_summary.csv",
        "baseline_distance": "fm_baseline_distance_summary.csv",
        "baseline_distance_by_slide": "fm_baseline_distance_by_slide.csv",
        "null_ratio": "fm_null_ratio_summary.csv",
        "displacement_decomposition": "fm_displacement_decomposition.csv",
        "recovery_by_cohort": "fm_recovery_cohort_summary.csv",
    }
    missing = [f for f in filenames.values() if not (emb_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(
            "missing Figure 5 source tables: " + ", ".join(missing)
            + "\nRun: python analysis/foundation_model_recovery.py"
        )
    analysis = {key: pd.read_csv(emb_dir / name) for key, name in filenames.items()}
    empty = [name for key, name in filenames.items() if analysis[key].empty]
    if empty:
        raise SystemExit(
            "foundation_model: Figure 5 source tables without rows: " + ", ".join(empty)
            + ". Run: python analysis/foundation_model_recovery.py. Nothing written."
        )
    # The cohort of each WSI, for the per-WSI points of Supplementary Figure 2.
    analysis["slide_cohort"] = (
        load_population(workspace)[["case_id", "cohort"]].drop_duplicates()
        .astype({"case_id": str, "cohort": str})
    )
    return analysis


def _with_cohort(by_slide: pd.DataFrame, slide_cohort: pd.DataFrame) -> pd.DataFrame:
    merged = by_slide.astype({"case_id": str}).merge(
        slide_cohort, on="case_id", how="left", validate="many_to_one")
    if merged["cohort"].isna().any():
        raise ValueError("a per-WSI estimate has no cohort in the manifest")
    return merged


# ---------------------------------------------------------------------------
# Supplementary Figure 2 panels
# ---------------------------------------------------------------------------
def fig_baseline_distance_by_cohort(analysis, out_dir: Path) -> None:
    """Supplementary Figure 2a: where each cohort's Original starts.

    The Original's cosine distance to its paired reference per encoder, on a log
    axis. Inside each encoder group the three cohorts sit left to right, each with
    its per-WSI means, marked by the cohort's shape as in b, and their equal-WSI
    mean (black bar); the dashed line is the encoder's unrelated-ROI null. R is
    measured from these starting points, as a ratio so that it compares across
    encoders whatever their distance scale.
    """
    by_slide = _with_cohort(analysis["baseline_distance_by_slide"], analysis["slide_cohort"])
    summary = analysis["baseline_distance"].set_index("encoder")
    rng = np.random.default_rng(BOOTSTRAP_SEED + 3)
    offsets = (np.arange(len(COHORTS)) - (len(COHORTS) - 1) / 2) * ENCODER_COHORT_STEP

    fig, ax = plt.subplots(figsize=SUPP_PANEL_SIZE["a"])
    for position, encoder in enumerate(ENCODERS):
        ax.hlines(float(summary.at[encoder, "null_distance_different_wsi"]),
                  position - 0.44, position + 0.44, zorder=4, **NULL_STYLE)
        for offset, cohort in zip(offsets, COHORTS):
            values = by_slide.loc[
                by_slide["encoder"].eq(encoder) & by_slide["cohort"].eq(cohort)
            ].sort_values("case_id")["d_mean"].to_numpy(dtype=float)
            _scatter_wsi(ax, position + offset, values, METHOD_COLORS[BASELINE], rng,
                         marker=COHORT_MARKERS[cohort], size=10, spread=0.06)
            # The cohort's equal-WSI mean: the mean of the per-WSI means it plots.
            ax.hlines(float(values.mean()), position + offset - 0.09,
                      position + offset + 0.09, color="black", linewidth=1.4, zorder=5)
    _encoder_axis(ax, rotation=0)
    ax.set_ylabel(DISTANCE_LABEL, fontweight="bold")
    _distance_log_axis(ax)
    lines = [Line2D([0], [0], color="black", linewidth=1.4, label="Cohort equal-WSI mean"),
             Line2D([0], [0], label="Unrelated ROIs", **NULL_STYLE)]
    # Lower left, under the first encoder group, whose lowest WSI sits far above it.
    ax.legend(handles=lines, frameon=False, loc="lower left", fontsize=SMALL_FONTSIZE,
              handlelength=1.8, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.2)
    fig.tight_layout(rect=(0, SUPP_A_KEY_SPACE, 1, 1))
    _cohort_key(fig, _cohort_handles(analysis["recovery_by_cohort"]),
                "Left to right within each encoder:")
    save_figure(fig, out_dir / "fm_baseline_distance_by_cohort.pdf", tight_bbox=False)


def fig_recovery_by_cohort(analysis, out_dir: Path) -> None:
    """Supplementary Figure 2b: the headline estimand within each cohort.

    One facet per encoder, as in Figure 5a. Inside each method group the three
    cohorts sit left to right, as in Figure 3g, each with its per-WSI means (7-13
    WSIs per cohort), the equal-WSI mean and its 95% CI; the cohort's shape marks
    both. The train/val split is entirely cohort 1, so cohort 1's hold-out WSIs are
    in-distribution for the two learned normalisers and cohorts 2 and 3 are not.
    """
    table = analysis["recovery_by_cohort"]
    summary = table.set_index(["cohort", "encoder", "method"])
    by_slide = _with_cohort(analysis["recovery_by_slide"], analysis["slide_cohort"])
    offsets = (np.arange(len(COHORTS)) - (len(COHORTS) - 1) / 2) * COHORT_STEP
    y_lo, y_hi = _autoscale(np.concatenate([
        by_slide["estimate"].to_numpy(dtype=float),
        table["wsi_ci_lower"].to_numpy(dtype=float),
        table["wsi_ci_upper"].to_numpy(dtype=float),
        np.array([0.0]),
    ]))

    fig, axes = plt.subplots(1, len(ENCODERS), figsize=SUPP_PANEL_SIZE["b"],
                             sharex=True, sharey=True)
    for ax, encoder in zip(axes, ENCODERS):
        rng = np.random.default_rng(BOOTSTRAP_SEED + 7)
        for index, method in enumerate(METHODS_WITH_PRED):
            for offset, cohort in zip(offsets, COHORTS):
                values = by_slide.loc[
                    by_slide["encoder"].eq(encoder) & by_slide["method"].eq(method)
                    & by_slide["cohort"].eq(cohort)
                ].sort_values("case_id")["estimate"].to_numpy(dtype=float)
                _scatter_wsi(ax, index + offset, values, METHOD_COLORS[method], rng,
                             marker=COHORT_MARKERS[cohort], size=6, spread=0.055)
                row = summary.loc[(cohort, encoder, method)]
                _point_ci(ax, index + offset, float(row["wsi_mean"]),
                          float(row["wsi_ci_lower"]), float(row["wsi_ci_upper"]),
                          METHOD_COLORS[method], marker=COHORT_MARKERS[cohort], cap=0.05,
                          size=NESTED_SIZE)
        ax.axhline(0, color="0.35", linewidth=0.7, linestyle="--", zorder=1)
        _facet_title(ax, ENCODER_LABEL[encoder])
        _method_axis(ax)
        ax.set_ylim(y_lo, y_hi)
    axes[0].set_ylabel(RECOVERY_LABEL, fontweight="bold")
    _integer_yticks(axes[0], y_lo, y_hi)
    fig.tight_layout(rect=(0, KEY_SPACE, 1, 1), w_pad=0.3)
    fig.subplots_adjust(wspace=FACET_WSPACE)
    _cohort_key(fig, _cohort_handles(table), "Left to right within each method:")
    save_figure(fig, out_dir / "fm_recovery_by_cohort.pdf", tight_bbox=False)


def run(workspace: Path, split_csv: Path, cohorts):
    del split_csv, cohorts
    emb_dir = workspace / "output" / "analysis" / "embeddings"
    out_dir = workspace / "figure" / "foundation_model"

    print("\n=== foundation_model (Figure 5) panels ===")
    analysis = load_analysis(emb_dir, workspace)
    fig_recovery_overall(analysis, out_dir)             # a
    fig_null_ratio(analysis, out_dir)                   # b
    fig_displacement_decomposition(analysis, out_dir)   # c
    fig_recovery_by_quartile(analysis, out_dir)         # d

    print("\n=== foundation_model Supplementary Figure 2 ===")
    supp_dir = out_dir / "supp"
    fig_baseline_distance_by_cohort(analysis, supp_dir)  # Supp 2a
    fig_recovery_by_cohort(analysis, supp_dir)           # Supp 2b
