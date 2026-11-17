#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate CellViT nuclei-agreement (Figure 4) paper panels.

The paired ``desres`` CellViT output is the reference; each condition's CellViT
output is compared to it with panoptic-quality metrics (PQ = DQ x SQ). The
question mirrors the colour and stain-geometry figures: does a
normaliser make CellViT behave more like it does on the paired destained-restained
reference than
it does on the faded Original?

Population is the hold-out ``eligible_cellvit`` set (built by
``analysis/roi_eligibility.py``): core ROIs whose ``desres`` reference
is evaluable with a consistent positive nuclei count and where every condition
is evaluable. An ROI where the method has no nuclei inside the overlap with the
reference (an absent or empty JSON, or every nucleus outside the overlap after
the residual shift) is a genuine no-detection result (``no_predicted_nuclei``,
metrics = 0): it is retained as an evaluable zero that
pulls the method down, and is also reported explicitly as a no-detection rate.

Estimator. Inference uses the equal-WSI mean (mean of per-WSI means;
headline, giving each WSI equal weight) and the ROI-weighted mean (pooled per-ROI
mean; sensitivity). Both carry a 2,000x WSI-cluster bootstrap CI.

Layout. Five panels drawn at printed size in three 170 mm rows (see
``PANEL_SIZE``): row 1 = a baseline Original PQ | b no-detection profile | c PQ
recovery (equal-WSI mean); row 2 = d recovery by colour-difference quartile;
row 3 = e DQ/SQ/PQ decomposition (d and e each span the full row width).
Panels a, b, c and e are also written per cohort (``by_cohort/``; Supplementary
Figure 1, rows = cohorts lettered a-c, columns by name), drawn at Figure 4's
scale (each panel a third of 170 mm; about 227 mm assembled), with axis limits
shared across the cohorts of one run (panel a: the x axis and bin grid only, its
density axis is per cohort); d is not stratified because the severity quartiles
are defined on the whole population.
"""

from __future__ import annotations

from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy
from scipy.stats import gaussian_kde

from analysis.figures.common import (
    BOX_ROWS,
    METHODS_WITH_PRED,
    METHOD_COLORS,
    METHOD_LABEL,
    filter_test,
    out_path,
    require_test_cases,
    save_figure,
)
from analysis.roi_eligibility import (
    ROI_KEY,
    load_eligibility_manifest,
)

BOOTSTRAP_REPS = 2_000
BOOTSTRAP_SEED = 20_260_727
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]
METRICS = ["PQ", "DQ", "SQ"]
EVALUABLE_STATUS = {"ok", "no_predicted_nuclei"}


def _cluster_draws(n_slides: int, seed: int, n_reps: int = BOOTSTRAP_REPS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_slides, size=(n_reps, n_slides))


def _atomic_write_table(df: pd.DataFrame, path: Path, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary, index=False, float_format="%.8f")
    temporary.replace(path)
    print(f"  -> {path.relative_to(root)}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_cellvit_agreement(eval_dir: Path, workspace: Path, test: set[str]):
    """Load the ROI-level CellViT metrics on the eligible_cellvit set."""
    manifest = load_eligibility_manifest(workspace)
    if "eligible_cellvit" not in manifest.columns:
        raise ValueError(
            "Eligibility manifest lacks 'eligible_cellvit'. Run "
            "`python analysis/roi_eligibility.py --workspace .` (without --bootstrap) first."
        )
    required = [*ROI_KEY, "cohort", "severity_quartile", "eligible_cellvit"]
    missing = [c for c in required if c not in manifest.columns]
    if missing:
        raise ValueError(f"Eligibility manifest is missing {missing}")

    eligible = manifest.loc[
        manifest["eligible_cellvit"].astype(bool)
        & manifest["case_id"].astype(str).isin(test),
        required,
    ].copy()
    if eligible.empty:
        raise SystemExit("detection_quality: the manifest holds no eligible_cellvit ROI of a test case "
                         "(check --split_csv). Nothing written.")
    eligible["case_id"] = eligible["case_id"].astype(str)
    for column in ["x_coord", "y_coord"]:
        eligible[column] = pd.to_numeric(eligible[column], errors="raise").astype(int)
    eligible = eligible.sort_values(ROI_KEY).reset_index(drop=True)
    expected_index = pd.MultiIndex.from_frame(eligible[ROI_KEY])
    if expected_index.has_duplicates:
        raise ValueError("eligible_cellvit contains duplicate ROI keys")

    wide = eligible.copy()
    status = {}
    for method in BOX_ROWS:
        path = eval_dir / f"evaluation_{method}_ROI_level.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path).rename(
            columns={"x_coords": "x_coord", "y_coords": "y_coord"}
        )
        df = filter_test(df, test)
        df["case_id"] = df["case_id"].astype(str)
        for column in ["x_coord", "y_coord"]:
            df[column] = pd.to_numeric(df[column], errors="raise").astype(int)
        if df.duplicated(ROI_KEY).any():
            raise ValueError(f"{path}: duplicate ROI keys")
        df = df.set_index(ROI_KEY)
        for metric in METRICS:
            values = pd.to_numeric(df[metric], errors="coerce").reindex(expected_index)
            if values.isna().any():
                raise ValueError(
                    f"{path}: {metric} missing/non-finite for eligible_cellvit keys"
                )
            wide[f"{metric}_{method}"] = values.to_numpy(dtype=float)
        status[method] = (
            df["status"].astype(str).reindex(expected_index).to_numpy()
        )

    status_frame = pd.DataFrame(status, index=expected_index)
    invalid = ~status_frame.isin(EVALUABLE_STATUS)
    if invalid.to_numpy().any():
        raise ValueError("Non-evaluable status inside eligible_cellvit population")

    common = [*ROI_KEY, "cohort", "severity_quartile"]
    rows = []
    for method in BOX_ROWS:
        frame = wide[common].copy()
        frame["method"] = method
        for metric in METRICS:
            frame[metric] = wide[f"{metric}_{method}"].to_numpy(dtype=float)
        frame["status"] = status[method]
        frame["no_detection"] = frame["status"].eq("no_predicted_nuclei")
        if method != "original":
            for metric in ["PQ", "DQ", "SQ"]:
                frame[f"recovery_{metric}"] = (
                    wide[f"{metric}_{method}"] - wide[f"{metric}_original"]
                ).to_numpy(dtype=float)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def _effect(long: pd.DataFrame, value: str, methods, seed: int):
    """Equal-WSI mean and ROI-weighted mean, each with a WSI-cluster bootstrap CI.

    Returns per-WSI means (for the headline scatter) and a per-method summary
    carrying both estimands.
    """
    agg = (
        long.loc[long["method"].isin(methods)]
        .groupby(["case_id", "method"], sort=False)[value]
        .agg(s="sum", c="size")
        .reset_index()
    )
    slides = sorted(agg["case_id"].astype(str).unique())
    draws = _cluster_draws(len(slides), seed=seed)

    by_slide_rows = []
    summary_rows = []
    for method in methods:
        a = agg.loc[agg["method"].eq(method)].set_index("case_id").reindex(slides)
        s = a["s"].to_numpy(dtype=float)
        c = a["c"].to_numpy(dtype=float)
        if not (np.isfinite(s).all() and np.isfinite(c).all()):
            raise ValueError(f"{value}/{method}: a contributing WSI is missing")
        wsi_means = s / c
        by_slide_rows.append(
            pd.DataFrame({"case_id": slides, "method": method, "estimate": wsi_means})
        )
        wsi_boot = wsi_means[draws].mean(axis=1)
        wsi_lo, wsi_hi = np.quantile(wsi_boot, [0.025, 0.975])
        roi_boot = s[draws].sum(axis=1) / c[draws].sum(axis=1)
        roi_lo, roi_hi = np.quantile(roi_boot, [0.025, 0.975])
        summary_rows.append(
            {
                "method": method,
                "wsi_mean": float(wsi_means.mean()),
                "wsi_ci_lower": float(wsi_lo),
                "wsi_ci_upper": float(wsi_hi),
                "roi_mean": float(s.sum() / c.sum()),
                "roi_ci_lower": float(roi_lo),
                "roi_ci_upper": float(roi_hi),
                "n_slides": int(len(slides)),
                "n_rois": int(c.sum()),
                "bootstrap_reps": BOOTSTRAP_REPS,
            }
        )
    return pd.concat(by_slide_rows, ignore_index=True), pd.DataFrame(summary_rows)


def _summarise(long: pd.DataFrame, include_quartiles: bool = True) -> dict[str, pd.DataFrame]:
    """All Figure-4 summaries for one population (the full hold-out or one cohort)."""
    out: dict[str, pd.DataFrame] = {"roi": long}

    # Baseline: Original CellViT PQ per slide (per-WSI mean, for the rug).
    original = long.loc[long["method"].eq("original")].copy()
    baseline_by_slide = (
        original.groupby(["case_id", "cohort"], as_index=False)
        .agg(
            n_rois=("PQ", "size"),
            pq_mean=("PQ", "mean"),
        )
        .sort_values("pq_mean")
        .reset_index(drop=True)
    )
    out["baseline_by_slide"] = baseline_by_slide

    # PQ recovery overall (methods vs Original), both estimands.
    rec_by_slide, rec_overall = _effect(
        long, "recovery_PQ", METHODS_WITH_PRED, seed=BOOTSTRAP_SEED
    )
    out["recovery_by_slide"] = rec_by_slide
    out["recovery_overall"] = rec_overall

    # PQ recovery by severity quartile (headline equal-WSI mean). Quartiles are
    # frozen on the whole population, so this is only computed for it.
    if include_quartiles:
        quartile_rows = []
        quartile_by_slide = []
        for qi, quartile in enumerate(QUARTILES):
            subset = long.loc[long["severity_quartile"].eq(quartile)]
            bs, summary = _effect(
                subset, "recovery_PQ", METHODS_WITH_PRED, seed=BOOTSTRAP_SEED + 10 + qi
            )
            bs.insert(0, "severity_quartile", quartile)
            summary.insert(0, "severity_quartile", quartile)
            quartile_by_slide.append(bs)
            quartile_rows.append(summary)
        out["recovery_by_slide_quartile"] = pd.concat(quartile_by_slide, ignore_index=True)
        out["recovery_by_quartile"] = pd.concat(quartile_rows, ignore_index=True)

    # Absolute agreement per condition incl Original, both estimands. DQ and PQ
    # are over all eligible ROIs (a no-detection ROI is a legitimate zero). SQ is
    # the mean IoU of matched nuclei and is defined only where matches exist, so
    # it is restricted to each condition's matched ROIs (SQ > 0) on the WSIs where
    # every condition has at least one match: the WSI set is common to all
    # conditions, the ROI set differs by condition.
    decomposition = []
    for metric in ["PQ", "DQ", "SQ"]:
        if metric == "SQ":
            matched = long.loc[long["SQ"] > 0]
            common_wsis = set.intersection(*(
                set(matched.loc[matched["method"].eq(m), "case_id"].astype(str))
                for m in BOX_ROWS
            ))
            src = matched.loc[matched["case_id"].astype(str).isin(common_wsis)]
        else:
            src = long
        if src.empty:  # no WSI with a match in every condition (tiny stratum)
            summary = pd.DataFrame({"method": BOX_ROWS})
            for col in ["wsi_mean", "wsi_ci_lower", "wsi_ci_upper",
                        "roi_mean", "roi_ci_lower", "roi_ci_upper"]:
                summary[col] = np.nan
            summary["n_slides"] = 0
            summary["n_rois"] = 0
            summary["bootstrap_reps"] = BOOTSTRAP_REPS
        else:
            _, summary = _effect(
                src, metric, BOX_ROWS, seed=BOOTSTRAP_SEED + 30 + METRICS.index(metric)
            )
        summary.insert(0, "metric", metric)
        decomposition.append(summary)
    out["decomposition"] = pd.concat(decomposition, ignore_index=True)

    # No-detection / status profile per condition (WSI-clustered rate).
    status_rows = []
    for method in BOX_ROWS:
        m = long.loc[long["method"].eq(method)]
        n_nd = int(m["no_detection"].sum())
        per_slide = m.groupby("case_id")["no_detection"].mean()
        slides = sorted(per_slide.index.astype(str))
        per_slide_values = per_slide.reindex(slides).to_numpy(dtype=float)
        draws = _cluster_draws(len(slides), seed=BOOTSTRAP_SEED + 50)
        boot = per_slide_values[draws].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        status_rows.append(
            {
                "method": method,
                "n_rois": int(m.shape[0]),
                "n_no_detection": n_nd,
                "no_detection_rate_pooled": float(n_nd / m.shape[0]) if m.shape[0] else 0.0,
                "no_detection_rate_wsi": float(per_slide_values.mean()),
                "no_detection_rate_ci_lower": float(lo),
                "no_detection_rate_ci_upper": float(hi),
                "n_slides": int(len(slides)),
            }
        )
    out["no_detection"] = pd.DataFrame(status_rows)
    return out


TABLE_FILENAMES = {
    "roi": "cellvit_agreement_roi",
    "baseline_by_slide": "cellvit_baseline_pq_by_slide",
    "recovery_by_slide": "cellvit_pq_recovery_by_slide",
    "recovery_overall": "cellvit_pq_recovery_overall_summary",
    "recovery_by_slide_quartile": "cellvit_pq_recovery_by_slide_and_quartile",
    "recovery_by_quartile": "cellvit_pq_recovery_quartile_summary",
    "decomposition": "cellvit_agreement_decomposition_summary",
    "no_detection": "cellvit_no_detection_profile",
}


def build_cellvit_agreement_analysis(eval_dir: Path, workspace: Path, test: set[str]):
    """Headline (all-cohort) analysis; writes the canonical cellvit_* tables."""
    long = load_cellvit_agreement(eval_dir, workspace, test)
    out = _summarise(long, include_quartiles=True)
    for key, stem in TABLE_FILENAMES.items():
        _atomic_write_table(out[key], eval_dir / f"{stem}.csv", workspace)
    return out


def build_cohort_analyses(analysis, cohorts, eval_dir: Path, workspace: Path):
    """Per-cohort replicates (Supplementary Figure 1); tables go to by_cohort/."""
    long = analysis["roi"]
    per_cohort = {}
    for cohort in cohorts:
        sub = long.loc[long["cohort"].eq(cohort)].reset_index(drop=True)
        if sub.empty:
            print(f"  skip {cohort}: no eligible ROIs")
            continue
        per_cohort[cohort] = _summarise(sub, include_quartiles=False)
        for key in ["baseline_by_slide", "recovery_by_slide", "recovery_overall",
                    "decomposition", "no_detection"]:
            _atomic_write_table(
                per_cohort[cohort][key],
                eval_dir / "by_cohort" / f"{TABLE_FILENAMES[key]}_{cohort}.csv",
                workspace,
            )
    return per_cohort


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
# Figure 4 is drawn at printed size: every row is 170 mm wide, so every font
# size is the printed size (text >= 7 pt: axis titles
# 9 pt and tick labels 8 pt from the paper style; legends, notes, counts, facet,
# cohort and quartile names 7.5 pt; axis titles, method, facet, cohort and quartile
# names bold). Figure 4 rows: a | b | c, d and e (full width); b is wider than a
# and c to fit its six bars, their counts and their rotated names (widths 5:6:5).
# Supplementary Figure 1, the per-cohort replicate of panels a, b, c and e, is
# drawn at the same scale: one row per cohort (rows lettered a-c), one column per
# panel (columns referred to by name), each panel a third of 170 mm wide, so the
# assembled 3 x 4 grid is about 227 mm wide and prints at 75% when scaled to
# 170 mm; every panel of a column shares its canvas. Panels
# are saved on a fixed canvas (no tight bounding box), so each PDF page is exactly
# the size declared here and the panels tile without rescaling.
ROW_WIDTH = 170 / 25.4
PANEL_SIZE = {
    "a": (ROW_WIDTH * 5 / 16, 2.2),  # baseline Original PQ distribution
    "b": (ROW_WIDTH * 6 / 16, 2.2),  # no-detection profile
    "c": (ROW_WIDTH * 5 / 16, 2.2),  # PQ recovery overall (equal-WSI mean; headline)
    "d": (ROW_WIDTH, 2.3),           # PQ recovery by colour-difference quartile
    "e": (ROW_WIDTH, 2.0),           # DQ / SQ / PQ decomposition
}
assert abs(sum(PANEL_SIZE[k][0] for k in "abc") - ROW_WIDTH) < 1e-9
assert PANEL_SIZE["d"][0] == PANEL_SIZE["e"][0] == ROW_WIDTH
SUPP_PANEL_SIZE = {
    "a": (ROW_WIDTH / 3, 2.3),  # baseline Original PQ, headed by the cohort name
    "b": (ROW_WIDTH / 3, 2.1),  # no-detection profile
    "c": (ROW_WIDTH / 3, 2.1),  # PQ recovery overall
    "e": (ROW_WIDTH / 3, 2.1),  # DQ / SQ / PQ decomposition
}
SUPP_BASELINE_LEFT = 0.20  # shared left edge (figure fraction) of the per-cohort baseline-PQ axes
SMALL_FONTSIZE = 7.5    # legends, notes, counts, facet, cohort and quartile names
COUNT_ROW_PAD = 15.5    # pt below the axis: the n WSIs row under the quartile names (d)
BOTTOM_MARGIN = 0.14    # in, white below the x label of d
RUG_OFFSET = 6.5        # pt from the x axis down to the per-WSI rug (a)
LEGEND_GAP = 0.01       # a: axes fraction kept between the legend and the bars under it
POINT_SIZE = 7          # per-WSI points, as in Figures 2 and 3
DIAMOND = {"size": 18, "lw": 1.0, "cap_lw": 0.8, "edge_lw": 0.55}  # estimate and 95% CI
BASELINE_BIN_EDGES = np.linspace(0.0, 1.0, 43)  # 42 equal bins on the PQ scale
METRIC_LABEL = {
    "DQ": "Detection quality (DQ)",
    "SQ": "Segmentation quality (SQ)",
    "PQ": "Panoptic quality (PQ)",
}
RECOVERY_LABEL = "PQ recovery vs Original\n(+ = better agreement)"
COHORT_NAME = {  # as in Figure 3g
    "cohort1": "Cohort 1 (internal)",
    "cohort2": "Cohort 2 (external)",
    "cohort3": "Cohort 3 (external)",
}


# ---------------------------------------------------------------------------
# Shared plotting helpers
# ---------------------------------------------------------------------------
def _scatter_wsi(ax, position, values, color, rng):
    values = np.asarray(values, dtype=float)
    jitter = rng.uniform(-0.14, 0.14, size=len(values))
    ax.scatter(position + jitter, values, s=POINT_SIZE, color=color, alpha=0.48,
               linewidths=0, zorder=2)


def _point_ci(ax, position, point, lower, upper, color, size, lw, cap_lw, edge_lw):
    ax.vlines(position, lower, upper, color="black", linewidth=lw, zorder=4)
    ax.hlines([lower, upper], position - 0.07, position + 0.07, color="black",
              linewidth=cap_lw, zorder=4)
    ax.scatter(position, point, marker="D", s=size, facecolor=color,
               edgecolor="black", linewidth=edge_lw, zorder=5)


def _autoscale(values, floor_pad=0.01):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    lo, hi = float(np.min(values)), float(np.max(values))
    pad = max(floor_pad, 0.08 * (hi - lo))
    return lo - pad, hi + pad


def _method_axis(ax, positions, methods, rotate: bool = False):
    """Bold method names, rotated 30° where five or six horizontal names do not
    fit the panel (every panel narrower than the full row)."""
    ax.set_xticks(positions)
    labels = [METHOD_LABEL[m] for m in methods]
    if rotate:
        ax.set_xticklabels(labels, fontweight="bold", rotation=30, ha="right",
                           rotation_mode="anchor")
    else:
        ax.set_xticklabels(labels, fontweight="bold")
    ax.set_xlim(-0.5, len(positions) - 0.5)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)


def _baseline_curves(analysis):
    original = analysis["roi"].loc[analysis["roi"]["method"].eq("original")]
    values = original["PQ"].to_numpy(dtype=float)
    slide_sizes = original.groupby("case_id")["case_id"].transform("size").to_numpy()
    # PQ is bounded on [0, 1]. The WSI-weighted Gaussian KDE is reflected at both
    # bounds (the kernel mass that would fall outside is folded back) and drawn on
    # the whole axis, so the curve integrates to 1 on [0, 1] (boundary correction).
    kde = gaussian_kde(values, weights=1.0 / slide_sizes)
    grid = np.linspace(0.0, 1.0, 401)
    density = kde(grid) + kde(-grid) + kde(2.0 - grid)
    hist, _ = np.histogram(values, bins=BASELINE_BIN_EDGES, density=True)
    slide_means = analysis["baseline_by_slide"]["pq_mean"].to_numpy(dtype=float)
    return values, grid, density, hist, slide_means


def _recovery_spread(analysis):
    """Values the y axis of the overall PQ-recovery panel covers: the per-WSI
    points, the 95% CIs of the equal-WSI and the ROI-weighted mean, and zero."""
    summary = analysis["recovery_overall"]
    return np.concatenate([
        analysis["recovery_by_slide"]["estimate"].to_numpy(dtype=float),
        summary[["wsi_ci_lower", "wsi_ci_upper", "roi_ci_lower", "roi_ci_upper"]]
        .to_numpy(dtype=float).ravel(),
        np.array([0.0]),
    ])


def _decomposition_ytop(top: float) -> float:
    """Headroom for the one-line DQ/SQ/PQ legend above the highest interval."""
    return max(0.78, top * 1.17)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def fig_baseline_pq_distribution(analysis, path: Path, cohort: str | None = None,
                                 figsize=None) -> None:
    """4a: distribution of Original CellViT PQ agreement with the reference.

    ROI-weighted histogram, WSI-weighted density (every slide carries equal
    total weight) and the per-WSI mean PQ as a rug just below the x axis. In
    Supplementary Figure 1 the cohort name heads the panel (and its row).
    """
    values, grid, density, hist, slide_means = _baseline_curves(analysis)
    n_wsi = len(slide_means)

    figsize = figsize or PANEL_SIZE["a"]
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(values, bins=BASELINE_BIN_EDGES, density=True, color=METHOD_COLORS["original"],
            alpha=0.22, edgecolor="white", linewidth=0.35, label=f"ROIs (n = {len(values):,})")
    ax.plot(grid, density, color="black", linewidth=1.0, linestyle="--",
            label="WSI-weighted density")
    # Per-WSI means as a rug a fixed distance below the x axis, above its tick
    # labels (x in data units). The legend handle is the same tick glyph.
    rug = offset_copy(ax.get_xaxis_transform(), fig=fig, y=-RUG_OFFSET, units="points")
    ax.plot(slide_means, np.zeros(n_wsi), transform=rug, linestyle="none", marker="|",
            markersize=5, markeredgewidth=0.6, color="0.2", alpha=0.85, clip_on=False,
            zorder=5, label=f"Per-WSI means ({n_wsi})")
    ax.tick_params(axis="x", pad=2 * RUG_OFFSET)
    # white legend background: the dotted y gridlines would otherwise cross its
    # text; short handles keep the legend right of the zero bin and the density peak
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.2,
              loc="upper right", fontsize=SMALL_FONTSIZE, handlelength=1.5, handletextpad=0.5)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))  # the 0.2 steps of the other PQ axes
    ax.set_xlabel("Original CellViT PQ\nvs paired reference", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_xlim(0, 1)
    peak = max(float(hist.max()), float(density.max()))
    ax.set_ylim(0, peak * 1.10)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    if cohort is not None:
        ax.set_title(COHORT_NAME[cohort], loc="left", fontsize=SMALL_FONTSIZE,
                     fontweight="bold", pad=4)
    fig.tight_layout()
    if cohort is not None:
        # Supplementary Figure 1: one left edge for the three cohorts, so the
        # shared x axis lines up down the column (tight_layout alone sets it from
        # each cohort's own y tick labels, as the density axis is per cohort).
        pos = ax.get_position()
        ax.set_position([SUPP_BASELINE_LEFT, pos.y0, pos.x1 - SUPP_BASELINE_LEFT, pos.height])
        ax.yaxis.set_label_coords(-0.17, 0.5)  # same y-label position in every cohort
    # The legend sits top right: the bars and curve under it (PQ >= 0.30) are
    # kept below its lower edge (measured once the layout is fixed, as it takes a
    # larger share of the shorter supplement axes), so a tall mode there does not
    # run into the legend; where the zero bin is tallest the rule does not bind.
    centres = 0.5 * (BASELINE_BIN_EDGES[:-1] + BASELINE_BIN_EDGES[1:])
    under_legend = max(float(hist[centres >= 0.30].max()), float(density[grid >= 0.30].max(initial=0.0)))
    legend_bottom = (ax.get_legend().get_window_extent(fig.canvas.get_renderer())
                     .transformed(ax.transAxes.inverted()).y0)
    ax.set_ylim(0, max(peak * 1.10, under_legend / (legend_bottom - LEGEND_GAP)))
    save_figure(fig, path, tight_bbox=False)


def fig_no_detection_profile(analysis, path: Path, ytop: float | None = None,
                             cohort: str | None = None, figsize=None) -> None:
    """4b: per-condition no-detection rate (no method nuclei inside the overlap).

    Bars are the equal-WSI mean of the per-WSI no-detection rates with a
    WSI-cluster bootstrap CI. The number above each whisker is the pooled ROI
    count, which is a different estimator: it can rank the methods differently
    when failures concentrate on a few large WSIs. Figure 4 labels each count
    ``n=``; the narrower Supplementary Figure 1 panels print the bare count.
    """
    profile = analysis["no_detection"].set_index("method").reindex(BOX_ROWS)
    positions = np.arange(len(BOX_ROWS), dtype=float)
    rate = profile["no_detection_rate_wsi"].to_numpy(dtype=float) * 100
    lo = profile["no_detection_rate_ci_lower"].to_numpy(dtype=float) * 100
    hi = profile["no_detection_rate_ci_upper"].to_numpy(dtype=float) * 100
    counts = profile["n_no_detection"].to_numpy(dtype=int)
    colors = [METHOD_COLORS[m] for m in BOX_ROWS]
    yerr = np.vstack([np.clip(rate - lo, 0, None), np.clip(hi - rate, 0, None)])
    count_label, note = (("{}", "Above bars: pooled\nROI count") if cohort is not None
                         else ("n={}", "n = pooled ROI count"))

    figsize = figsize or PANEL_SIZE["b"]
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(positions, rate, width=0.62, color=colors, alpha=0.85,
           edgecolor="black", linewidth=0.5, zorder=2)
    ax.errorbar(positions, rate, yerr=yerr, fmt="none", ecolor="black",
                elinewidth=0.9, capsize=2.4, zorder=3)
    for x, top, c in zip(positions, hi, counts):
        ax.annotate(count_label.format(c), xy=(x, top), xytext=(0, 2.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=SMALL_FONTSIZE, color="0.2")
    # top right, clear of the tall Original bar and its count
    ax.text(0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=SMALL_FONTSIZE, color="0.35")
    _method_axis(ax, positions, BOX_ROWS, rotate=True)
    ax.set_xlim(-0.55, len(positions) - 0.5)  # room for the first count beside the y axis
    ax.set_ylabel("No-detection ROIs (%)\n(lower = better)", fontweight="bold")
    ax.set_ylim(0, ytop if ytop is not None else max(1.0, float(hi.max()) * 1.20))
    fig.tight_layout()
    save_figure(fig, path, tight_bbox=False)


def fig_pq_recovery_overall(analysis, path: Path, ylim=None, figsize=None) -> None:
    """4c: PQ recovery vs Original (equal-WSI mean, WSI bootstrap; headline).

    Points are the per-WSI mean recoveries; the diamond and CI are the equal-WSI
    mean (unweighted mean of those points).
    """
    by_slide = analysis["recovery_by_slide"]
    summary = analysis["recovery_overall"].set_index("method").reindex(METHODS_WITH_PRED)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    positions = np.arange(len(METHODS_WITH_PRED), dtype=float)

    figsize = figsize or PANEL_SIZE["c"]
    fig, ax = plt.subplots(figsize=figsize)
    for position, method in zip(positions, METHODS_WITH_PRED):
        values = by_slide.loc[by_slide["method"].eq(method), "estimate"].to_numpy(dtype=float)
        _scatter_wsi(ax, position, values, METHOD_COLORS[method], rng)
        _point_ci(ax, position, float(summary.at[method, "wsi_mean"]),
                  float(summary.at[method, "wsi_ci_lower"]),
                  float(summary.at[method, "wsi_ci_upper"]), METHOD_COLORS[method],
                  **DIAMOND)
    ax.axhline(0, color="0.35", linewidth=0.7, linestyle="--")
    _method_axis(ax, positions, METHODS_WITH_PRED, rotate=True)
    ax.set_ylabel(RECOVERY_LABEL, fontweight="bold")
    ax.set_ylim(*(ylim if ylim is not None else _autoscale(_recovery_spread(analysis))))
    fig.tight_layout()
    save_figure(fig, path, tight_bbox=False)


def fig_pq_recovery_by_quartile(analysis, path: Path) -> None:
    """4d: PQ recovery vs Original by baseline-severity quartile (equal-WSI mean).

    One facet per method on a shared y axis, Q4 shaded. Quartile names (bold) sit
    over a regular row of WSI counts labelled "WSIs (N)", as in Figure 2d.
    """
    by_slide = analysis["recovery_by_slide_quartile"]
    summary = analysis["recovery_by_quartile"]
    counts = []
    for quartile in QUARTILES:
        n = int(summary.loc[
            summary["severity_quartile"].eq(quartile)
            & summary["method"].eq(METHODS_WITH_PRED[0]), "n_slides"
        ].iloc[0])
        counts.append(str(n))

    rng = np.random.default_rng(BOOTSTRAP_SEED + 2)
    positions = np.arange(len(QUARTILES), dtype=float)
    y_lo, y_hi = _autoscale(np.concatenate([
        by_slide["estimate"].to_numpy(dtype=float),
        summary["wsi_ci_lower"].to_numpy(dtype=float),
        summary["wsi_ci_upper"].to_numpy(dtype=float),
        np.array([0.0]),
    ]))
    fig, axes = plt.subplots(1, len(METHODS_WITH_PRED), figsize=PANEL_SIZE["d"],
                             sharex=True, sharey=True)
    for ax, method in zip(axes, METHODS_WITH_PRED):
        ax.axvspan(2.5, 3.5, color="0.94", zorder=0)
        ms = summary.loc[summary["method"].eq(method)].set_index("severity_quartile")
        for position, quartile in zip(positions, QUARTILES):
            values = by_slide.loc[
                by_slide["method"].eq(method)
                & by_slide["severity_quartile"].eq(quartile), "estimate"
            ].to_numpy(dtype=float)
            _scatter_wsi(ax, position, values, METHOD_COLORS[method], rng)
            _point_ci(ax, position, float(ms.at[quartile, "wsi_mean"]),
                      float(ms.at[quartile, "wsi_ci_lower"]),
                      float(ms.at[quartile, "wsi_ci_upper"]),
                      METHOD_COLORS[method], **{**DIAMOND, "size": 16})
        ax.axhline(0, color="0.35", linewidth=0.7, linestyle="--")
        ax.set_title(METHOD_LABEL[method], loc="left", fontsize=SMALL_FONTSIZE,
                     fontweight="bold", pad=3, color=METHOD_COLORS[method])
        # quartile names (bold), with the n WSIs as a regular second row: minor
        # tick labels at the same positions, padded below the major ones
        ax.set_xticks(positions)
        ax.set_xticklabels(QUARTILES, fontsize=SMALL_FONTSIZE, fontweight="bold")
        ax.xaxis.remove_overlapping_locs = False
        ax.set_xticks(positions, minor=True)
        ax.set_xticklabels(counts, minor=True, fontsize=SMALL_FONTSIZE)
        ax.tick_params(axis="x", which="minor", length=0, pad=COUNT_ROW_PAD)
        ax.set_xlim(-0.5, len(QUARTILES) - 0.5)
        ax.set_ylim(y_lo, y_hi)
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
    axes[0].set_ylabel(RECOVERY_LABEL, fontweight="bold")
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
    save_figure(fig, path, tight_bbox=False)


def fig_agreement_decomposition(analysis, path: Path, ytop: float | None = None,
                                figsize=None) -> None:
    """4e: absolute DQ / SQ / PQ agreement per condition (equal-WSI mean, incl Original).

    On the full-row Figure 4 panel the method names are horizontal and the
    legend spells out the metrics; the narrower Supplementary Figure 1 panels
    rotate the names, abbreviate the legend and shorten the y label.
    """
    decomposition = analysis["decomposition"]
    metrics = ["DQ", "SQ", "PQ"]
    marks = {"DQ": "o", "SQ": "s", "PQ": "D"}
    positions = np.arange(len(BOX_ROWS), dtype=float)
    top = 0.0

    figsize = figsize or PANEL_SIZE["e"]
    wide = figsize[0] >= 2.0 * figsize[1]  # the full-row Figure 4 panel
    # In-group spacing (DQ | SQ | PQ) is kept visibly smaller than the gap between
    # method groups: ~0.16 in within vs ~0.64 in between on the full-row panel,
    # ~0.06 in vs ~0.11 in on the narrow supplement panel.
    half = 0.165 if wide else 0.26
    offsets = np.linspace(-half, half, len(metrics))
    fig, ax = plt.subplots(figsize=figsize)
    for offset, metric in zip(offsets, metrics):
        sub = decomposition.loc[decomposition["metric"].eq(metric)].set_index("method")
        point = sub.reindex(BOX_ROWS)["wsi_mean"].to_numpy(dtype=float)
        lower = sub.reindex(BOX_ROWS)["wsi_ci_lower"].to_numpy(dtype=float)
        upper = sub.reindex(BOX_ROWS)["wsi_ci_upper"].to_numpy(dtype=float)
        if not np.isfinite(point).any():
            continue
        top = max(top, float(np.nanmax(upper)))
        colors = [METHOD_COLORS[m] for m in BOX_ROWS]
        ax.errorbar(positions + offset, point, yerr=np.vstack([point - lower, upper - point]),
                    fmt="none", ecolor="0.35", elinewidth=0.9, capsize=1.8, zorder=2)
        ax.scatter(positions + offset, point, marker=marks[metric], s=DIAMOND["size"],
                   facecolor=colors, edgecolor="black", linewidth=0.5, zorder=3)
    _method_axis(ax, positions, BOX_ROWS, rotate=not wide)
    ax.set_ylabel("Agreement with\npaired reference\n(higher = better)" if wide
                  else "Agreement\n(higher = better)", fontweight="bold")
    ax.set_ylim(0, ytop if ytop is not None else _decomposition_ytop(top))
    handles = [Line2D([0], [0], marker=marks[m], linestyle="none", markerfacecolor="0.6",
                      markeredgecolor="black", markersize=4.5,
                      label=METRIC_LABEL[m] if wide else m)
               for m in metrics]
    # one-line legend on a white background, as the top gridline runs through its row
    ax.legend(handles=handles, loc="upper right", ncol=3, fontsize=SMALL_FONTSIZE,
              handletextpad=0.5 if wide else 0.2, columnspacing=1.6 if wide else 0.8,
              frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.2)
    fig.tight_layout()
    save_figure(fig, path, tight_bbox=False)


def _cohort_limits(per_cohort):
    """Axis limits shared by the cohorts of one run so Supplementary Figure 1 columns compare.

    Panel a shares only the x axis and bin grid: its density axis is per cohort,
    because a near-zero spike in one cohort would otherwise flatten the other
    cohorts' distributions.
    """
    ytop_b = max(
        1.0,
        max(float(a["no_detection"]["no_detection_rate_ci_upper"].max()) for a in per_cohort.values()) * 100 * 1.20,
    )
    ylim_c = _autoscale(np.concatenate([_recovery_spread(a) for a in per_cohort.values()]))
    ytop_e = _decomposition_ytop(
        max(float(np.nanmax(a["decomposition"]["wsi_ci_upper"].to_numpy(dtype=float)))
            for a in per_cohort.values())
    )
    return ytop_b, ylim_c, ytop_e


def run(workspace: Path, split_csv: Path, cohorts):
    test = require_test_cases(split_csv)
    # Registration-compensated CellViT evaluation (analysis/run_evaluation_registered.sh).
    eval_dir = workspace / "output" / "evaluation_registered"
    out_dir = workspace / "figure" / "detection_quality"

    print("\n=== detection_quality (Figure 4) headline analysis ===")
    analysis = build_cellvit_agreement_analysis(eval_dir, workspace, test)
    fig_baseline_pq_distribution(analysis, out_dir / "baseline_pq_distribution.pdf")       # a
    fig_no_detection_profile(analysis, out_dir / "no_detection_profile.pdf")               # b
    fig_pq_recovery_overall(analysis, out_dir / "pq_recovery_overall.pdf")                 # c
    fig_pq_recovery_by_quartile(analysis, out_dir / "pq_recovery_by_quartile.pdf")         # d
    fig_agreement_decomposition(analysis, out_dir / "agreement_decomposition.pdf")         # e

    # "all" is the pooled headline, not a stratum: for the per-cohort supplement
    # it means every cohort (stain_chemistry.py and foundation_model.py ignore
    # --cohorts and always draw all three).
    selected = ["cohort1", "cohort2", "cohort3"] if "all" in cohorts else list(cohorts)
    print("\n=== detection_quality per-cohort replicates (Supplementary Figure 1) ===")
    per_cohort = build_cohort_analyses(analysis, selected, eval_dir, workspace)
    if not per_cohort:
        return
    ytop_b, ylim_c, ytop_e = _cohort_limits(per_cohort)
    for cohort, sub in per_cohort.items():
        fig_baseline_pq_distribution(
            sub, out_path(out_dir, "baseline_pq_distribution", cohort),
            cohort=cohort, figsize=SUPP_PANEL_SIZE["a"])
        fig_no_detection_profile(
            sub, out_path(out_dir, "no_detection_profile", cohort),
            ytop=ytop_b, cohort=cohort, figsize=SUPP_PANEL_SIZE["b"])
        fig_pq_recovery_overall(
            sub, out_path(out_dir, "pq_recovery_overall", cohort),
            ylim=ylim_c, figsize=SUPP_PANEL_SIZE["c"])
        fig_agreement_decomposition(
            sub, out_path(out_dir, "agreement_decomposition", cohort),
            ytop=ytop_e, figsize=SUPP_PANEL_SIZE["e"])
