#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the cross-endpoint synthesis (Figure 6) paper panel.

Source tables come from ``analysis/cross_endpoint_synthesis.py``. Figure 6 asks
the one question Figures 2-5 cannot: does recovering the image toward the paired
reference go with better agreement on the downstream task?

Panel. One scatter per image endpoint (pixel colour, the H-like and E-like axes,
stain separation, representation), in a 2 x 3 grid whose sixth cell holds the
key: x = that endpoint's recovery, y = CellViT agreement recovery, shared by
every scatter. Each method is a diamond at the two estimates (median of WSI
medians for colour and stain geometry, mean of per-WSI means for CellViT and
representation, the representation value being the mean over the five encoders)
with their 95% CIs on both axes; no per-WSI point is drawn. The half-plane where
the image endpoint is closer to the reference than the Original is shaded grey.

The within-WSI concordance and the selection analysis (what choosing a
normaliser by an image endpoint returns on the task, as paired contrasts) are
reported in the text and tables.

Layout. The panel is drawn at printed size, 170 mm wide, so every font size is
the printed size (text >= 7 pt: axis titles 9 pt and tick labels 8 pt from the
paper style; the key and facet names 7.5 pt; axis titles and facet names bold).
No estimate or CI is printed in the panel; the values are in the source tables.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from analysis.figures.common import (
    METHODS_WITH_PRED,
    METHOD_COLORS,
    METHOD_LABEL,
    save_figure,
)
from analysis.cross_endpoint_synthesis import (
    FIDELITY,
    TASK,
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
ROW_WIDTH = 170 / 25.4
PANEL_SIZE = {
    "a": (ROW_WIDTH, 4.1),   # five scatters and the key, 2 x 3 grid
}
SMALL_FONTSIZE = 7.5   # the key and facet names
FACET_TITLE = {
    "colour": "Pixel colour",
    "stain_H": "H-like stain axis",
    "stain_E": "E-like stain axis",
    "stain_sep": "Stain separation",
    "representation": "Foundation-model representation",
}
X_LABEL = {  # the recovery axis titles of Figures 2, 3 and 5, with upright subscripts
    "colour": "ΔE00 recovery vs Original\n(+ = closer)",
    "stain_H": "H-like recovery $\\mathbfit{R}_{\\mathbf{H}}$ (°)\n(+ = closer)",
    "stain_E": "E-like recovery $\\mathbfit{R}_{\\mathbf{E}}$ (°)\n(+ = closer)",
    "stain_sep": "Separation-magnitude recovery\n$\\mathbfit{R}_{\\mathbf{Sep}}$ (°) (+ = closer)",
    "representation": "Representation recovery $\\mathbfit{R}$\n(log$_{\\mathbf{2}}$ ratio; + = closer)",
}
TASK_LABEL = "CellViT nucleus-segmentation agreement\n(PQ recovery vs Original; + = better)"
DIAMOND = {"size": 24, "lw": 0.9, "cap": 1.6, "edge_lw": 0.55, "alpha": 0.6}  # translucent: diamonds may overlap
SHADE = "0.92"         # the half-plane where the image endpoint is recovered
ZERO_LINE = {"color": "0.35", "linewidth": 0.7, "linestyle": "--"}


def load_analysis(table_dir: Path) -> dict[str, pd.DataFrame]:
    names = {
        "matrix": "cross_endpoint_matrix.csv",
    }
    out = {}
    for key, filename in names.items():
        path = table_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"missing {path}. Run analysis/cross_endpoint_synthesis.py first.")
        out[key] = pd.read_csv(path)
    return out


def _facet_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=SMALL_FONTSIZE, fontweight="bold", pad=3)


def _padded(lo: float, hi: float, pad: float = 0.06) -> tuple[float, float]:
    span = hi - lo
    return lo - pad * span, hi + pad * span


# ---------------------------------------------------------------------------
# Does recovering the image go with better agreement on the task?
# ---------------------------------------------------------------------------
def fig_fidelity_vs_task(analysis, out_dir: Path) -> None:
    """Figure 6: one scatter per image endpoint against CellViT agreement.

    x = the image endpoint's recovery, y = CellViT PQ recovery, the same y axis
    for every scatter. Each method is a translucent diamond with black 95% CI
    bars on both axes, so a diamond under a near-coincident one stays visible.
    The half-plane where the image endpoint is closer to the reference than the
    Original (x > 0) is shaded; the x range extends past zero so that the shading
    shows in every scatter. The sixth cell holds the key. The y-axis title is
    centred on the two rows of scatters, its two lines on each other.
    """
    matrix = analysis["matrix"].set_index(["endpoint", "method"])
    task = matrix.loc[TASK]
    y_lo, y_hi = _padded(min(float(task["ci_lower"].min()), 0.0),
                         max(float(task["ci_upper"].max()), 0.0), pad=0.10)

    fig, axes = plt.subplots(2, 3, figsize=PANEL_SIZE["a"], sharey=True)
    for ax, key in zip(axes.ravel(), FIDELITY):
        block = matrix.loc[key]
        lo = min(float(block["ci_lower"].min()), 0.0)
        hi = max(float(block["ci_upper"].max()), 0.0)
        x_lo, x_hi = lo - 0.06 * (hi - lo), hi + 0.10 * (hi - lo)
        ax.axvspan(0, x_hi, color=SHADE, linewidth=0, zorder=0)
        ax.axhline(0, zorder=1, **ZERO_LINE)
        ax.axvline(0, zorder=1, **ZERO_LINE)
        for method in METHODS_WITH_PRED:
            rx, ry = block.loc[method], task.loc[method]
            ax.errorbar(rx["effect"], ry["effect"],
                        xerr=[[rx["effect"] - rx["ci_lower"]], [rx["ci_upper"] - rx["effect"]]],
                        yerr=[[ry["effect"] - ry["ci_lower"]], [ry["ci_upper"] - ry["effect"]]],
                        fmt="none", ecolor="black", elinewidth=DIAMOND["lw"],
                        capsize=DIAMOND["cap"], capthick=DIAMOND["lw"] * 0.8, zorder=3)
            ax.scatter(rx["effect"], ry["effect"], marker="D", s=DIAMOND["size"],
                       facecolor=to_rgba(METHOD_COLORS[method], DIAMOND["alpha"]),
                       edgecolor="black", linewidth=DIAMOND["edge_lw"], zorder=4)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel(X_LABEL[key], fontweight="bold")
        _facet_title(ax, FACET_TITLE[key])
        ax.xaxis.grid(True)
        ax.yaxis.grid(True)
    for ax in axes[:, 0]:
        ax.tick_params(labelleft=True)

    key_ax = axes[1, 2]
    key_ax.axis("off")
    handles = [Line2D([0], [0], marker="D", linestyle="none", markersize=4.6,
                      markerfacecolor=to_rgba(METHOD_COLORS[m], DIAMOND["alpha"]),
                      markeredgecolor="black", markeredgewidth=DIAMOND["edge_lw"],
                      label=METHOD_LABEL[m]) for m in METHODS_WITH_PRED]
    handles.append(Patch(facecolor=SHADE, edgecolor="none",
                         label="Image endpoint closer to\nthe reference than the Original"))
    key_ax.legend(handles=handles, loc="center left", frameon=False, fontsize=SMALL_FONTSIZE,
                  handletextpad=0.5, labelspacing=0.55, borderaxespad=0.0)
    label = fig.supylabel(TASK_LABEL, fontsize=9, fontweight="bold", multialignment="center")
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    # Centre the title on the scatters rather than on the canvas, whose bottom
    # also holds the x-axis titles.
    label.set_y((axes[1, 0].get_position().y0 + axes[0, 0].get_position().y1) / 2)
    save_figure(fig, out_dir / "cross_endpoint_fidelity_vs_task.pdf", tight_bbox=False)


def run(workspace: Path, split_csv: Path, cohorts):
    del split_csv, cohorts
    table_dir = workspace / "output" / "analysis" / "cross_endpoint"
    out_dir = workspace / "figure" / "cross_endpoint"

    print("\n=== cross_endpoint (Figure 6) panel ===")
    analysis = load_analysis(table_dir)
    fig_fidelity_vs_task(analysis, out_dir)
