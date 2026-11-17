"""
Shared matplotlib styling for FadeBench paper figures.

Style:
  - Arial (or metric-compatible substitute — Liberation Sans on Linux)
  - PDF vector output, embedded fonts

Use:
    from analysis._plot_style import apply_paper_style, METHOD_COLORS, METHOD_LABEL
    apply_paper_style()
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns


# Method order used everywhere — keeps colour mapping consistent across figures.
METHOD_ORDER = [
    "original", "desres",
    "reinhard", "macenko", "vahadane",
    "pix2pix", "stainnet",
]

# Stable colour mapping.
_palette = sns.color_palette("tab10", len(METHOD_ORDER))
METHOD_COLORS = {m: _palette[i] for i, m in enumerate(METHOD_ORDER)}

# Pretty labels for axes / legends.
METHOD_LABEL = {
    "original": "Original",
    "reinhard": "Reinhard",
    "macenko":  "Macenko",
    "vahadane": "Vahadane",
    "pix2pix":  "Pix2Pix",
    "stainnet": "StainNet",
}


def apply_paper_style():
    """Apply the project's paper-figure rcParams. Call once at script start."""
    # Prefer Arial → Liberation Sans → Nimbus Sans → FreeSans → DejaVu Sans
    plt.rcParams.update({
        "font.family":       "sans-serif",
        "font.sans-serif":   ["Arial", "Liberation Sans", "Nimbus Sans",
                              "FreeSans", "DejaVu Sans"],
        "font.size":         9,
        "axes.titlesize":    9,
        "axes.labelsize":    9,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "legend.fontsize":   8,
        "figure.dpi":        300,
        "savefig.dpi":       300,
        "pdf.fonttype":      42,   # TrueType — editable in Illustrator
        "ps.fonttype":       42,
        "svg.fonttype":      "none",
        "axes.unicode_minus": False,  # use ASCII hyphen-minus (Liberation Sans renders it reliably)
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.linestyle":    ":",
        "grid.color":        "gainsboro",
        "grid.linewidth":    0.6,
        "axes.axisbelow":    True,
    })

