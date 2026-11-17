#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Figure 2 panel a: three example ROIs with their ROI-level ΔE00 labels.

Panel a shows one ROI per cohort (rows) under the paired destained-restained
reference, the faded Original and the five normalisers (columns). The images show
a full-tissue 1,000 x 1,000 pixel window of each ROI, reduced to 500 x 500 pixels
(``figure/qualitative_candidates/<id>_<case_id>_<x>_<y>/crop1k_<i>_<condition>.png``,
<id> being the crop folder id in SAMPLES). The printed
values are ROI-level, not window-level: each is the registered tissue-masked ΔE00
of the whole ROI against its paired reference, read from the canonical
``output/analysis/delta_e_registered/delta_e_<condition>.csv``. The reference
tile is labelled "Paired reference" and carries no value.

The PDF holds only the tiles and their labels (bottom-right, on a grey box); the
column titles, row labels and panel letter are set in Illustrator, in the blank
top and left margins of the 170 mm canvas. Tiles are embedded as JPEG (quality
97, no chroma subsampling): lossless encodings shrink this H&E texture by only
about 5%, while this halves the file at a per-pixel CIEDE2000 error below 1 on
average and a tile-mean colour shift below 0.05.

Outputs
  output/analysis/delta_e_registered/fig2a_panel_labels.csv  the 18 labels with
      the applied residual shift
  figure/colour_fidelity/qualitative_examples.pdf  the 3 x 7 panel (170 mm wide)
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

SAMPLES = [  # (label, cohort, crop folder id, case, x, y)
    ("Sample A (cohort 1)", "Cohort 1", "sdr1", "SDR_7", 37500, 46500),
    ("Sample B (cohort 2)", "Cohort 2", "cand6", "A_8", 81000, 57000),
    ("Sample C (cohort 3)", "Cohort 3", "R2", "case03", 13500, 19500),
]
CONDITIONS = ["desres", "original", "reinhard", "macenko", "vahadane", "pix2pix", "stainnet"]
SCORED = CONDITIONS[1:]
PANEL_WIDTH = 170 / 25.4  # the Figure 2 row width (panels b-e), at printed size
LEFT_MARGIN, TOP_MARGIN = 0.42, 0.30  # in, blank for the row labels and column titles
LABEL_MIN_PT = 7.0  # printed size; the tile-derived size falls just below it at 170 mm
KEY = ["case_id", "x_coord", "y_coord"]
JPEG_QUALITY = 97
# Label geometry as fractions of the tile side:
# text em, baseline height, box height and the horizontal padding.
LABEL_EM, LABEL_BASELINE, LABEL_BOX, LABEL_PAD = 0.109, 0.0265, 0.1106, 0.0044
LABEL_FACE = "#C9CACA"


def build_labels(workspace: Path) -> pd.DataFrame:
    """One row per scored tile; ``value`` keeps full precision for the printed label."""
    reg = workspace / "output" / "analysis" / "delta_e_registered"
    keys = pd.DataFrame([(s[3], s[4], s[5]) for s in SAMPLES], columns=KEY)
    rows = []
    for condition in SCORED:
        new = pd.read_csv(reg / f"delta_e_{condition}.csv").merge(keys, on=KEY)
        if len(new) != len(SAMPLES):
            raise RuntimeError(f"{condition}: an example ROI is missing from the canonical ΔE00 table")
        for sample, _, _, case, x, y in SAMPLES:
            r = new.loc[new["case_id"].eq(case) & new["x_coord"].eq(x) & new["y_coord"].eq(y)].iloc[0]
            rows.append({"sample": sample, "case_id": case, "x_coord": x, "y_coord": y,
                         "condition": condition,
                         "delta_e00_registered": round(float(r["delta_e_mean"]), 2),
                         "shift_dy": float(r["shift_dy"]), "shift_dx": float(r["shift_dx"]),
                         "shift_status": r["shift_status"], "value": float(r["delta_e_mean"])})
    return pd.DataFrame(rows).sort_values(["sample", "condition"]).reset_index(drop=True)


def _label(fig, ax, text: str, fontsize: float, scale: float) -> None:
    """Black bold text flush with the tile's bottom-right corner on an opaque grey box;
    ``scale`` grows the box with text enlarged beyond the tile-derived size."""
    pad, baseline, box_height = LABEL_PAD * scale, LABEL_BASELINE * scale, LABEL_BOX * scale
    t = ax.text(1 - pad, baseline, text, transform=ax.transAxes, ha="right",
                va="baseline", fontsize=fontsize, fontweight="bold", color="black", zorder=3)
    box = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
    x0 = box.x0 - pad
    ax.add_patch(Rectangle((x0, 0), 1 - x0, box_height, transform=ax.transAxes, facecolor=LABEL_FACE,
                           edgecolor="none", zorder=2, clip_on=False))


def _embed_jpeg(pdf: bytes, jpegs: dict[int, bytes]) -> bytes:
    """Swap each placeholder image for its tile's JPEG and rewrite the xref.

    Placeholder k is a 1-pixel-high image k pixels wide, so its width names the
    tile whatever colour encoding matplotlib picks. Each JPEG is encoded upside
    down because matplotlib's PDF backend stores image rows bottom-up.
    """
    xref_at = int(re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", pdf).group(1))
    lines = pdf[xref_at:].split(b"\n")
    count = int(lines[1].split()[1])
    entries = [line.split() for line in lines[2:2 + count]]
    offsets = {i: int(e[0]) for i, e in enumerate(entries) if e[2] == b"n"}
    order = sorted(offsets, key=offsets.get)
    out = bytearray(pdf[:offsets[order[0]]])
    new_offsets, swapped = {}, 0
    for k, num in enumerate(order):
        end = offsets[order[k + 1]] if k + 1 < len(order) else xref_at
        seg = pdf[offsets[num]:end]
        start = seg.find(b"stream")
        placeholder = re.search(rb"/Subtype /Image /Width (\d+) /Height 1\s", seg[:max(start, 0)])
        if placeholder:
            jpeg = jpegs[int(placeholder.group(1))]
            width, height = Image.open(io.BytesIO(jpeg)).size
            seg = (f"{num} 0 obj\n<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
                   f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpeg)} >>\n"
                   f"stream\n").encode() + jpeg + b"\nendstream\nendobj\n"
            swapped += 1
        new_offsets[num] = len(out)
        out += seg
    if swapped != len(jpegs):
        raise RuntimeError(f"replaced {swapped} of {len(jpegs)} tile images")
    xref = bytearray(b"xref\n0 %d\n" % count)
    for i, e in enumerate(entries):
        xref += (b"%010d 00000 n \n" % new_offsets[i]) if i in new_offsets else (b" ".join(e) + b" \n")
    trailer = pdf[pdf.index(b"trailer", xref_at):pdf.index(b"startxref", xref_at)]
    return bytes(out + b"\n" * (not out.endswith(b"\n")) + xref) + trailer + b"startxref\n%d\n%%%%EOF\n" % (
        len(out) + (not out.endswith(b"\n")))


def fig_qualitative(workspace: Path, labels: pd.DataFrame, path: Path) -> None:
    with plt.rc_context({"mathtext.fontset": "custom", "mathtext.bf": "sans:bold"}):
        _draw_qualitative(workspace, labels, path)


def _draw_qualitative(workspace: Path, labels: pd.DataFrame, path: Path) -> None:
    crops = workspace / "figure" / "qualitative_candidates"
    tile = (PANEL_WIDTH - LEFT_MARGIN - 0.02) / len(CONDITIONS)
    fig = plt.figure(figsize=(PANEL_WIDTH, tile * len(SAMPLES) + TOP_MARGIN + 0.02))
    left, top = LEFT_MARGIN / PANEL_WIDTH, 1 - TOP_MARGIN / fig.get_figheight()
    w = tile / PANEL_WIDTH
    h = tile / fig.get_figheight()
    natural = LABEL_EM * tile * 0.98 * 72
    fontsize = max(LABEL_MIN_PT, natural)
    scale = fontsize / natural
    jpegs = {}
    for row, (sample, _, folder, case, x, y) in enumerate(SAMPLES):
        folder_path = crops / f"{folder}_{case}_{x}_{y}"
        for col, condition in enumerate(CONDITIONS):
            ax = fig.add_axes([left + col * w, top - (row + 1) * h, w * 0.98, h * 0.98])
            image = Image.open(folder_path / f"crop1k_{col + 1}_{condition}.png").convert("RGB")
            code = len(jpegs) + 1
            buffer = io.BytesIO()
            Image.fromarray(np.asarray(image)[::-1]).save(buffer, "JPEG", quality=JPEG_QUALITY,
                                                          subsampling=0, optimize=True)
            jpegs[code] = buffer.getvalue()
            ax.imshow(np.zeros((1, code, 3), np.uint8), interpolation="none",
                      extent=(0, image.width, image.height, 0))
            ax.set_axis_off()
            if condition == "desres":
                _label(fig, ax, "Paired reference", fontsize, scale)
            else:
                value = labels.loc[labels["sample"].eq(sample) & labels["condition"].eq(condition),
                                   "value"].iloc[0]
                _label(fig, ax, rf"$\mathbf{{\Delta E_{{00}}}}$ = {value:.1f}", fontsize, scale)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf")
    plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_embed_jpeg(buffer.getvalue(), jpegs))
    print(f"  -> {path.relative_to(path.parents[1])}")


def run(workspace: Path, split_csv: Path, cohorts):
    del split_csv, cohorts
    manifest = pd.read_csv(workspace / "metadata" / "roi_eligibility_manifest.csv")
    core = manifest.loc[manifest["eligible_core"].astype(bool), KEY]
    for _, _, _, case, x, y in SAMPLES:
        if not ((core["case_id"] == case) & (core["x_coord"] == x) & (core["y_coord"] == y)).any():
            raise RuntimeError(f"example ROI {case}_{x}_{y} is not in eligible_core")
    labels = build_labels(workspace)
    out_csv = workspace / "output" / "analysis" / "delta_e_registered" / "fig2a_panel_labels.csv"
    labels.drop(columns="value").to_csv(out_csv, index=False)
    print("\n=== qualitative examples (Figure 2a) ===")
    print(f"  -> {out_csv.relative_to(workspace)}")
    fig_qualitative(workspace, labels, workspace / "figure" / "colour_fidelity" / "qualitative_examples.pdf")
