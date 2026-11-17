#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Score CellViT nuclei agreement (DQ, SQ, PQ, Dice) between a condition's CellViT
JSONs and those of the paired destained-restained reference (desres).
Also records the number of reference nuclei and an explicit evaluation status.

The paired ROIs carry a residual Original -> desres translation after WSI
registration (analysis/registration_residual.py). The reference (desres)
contours are translated into the method/Original frame by the ROI's
(shift_dy, shift_dx), i.e. contour (x, y) -> (x + shift_dx, y + shift_dy), the
same convention as scipy.ndimage.shift(desres, (dy, dx)); all methods share the
Original's geometry, so one shift per ROI serves every method. Nuclei of either
side whose contour centroid falls outside the overlap of the two frames are
dropped (they have no possible counterpart), and nr_cell counts the reference
nuclei kept. A zero shift keeps every nucleus.

Missing method output is not conflated with an exception. A missing method JSON
with a positive reference cell count means that CellViT predicted no nuclei: it
is an evaluable all-zero result, and `nr_cell` keeps the number of reference
nuclei. Missing/empty reference output and evaluation exceptions are
non-evaluable and write blank metrics.

The script stops without writing when --roi_manifest lists no ROI, when
--gt_dir or --pred_dir holds no CellViT JSON of any manifest ROI (a wrong path,
not a result), or when no ROI ends with the status ok.

Outputs
----------
A CSV file with columns: case_id, x_coords, y_coords, DQ, SQ, PQ, DICE,
nr_cell, evaluable, status, error.

Status values
-------------
ok
    Reference and method JSONs were evaluated.
no_predicted_nuclei
    Reference contains nuclei but the method has no nuclei inside the overlap;
    evaluable as zero.
no_reference_nuclei / missing_reference_output / evaluation_error
    Non-evaluable; metric fields are blank rather than false zeros.

"""

# Packages import
import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# Filename parsing for the CellViT JSONs (identical stems in every condition folder)
GT_RE = re.compile(
    r'^(?P<case>(SDR_\d+|A_\d+|case\d+))_(?P<x>\d+)_(?P<y>\d+)_cells\.json$',
    re.IGNORECASE
)
ROIKey = Tuple[str, int, int]

# Define helper functions
# File name parsing
def extract_case_xy_from_gt_name(name: str) -> Tuple[str, int, int]:
    """Extract case_id, x, y from a CellViT filename like A_12_10500_12000_cells.json."""
    m = GT_RE.match(name)
    if not m:
        raise ValueError(f"Unrecognized CellViT filename: {name}")
    return m.group('case'), int(m.group('x')), int(m.group('y'))


def index_cellvit_jsons(root: Path) -> Dict[ROIKey, Path]:
    """Index CellViT JSONs by ROI key and reject ambiguous duplicates."""
    index: Dict[ROIKey, Path] = {}
    for path in sorted(root.rglob("*_cells.json")):
        key = extract_case_xy_from_gt_name(path.name)
        if key in index:
            raise ValueError(f"Duplicate CellViT ROI key {key}: {index[key]} and {path}")
        index[key] = path
    return index


def load_expected_keys(path: Path) -> List[ROIKey]:
    """Load the ROI keys (case_id, x_coord, y_coord) of a manifest."""
    df = pd.read_csv(path)
    required = ["case_id", "x_coord", "y_coord"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing ROI key columns {missing}")
    keys = [
        (str(case_id), int(x), int(y))
        for case_id, x, y in df[required].itertuples(index=False, name=None)
    ]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{path}: duplicate ROI keys")
    return sorted(keys)


def load_shifts(path: Path) -> Dict[ROIKey, Tuple[float, float]]:
    """(case_id, x, y) -> (shift_dy, shift_dx) from analysis/registration_residual.py."""
    sdf = pd.read_csv(path)
    return {(str(c), int(x), int(y)): (float(dy), float(dx))
            for c, x, y, dy, dx in sdf[["case_id", "x_coord", "y_coord", "shift_dy", "shift_dx"]]
            .itertuples(index=False)}

# Polygon loading
def load_cells_json(p: Path) -> List[np.ndarray]:
    """Load nuclei polygons from CellViT-style JSON."""
    with p.open('r') as f:
        data = json.load(f)
    cells = data.get('cells', [])
    polys = []
    for c in cells:
        contour = c.get('contour')
        if not contour:
            continue
        # CellViT-Plus-Plus writes `contour` in global ROI (3000 px) coordinates,
        # identical to the per-cell `centroid` field and to the GeoJSON that
        # QuPath overlays on the ROI image. `offset_global` (stored [row, col]) is
        # already applied, so the contour is used as written.
        poly = np.asarray(contour, dtype=np.float32)
        polys.append(poly)
    return polys

# Mask creation based on polygon
def masks_from_polygons(polys: List[np.ndarray], canvas_wh: Tuple[int, int]) -> np.ndarray:
    """Rasterize polygons to a labeled mask."""
    w, h = canvas_wh
    mask = np.zeros((h, w), dtype=np.int32)
    for idx, poly in enumerate(polys, start=1):
        if poly.size == 0:
            continue
        poly_i = np.round(poly).astype(np.int32)
        poly_i[:, 0] = np.clip(poly_i[:, 0], 0, w - 1)
        poly_i[:, 1] = np.clip(poly_i[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [poly_i], color=idx)
    return mask

# Evaluation metrics implementation
def compute_metrics(gt_mask: np.ndarray, pr_mask: np.ndarray, iou_thr: float = 0.5) -> Dict[str, float]:
    """Compute DQ, SQ, PQ, and Dice.

    Instances are matched from a single (gt_label, pr_label) co-occurrence
    histogram in O(pixels). Pairs with IoU >= iou_thr (0.5) are candidates.
    Above 0.5 each reference instance can match at most one predicted instance
    and vice versa, so the greedy descending-IoU walk is the unique matching;
    exact ties at 0.5 are resolved one-to-one by the walk order.
    """
    gt_flat = gt_mask.ravel()
    pr_flat = pr_mask.ravel()
    max_gt = int(gt_flat.max()) if gt_flat.size else 0
    max_pr = int(pr_flat.max()) if pr_flat.size else 0
    gt_area = np.bincount(gt_flat, minlength=max_gt + 1)
    pr_area = np.bincount(pr_flat, minlength=max_pr + 1)
    n_gt = int((gt_area[1:] > 0).sum())
    n_pr = int((pr_area[1:] > 0).sum())

    # Dice (binary overlap)
    both = (gt_flat > 0) & (pr_flat > 0)
    inter_bin = int(both.sum())
    denom = int(gt_area[1:].sum() + pr_area[1:].sum())
    dice = (2.0 * inter_bin / denom) if denom > 0 else 0.0

    if n_gt == 0 or n_pr == 0:
        return dict(DQ=0.0, SQ=0.0, PQ=0.0, DICE=dice)

    # Per-instance intersections via label co-occurrence counts over the overlap.
    g = gt_flat[both].astype(np.int64)
    p = pr_flat[both].astype(np.int64)
    keys, inter = np.unique(g * (max_pr + 1) + p, return_counts=True)
    gg = keys // (max_pr + 1)
    pp = keys % (max_pr + 1)
    iou = inter.astype(np.float64) / (gt_area[gg] + pr_area[pp] - inter)

    # Greedy match in descending IoU, at most one instance used on each side.
    sel = iou >= iou_thr
    gg, pp, ii = gg[sel], pp[sel], iou[sel]
    order = np.argsort(-ii, kind='stable')
    used_g: set = set()
    used_p: set = set()
    matched: List[float] = []
    for idx in order:
        a = int(gg[idx])
        b = int(pp[idx])
        if a in used_g or b in used_p:
            continue
        used_g.add(a)
        used_p.add(b)
        matched.append(float(ii[idx]))
    tp = len(matched)
    sq = float(np.mean(matched)) if tp > 0 else 0.0
    fp = n_pr - tp
    fn = n_gt - tp
    dq = tp / (tp + 0.5 * fp + 0.5 * fn)
    pq = dq * sq

    return dict(DQ=dq, SQ=sq, PQ=pq, DICE=dice)

def apply_residual_shift(gt_polys: List[np.ndarray], pr_polys: List[np.ndarray],
                         dy: float, dx: float, size: int):
    """Translate reference contours by (dx, dy) and keep both sides inside the overlap."""
    if dy == 0 and dx == 0:
        return gt_polys, pr_polys
    y0, y1 = math.ceil(max(dy, 0.0)), size + math.floor(min(dy, 0.0))
    x0, x1 = math.ceil(max(dx, 0.0)), size + math.floor(min(dx, 0.0))
    offset = np.array([dx, dy], dtype=np.float32)

    def inside(poly: np.ndarray) -> bool:
        cx, cy = poly.mean(axis=0)
        return x0 <= cx < x1 and y0 <= cy < y1

    gt = [p + offset for p in gt_polys]
    return [p for p in gt if inside(p)], [p for p in pr_polys if inside(p)]


# Per-file worker routine
def evaluate_pair(args) -> Tuple:
    """
    Compute metrics for one ROI.
    Returns:
      (case_id, x, y, DQ, SQ, PQ, DICE, nr_cell,
       evaluable, status, error)
    """
    case_id, x, y, gt_json, pred_json, tile_size, dy, dx = args
    nan = float("nan")
    if gt_json is None:
        return (
            case_id, x, y, nan, nan, nan, nan, None,
            False, "missing_reference_output", "reference_json_absent",
        )
    nr_cell: Optional[int] = None
    try:
        gt_polys = load_cells_json(gt_json)
        pr_polys = load_cells_json(pred_json) if pred_json is not None else []
        # reference contours into the method frame, both sides cut to the overlap
        gt_polys, pr_polys = apply_residual_shift(gt_polys, pr_polys, dy, dx, tile_size)
        nr_cell = int(len(gt_polys))  # reference nuclei inside the overlap
        if nr_cell == 0:
            return (
                case_id, x, y, nan, nan, nan, nan, 0,
                False, "no_reference_nuclei", "",
            )

        if pred_json is None:
            return (
                case_id, x, y, 0.0, 0.0, 0.0, 0.0, nr_cell,
                True, "no_predicted_nuclei", "prediction_json_absent",
            )

        W = H = tile_size
        gt_mask = masks_from_polygons(gt_polys, (W, H))
        pr_mask = masks_from_polygons(pr_polys, (W, H))
        m = compute_metrics(gt_mask, pr_mask, iou_thr=0.5)
        status = "ok" if pr_polys else "no_predicted_nuclei"
        return (
            case_id, x, y, m["DQ"], m["SQ"], m["PQ"], m["DICE"], nr_cell,
            True, status, "",
        )
    except Exception as exc:
        return (
            case_id, x, y, nan, nan, nan, nan, nr_cell,
            False, "evaluation_error", f"{type(exc).__name__}:{exc}",
        )

# Define main executable
def main():
    ap = argparse.ArgumentParser(description="CellViT nuclei agreement (DQ, SQ, PQ, Dice) of a condition's CellViT JSONs with those of the paired destained-restained reference (desres), with the reference nuclei count per ROI.")
    ap.add_argument("--gt_dir", required=True, help="Path to the paired-reference (desres) CellViT JSON folder.")
    ap.add_argument("--pred_dir", required=True, help="Path to the condition's (Original or normaliser) CellViT JSON folder.")
    ap.add_argument("--out_csv", required=True, help="Output CSV path.")
    ap.add_argument("--roi_manifest", required=True,
                    help="ROI list (case_id, x_coord, y_coord); a row is written per ROI, also when the reference JSON is absent.")
    ap.add_argument("--shift_csv", required=True,
                    help="Per-ROI residual shift table (analysis/registration_residual.py); "
                         "reference contours are translated by (shift_dx, shift_dy).")
    ap.add_argument("--tile_size", type=int, default=3000, help="Tile size (default 3000).")
    ap.add_argument("--workers", type=int, default=min(32, cpu_count()),
                    help="Parallel workers (default: min(32, CPU count)).")
    args = ap.parse_args()

    gt_dir, pred_dir, out_csv = Path(args.gt_dir), Path(args.pred_dir), Path(args.out_csv)

    gt_index = index_cellvit_jsons(gt_dir)
    pred_index = index_cellvit_jsons(pred_dir)
    expected_keys = load_expected_keys(Path(args.roi_manifest))
    if not expected_keys:
        raise SystemExit(f"--roi_manifest: no ROI listed in {args.roi_manifest}. Nothing written.")
    for option, folder, index in (("--gt_dir", gt_dir, gt_index), ("--pred_dir", pred_dir, pred_index)):
        if not any(key in index for key in expected_keys):
            raise SystemExit(f"{option}: no *_cells.json of a manifest ROI under {folder}. Nothing written.")
    shifts = load_shifts(Path(args.shift_csv))
    missing = [key for key in expected_keys if key not in shifts]
    if missing:
        raise KeyError(f"{args.shift_csv} has no residual shift for {len(missing)} ROIs, e.g. {missing[0]}")
    work = [
        (
            case_id, x, y,
            gt_index.get((case_id, x, y)),
            pred_index.get((case_id, x, y)),
            args.tile_size,
            *shifts[(case_id, x, y)],
        )
        for case_id, x, y in expected_keys
    ]
    rows = []

    with Pool(processes=args.workers) as pool:
        for row in tqdm(
            pool.imap_unordered(evaluate_pair, work, chunksize=8),
            total=len(work),
            desc="Evaluating",
            unit="tile",
        ):
            rows.append(row)

    if not any(row[9] == "ok" for row in rows):
        found = ", ".join(sorted({row[9] for row in rows}))
        example = next((f", e.g. {row[10]}" for row in rows if row[9] == "evaluation_error"), "")
        raise SystemExit(f"No ROI has the status ok (found: {found}{example}). Nothing written.")
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "case_id", "x_coords", "y_coords", "DQ", "SQ", "PQ", "DICE",
            "nr_cell", "evaluable", "status", "error",
        ])
        for r in rows:
            def metric(value):
                return f"{value:.5f}" if np.isfinite(value) else ""
            w.writerow([
                r[0], r[1], r[2],
                metric(r[3]), metric(r[4]), metric(r[5]), metric(r[6]),
                "" if r[7] is None else r[7],
                r[8], r[9], r[10],
            ])

    print(f"Wrote {len(rows)} rows → {out_csv}")

if __name__ == "__main__":
    main()
