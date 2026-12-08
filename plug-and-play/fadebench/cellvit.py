"""CellViT nucleus-segmentation agreement with the reference.

Per ROI, the nuclei CellViT found in one condition (the faded ``original`` or a
normalisation method) are compared with the nuclei it found in the paired
``reference``: detection quality (DQ), segmentation quality (SQ), panoptic
quality (PQ = DQ x SQ) and the binary Dice overlap, together with the number
of reference nuclei (``nr_cell``) and an explicit evaluation status.

Residual shift. The paired ROIs may keep a small translation after slide
registration (``shift/residual_shift.csv``, columns ``shift_dy`` and
``shift_dx``). The reference contours are moved into the condition's frame,
contour (x, y) -> (x + shift_dx, y + shift_dy), the convention of
``scipy.ndimage.shift(reference, (dy, dx))``. Every condition shares the
original's geometry, so one shift per ROI serves all of them. Nuclei of either
side whose contour centroid falls outside the overlap of the two frames are
dropped, and ``nr_cell`` counts the reference nuclei kept. A zero shift keeps
every nucleus.

Missing output. A missing condition JSON with a positive reference count means
CellViT found no nuclei: the ROI is evaluable with all metrics zero (status
``no_predicted_nuclei``). A missing reference JSON, a reference without nuclei
inside the overlap and an exception are not evaluable and leave the metrics
blank.

Status values: ``ok``, ``no_predicted_nuclei`` (evaluable), and
``no_reference_nuclei``, ``missing_reference_output``, ``evaluation_error``
(not evaluable).

Summaries (:func:`summarise_cellvit`) read the per-ROI tables on the
``eligible_cellvit`` ROIs of the eligibility manifest. A ``no_predicted_nuclei``
ROI is kept as an evaluable zero and also reported as a no-detection rate.
Estimates are the equal-WSI mean (mean of per-slide means) and the ROI-weighted
mean (pooled per-ROI mean), each with a 2,000-draw slide-cluster bootstrap 95%
interval.

Layout under ``--out OUT``::

    eligibility/common_eligible_rois.csv     ROIs to score (read)
    eligibility/roi_eligibility_manifest.csv eligible_cellvit, severity_quartile, group (read)
    shift/residual_shift.csv                 residual shift per ROI (read)
    cellvit/cellvit_<condition>_roi.csv      per-ROI agreement (written)
    cellvit/cellvit_*.csv                    summaries (written)
    cellvit/by_group/<table>_<group>.csv     per-group summaries (written with a slides table)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd

from fadebench.layout import (
    BASELINE,
    REFERENCE,
    ROI_KEY,
    assign_groups,
    read_slides,
    resolve_methods,
)

try:  # progress bar when available; the results do not depend on it
    from tqdm import tqdm as _progress
except ImportError:  # pragma: no cover
    def _progress(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable

ROIKey = Tuple[str, int, int]
SlidesArg = Union[None, str, Path, pd.DataFrame]

STEP_DIR = "cellvit"
ELIGIBILITY_DIR = "eligibility"
SHIFT_DIR = "shift"
CORE_LIST = "common_eligible_rois.csv"
MANIFEST = "roi_eligibility_manifest.csv"
SHIFT_TABLE = "residual_shift.csv"
GROUP_DIR = "by_group"

TILE_SIZE = 3000
IOU_THRESHOLD = 0.5
CELLS_SUFFIX = "_cells.json"
_CELLS_RE = re.compile(
    r"^(?P<case>.+?)_(?P<x>\d+)_(?P<y>\d+)_cells\.json$",
    re.IGNORECASE,
)
ROI_COLUMNS = [
    "case_id", "x_coords", "y_coords", "DQ", "SQ", "PQ", "DICE",
    "nr_cell", "evaluable", "status", "error",
]

BOOTSTRAP_REPS = 2_000
BOOTSTRAP_SEED = 20_260_727
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]
METRICS = ["PQ", "DQ", "SQ"]
EVALUABLE_STATUS = {"ok", "no_predicted_nuclei"}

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
GROUP_TABLES = ["baseline_by_slide", "recovery_by_slide", "recovery_overall",
                "decomposition", "no_detection"]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def cellvit_table_path(out_dir: Path, condition: str) -> Path:
    """Per-ROI agreement table of one condition: OUT/cellvit/cellvit_<condition>_roi.csv."""
    stem = f"cellvit_{condition}_roi"
    if stem in TABLE_FILENAMES.values():
        raise ValueError(f"Condition name {condition!r} clashes with the summary table {stem}.csv")
    return Path(out_dir) / STEP_DIR / f"{stem}.csv"


# ---------------------------------------------------------------------------
# Inputs of the per-ROI step
# ---------------------------------------------------------------------------
def parse_cells_name(name: str) -> ROIKey:
    """Return (case_id, x, y) of a CellViT file name ``<case_id>_<x>_<y>_cells.json``."""
    match = _CELLS_RE.match(name)
    if not match:
        raise ValueError(f"Unrecognized CellViT filename: {name}")
    return match.group("case"), int(match.group("x")), int(match.group("y"))


def index_cellvit_jsons(root: Path) -> Dict[ROIKey, Path]:
    """Index the ``*_cells.json`` files under root (any depth) by ROI key; reject duplicates."""
    index: Dict[ROIKey, Path] = {}
    for path in sorted(Path(root).rglob(f"*{CELLS_SUFFIX}")):
        key = parse_cells_name(path.name)
        if key in index:
            raise ValueError(f"Duplicate CellViT ROI key {key}: {index[key]} and {path}")
        index[key] = path
    return index


def load_roi_keys(path: Path) -> List[ROIKey]:
    """Load the ROI keys (case_id, x_coord, y_coord) of an ROI list, sorted."""
    df = pd.read_csv(path, dtype={"case_id": str})
    missing = [column for column in ROI_KEY if column not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing ROI key columns {missing}")
    keys = [
        (str(case_id), int(x), int(y))
        for case_id, x, y in df[ROI_KEY].itertuples(index=False, name=None)
    ]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{path}: duplicate ROI keys")
    return sorted(keys)


def load_shifts(path: Path) -> Dict[ROIKey, Tuple[float, float]]:
    """(case_id, x, y) -> (shift_dy, shift_dx) from the residual shift table."""
    sdf = pd.read_csv(path, dtype={"case_id": str})
    return {(str(c), int(x), int(y)): (float(dy), float(dx))
            for c, x, y, dy, dx in sdf[["case_id", "x_coord", "y_coord", "shift_dy", "shift_dx"]]
            .itertuples(index=False)}


# ---------------------------------------------------------------------------
# Per-ROI agreement
# ---------------------------------------------------------------------------
def load_cells_json(p: Path) -> List[np.ndarray]:
    """Load the nucleus contours of a CellViT JSON (``cells[*].contour``, ROI pixel coordinates)."""
    with Path(p).open("r") as f:
        data = json.load(f)
    cells = data.get("cells", [])
    polys = []
    for c in cells:
        contour = c.get("contour")
        if not contour:
            continue
        # The contour is in ROI pixel coordinates, as the per-cell centroid, and is used as written.
        poly = np.asarray(contour, dtype=np.float32)
        polys.append(poly)
    return polys


def masks_from_polygons(polys: List[np.ndarray], canvas_wh: Tuple[int, int]) -> np.ndarray:
    """Rasterise polygons to a labelled mask (label i for the i-th polygon, from 1)."""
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


def compute_metrics(gt_mask: np.ndarray, pr_mask: np.ndarray,
                    iou_thr: float = IOU_THRESHOLD) -> Dict[str, float]:
    """Compute DQ, SQ, PQ and Dice of a predicted labelled mask against a reference one.

    Instances are matched from a single (reference label, predicted label)
    co-occurrence histogram. Pairs with IoU >= iou_thr are candidates; above 0.5
    each instance can match at most one instance of the other side, so the
    greedy walk in descending IoU is the unique matching, and exact ties at 0.5
    are resolved one-to-one by the walk order.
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
    order = np.argsort(-ii, kind="stable")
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
                         dy: float, dx: float, size: int
                         ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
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


def evaluate_pair(args: Tuple[Any, ...]) -> Tuple[Any, ...]:
    """Score one ROI.

    args = (case_id, x, y, reference_json or None, condition_json or None,
    tile_size, shift_dy, shift_dx). Returns (case_id, x, y, DQ, SQ, PQ, DICE,
    nr_cell, evaluable, status, error).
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
        # reference contours into the condition frame, both sides cut to the overlap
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
        m = compute_metrics(gt_mask, pr_mask, iou_thr=IOU_THRESHOLD)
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


def evaluate_condition(reference_index: Dict[ROIKey, Path],
                       condition_index: Dict[ROIKey, Path],
                       roi_keys: Sequence[ROIKey],
                       shifts: Dict[ROIKey, Tuple[float, float]],
                       tile_size: int = TILE_SIZE,
                       workers: int = 1,
                       desc: str = "Evaluating") -> List[Tuple[Any, ...]]:
    """Score every ROI of roi_keys for one condition; rows sorted by ROI key."""
    work = [
        (
            case_id, x, y,
            reference_index.get((case_id, x, y)),
            condition_index.get((case_id, x, y)),
            tile_size,
            *shifts[(case_id, x, y)],
        )
        for case_id, x, y in roi_keys
    ]
    rows: List[Tuple[Any, ...]] = []
    if workers > 1:
        with Pool(processes=workers) as pool:
            for row in _progress(pool.imap_unordered(evaluate_pair, work, chunksize=8),
                                 total=len(work), desc=desc, unit="tile"):
                rows.append(row)
    else:
        for row in _progress(map(evaluate_pair, work), total=len(work), desc=desc, unit="tile"):
            rows.append(row)
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return rows


def _require_ok(rows: Sequence[Tuple[Any, ...]], condition: str) -> None:
    """Stop when no ROI of a condition has the status ok."""
    if not any(row[9] == "ok" for row in rows):
        found = ", ".join(sorted({row[9] for row in rows}))
        example = next((f", e.g. {row[10]}" for row in rows if row[9] == "evaluation_error"), "")
        raise SystemExit(f"{condition}: no ROI has the status ok (found: {found}{example}). "
                         "Nothing written.")


def rows_to_frame(rows: Sequence[Tuple[Any, ...]]) -> pd.DataFrame:
    """Per-ROI rows as a DataFrame with the table's columns (nr_cell nullable)."""
    frame = pd.DataFrame(list(rows), columns=ROI_COLUMNS)
    frame["nr_cell"] = pd.array([r[7] for r in rows], dtype="Int64")
    for column in ["DQ", "SQ", "PQ", "DICE"]:
        frame[column] = frame[column].astype(float)
    frame["evaluable"] = frame["evaluable"].astype(bool)
    return frame


def write_condition_table(rows: Sequence[Tuple[Any, ...]], path: Path) -> None:
    """Write per-ROI rows: metrics with 5 decimals, blank when not finite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    def metric(value: float) -> str:
        return f"{value:.5f}" if np.isfinite(value) else ""

    with temporary.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(ROI_COLUMNS)
        for r in rows:
            w.writerow([
                r[0], r[1], r[2],
                metric(r[3]), metric(r[4]), metric(r[5]), metric(r[6]),
                "" if r[7] is None else r[7],
                r[8], r[9], r[10],
            ])
    temporary.replace(path)


def run_cellvit(cellvit_root: Path, out_dir: Path,
                methods: Optional[Sequence[str]] = None,
                tile_size: int = TILE_SIZE,
                workers: int = 1,
                roi_list: Optional[Path] = None,
                shift_csv: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Score the original and every method against the reference; write the per-ROI tables.

    The ROIs are those of ``OUT/eligibility/common_eligible_rois.csv`` (or
    roi_list); a row is written per ROI, also when the reference JSON is
    absent. Every input is checked before anything is scored, and nothing is
    written unless every condition has at least one ROI with the status ok.
    Returns condition -> per-ROI DataFrame.
    """
    cellvit_root = Path(cellvit_root)
    out_dir = Path(out_dir)
    if not (cellvit_root / REFERENCE).is_dir():
        raise SystemExit(f"No CellViT reference folder {cellvit_root / REFERENCE}. Nothing written.")
    methods = resolve_methods(cellvit_root, methods)
    conditions = [BASELINE, *methods]
    paths = {condition: cellvit_table_path(out_dir, condition) for condition in conditions}

    roi_list = Path(roi_list) if roi_list is not None else out_dir / ELIGIBILITY_DIR / CORE_LIST
    shift_csv = Path(shift_csv) if shift_csv is not None else out_dir / SHIFT_DIR / SHIFT_TABLE
    for label, path in (("ROI list", roi_list), ("residual shift table", shift_csv)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} {path}")
    roi_keys = load_roi_keys(roi_list)
    if not roi_keys:
        raise SystemExit(f"{roi_list}: no ROI listed. Nothing written.")
    shifts = load_shifts(shift_csv)
    missing = [key for key in roi_keys if key not in shifts]
    if missing:
        raise KeyError(f"{shift_csv} has no residual shift for {len(missing)} ROIs, e.g. {missing[0]}")

    indexes: Dict[str, Dict[ROIKey, Path]] = {}
    for condition in [REFERENCE, *conditions]:
        folder = cellvit_root / condition
        if not folder.is_dir():
            raise FileNotFoundError(f"No CellViT folder {folder}. Nothing written.")
        index = index_cellvit_jsons(folder)
        if not any(key in index for key in roi_keys):
            raise SystemExit(f"{folder}: no *{CELLS_SUFFIX} of a listed ROI. Nothing written.")
        indexes[condition] = index

    results: Dict[str, List[Tuple[Any, ...]]] = {}
    for condition in conditions:
        rows = evaluate_condition(indexes[REFERENCE], indexes[condition], roi_keys, shifts,
                                  tile_size=tile_size, workers=workers, desc=condition)
        _require_ok(rows, condition)
        results[condition] = rows
        absent = sum(1 for row in rows if row[-2] == "no_predicted_nuclei" and row[-1] == "prediction_json_absent")
        if absent:
            print(f"[cellvit] {condition}: {absent} of {len(rows)} ROIs have no CellViT file and are "
                  "scored as having no nuclei (check that CellViT ran on every ROI)")

    for condition, rows in results.items():
        write_condition_table(rows, paths[condition])
        print(f"Wrote {len(rows)} rows -> {paths[condition]}")
    return {condition: rows_to_frame(rows) for condition, rows in results.items()}


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def _cluster_draws(n_slides: int, seed: int, n_reps: int = BOOTSTRAP_REPS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_slides, size=(n_reps, n_slides))


def _atomic_write_table(df: pd.DataFrame, path: Path, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary, index=False, float_format="%.8f")
    temporary.replace(path)
    print(f"  -> {path.relative_to(root)}")


def _as_slides(slides: SlidesArg) -> Optional[pd.DataFrame]:
    """Slides table from a path or a DataFrame (columns case_id, group)."""
    if slides is None:
        return None
    if not isinstance(slides, pd.DataFrame):
        return read_slides(Path(slides))
    missing = {"case_id", "group"} - set(slides.columns)
    if missing:
        raise ValueError(f"The slides table lacks the column(s) {sorted(missing)}")
    frame = slides[["case_id", "group"]].astype(str)
    if frame["case_id"].duplicated().any():
        raise ValueError("The slides table lists a case_id more than once")
    return frame


def read_manifest(out_dir: Path) -> pd.DataFrame:
    """Read OUT/eligibility/roi_eligibility_manifest.csv; fail if it has not been built."""
    path = Path(out_dir) / ELIGIBILITY_DIR / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the eligibility step first.")
    manifest = pd.read_csv(path, dtype={"case_id": str, "group": str})
    required = {*ROI_KEY, "eligible_core"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Eligibility manifest is missing columns: {missing}")
    if manifest.duplicated(ROI_KEY).any():
        raise ValueError("Eligibility manifest contains duplicate ROI keys")
    return manifest


def load_cellvit_agreement(out_dir: Path, methods: Sequence[str],
                           slides: SlidesArg = None) -> pd.DataFrame:
    """Long table of the per-ROI metrics on the eligible_cellvit ROIs, one row per ROI and condition.

    The group of each ROI comes from the slides table when one is given, else
    from the manifest's ``group`` column. Methods carry recovery_<metric> =
    method minus original.
    """
    out_dir = Path(out_dir)
    methods = list(methods)
    conditions = [BASELINE, *methods]
    slides_df = _as_slides(slides)
    manifest = read_manifest(out_dir)
    if "eligible_cellvit" not in manifest.columns:
        raise ValueError(
            "Eligibility manifest lacks 'eligible_cellvit'. Run the eligibility step "
            "after the cellvit step first."
        )
    if slides_df is not None:
        manifest = manifest.copy()
        manifest["group"] = ""
    required = [*ROI_KEY, "group", "severity_quartile", "eligible_cellvit"]
    missing = [c for c in required if c not in manifest.columns]
    if missing:
        raise ValueError(f"Eligibility manifest is missing {missing}")

    eligible = manifest.loc[
        manifest["eligible_cellvit"].astype(bool),
        required,
    ].copy()
    if eligible.empty:
        raise SystemExit("cellvit summaries: the manifest holds no eligible_cellvit ROI. "
                         "Nothing written.")
    eligible["case_id"] = eligible["case_id"].astype(str)
    if slides_df is not None:
        eligible["group"] = assign_groups(eligible["case_id"], slides_df)
    for column in ["x_coord", "y_coord"]:
        eligible[column] = pd.to_numeric(eligible[column], errors="raise").astype(int)
    eligible = eligible.sort_values(ROI_KEY).reset_index(drop=True)
    expected_index = pd.MultiIndex.from_frame(eligible[ROI_KEY])
    if expected_index.has_duplicates:
        raise ValueError("eligible_cellvit contains duplicate ROI keys")

    wide = eligible.copy()
    status = {}
    for method in conditions:
        path = cellvit_table_path(out_dir, method)
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, dtype={"case_id": str}).rename(
            columns={"x_coords": "x_coord", "y_coords": "y_coord"}
        )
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

    common = [*ROI_KEY, "group", "severity_quartile"]
    rows = []
    for method in conditions:
        frame = wide[common].copy()
        frame["method"] = method
        for metric in METRICS:
            frame[metric] = wide[f"{metric}_{method}"].to_numpy(dtype=float)
        frame["status"] = status[method]
        frame["no_detection"] = frame["status"].eq("no_predicted_nuclei")
        if method != BASELINE:
            for metric in ["PQ", "DQ", "SQ"]:
                frame[f"recovery_{metric}"] = (
                    wide[f"{metric}_{method}"] - wide[f"{metric}_{BASELINE}"]
                ).to_numpy(dtype=float)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def _effect(long: pd.DataFrame, value: str, methods: Sequence[str],
            seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Equal-WSI mean and ROI-weighted mean, each with a slide-cluster bootstrap CI.

    Returns the per-slide means and a per-method summary carrying both estimates.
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


def _summarise(long: pd.DataFrame, methods: Sequence[str],
               include_quartiles: bool = True) -> Dict[str, pd.DataFrame]:
    """Every CellViT summary of one population (all eligible ROIs or one group)."""
    methods = list(methods)
    conditions = [BASELINE, *methods]
    out: Dict[str, pd.DataFrame] = {"roi": long}

    # Baseline: original PQ per slide (per-slide mean).
    original = long.loc[long["method"].eq(BASELINE)].copy()
    baseline_by_slide = (
        original.groupby(["case_id", "group"], as_index=False)
        .agg(
            n_rois=("PQ", "size"),
            pq_mean=("PQ", "mean"),
        )
        .sort_values("pq_mean")
        .reset_index(drop=True)
    )
    out["baseline_by_slide"] = baseline_by_slide

    # PQ recovery overall (methods vs original), both estimates.
    rec_by_slide, rec_overall = _effect(
        long, "recovery_PQ", methods, seed=BOOTSTRAP_SEED
    )
    out["recovery_by_slide"] = rec_by_slide
    out["recovery_overall"] = rec_overall

    # PQ recovery by severity quartile. The quartiles are defined on the whole
    # population, so this is only computed for it.
    if include_quartiles:
        quartile_rows = []
        quartile_by_slide = []
        for qi, quartile in enumerate(QUARTILES):
            subset = long.loc[long["severity_quartile"].eq(quartile)]
            bs, summary = _effect(
                subset, "recovery_PQ", methods, seed=BOOTSTRAP_SEED + 10 + qi
            )
            bs.insert(0, "severity_quartile", quartile)
            summary.insert(0, "severity_quartile", quartile)
            quartile_by_slide.append(bs)
            quartile_rows.append(summary)
        out["recovery_by_slide_quartile"] = pd.concat(quartile_by_slide, ignore_index=True)
        out["recovery_by_quartile"] = pd.concat(quartile_rows, ignore_index=True)

    # Absolute agreement per condition including the original. DQ and PQ are
    # over all eligible ROIs (a no-detection ROI is a zero). SQ is the mean IoU
    # of matched nuclei, defined only where matches exist: it is restricted to
    # each condition's matched ROIs (SQ > 0) on the slides where every condition
    # has at least one match.
    decomposition = []
    for metric in ["PQ", "DQ", "SQ"]:
        if metric == "SQ":
            matched = long.loc[long["SQ"] > 0]
            common_wsis = set.intersection(*(
                set(matched.loc[matched["method"].eq(m), "case_id"].astype(str))
                for m in conditions
            ))
            src = matched.loc[matched["case_id"].astype(str).isin(common_wsis)]
        else:
            src = long
        if src.empty:  # no slide with a match in every condition
            summary = pd.DataFrame({"method": conditions})
            for col in ["wsi_mean", "wsi_ci_lower", "wsi_ci_upper",
                        "roi_mean", "roi_ci_lower", "roi_ci_upper"]:
                summary[col] = np.nan
            summary["n_slides"] = 0
            summary["n_rois"] = 0
            summary["bootstrap_reps"] = BOOTSTRAP_REPS
        else:
            _, summary = _effect(
                src, metric, conditions, seed=BOOTSTRAP_SEED + 30 + METRICS.index(metric)
            )
        summary.insert(0, "metric", metric)
        decomposition.append(summary)
    out["decomposition"] = pd.concat(decomposition, ignore_index=True)

    # No-detection profile per condition (slide-clustered rate).
    status_rows = []
    for method in conditions:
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


def build_cellvit_agreement_analysis(out_dir: Path, methods: Sequence[str],
                                     slides: SlidesArg = None) -> Dict[str, pd.DataFrame]:
    """Analysis of all eligible ROIs; writes the cellvit_* summary tables under OUT/cellvit/."""
    out_dir = Path(out_dir)
    long = load_cellvit_agreement(out_dir, methods, slides)
    out = _summarise(long, methods, include_quartiles=True)
    for key, stem in TABLE_FILENAMES.items():
        _atomic_write_table(out[key], out_dir / STEP_DIR / f"{stem}.csv", out_dir)
    return out


def build_group_analyses(analysis: Dict[str, pd.DataFrame], groups: Iterable[str],
                         out_dir: Path, methods: Sequence[str]) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Per-group replicates; tables go to OUT/cellvit/by_group/<table>_<group>.csv."""
    out_dir = Path(out_dir)
    long = analysis["roi"]
    per_group: Dict[str, Dict[str, pd.DataFrame]] = {}
    for group in groups:
        sub = long.loc[long["group"].eq(group)].reset_index(drop=True)
        if sub.empty:
            print(f"  skip {group}: no eligible ROIs")
            continue
        per_group[group] = _summarise(sub, methods, include_quartiles=False)
        for key in GROUP_TABLES:
            _atomic_write_table(
                per_group[group][key],
                out_dir / STEP_DIR / GROUP_DIR / f"{TABLE_FILENAMES[key]}_{group}.csv",
                out_dir,
            )
    return per_group


def summarise_cellvit(out_dir: Path, methods: Sequence[str],
                      slides: SlidesArg = None) -> Dict[str, Any]:
    """Write the CellViT summaries of OUT (all eligible ROIs, and per group with a slides table).

    methods is the ordered list of methods (without original). slides is a
    path to, or a DataFrame of, the slides table (case_id, group); with it the
    per-group tables are written to OUT/cellvit/by_group/. Returns
    {"overall": tables, "by_group": {group: tables}}.
    """
    out_dir = Path(out_dir)
    methods = resolve_methods(None, methods)
    slides_df = _as_slides(slides)
    analysis = build_cellvit_agreement_analysis(out_dir, methods, slides_df)
    per_group: Dict[str, Dict[str, pd.DataFrame]] = {}
    if slides_df is not None:
        groups = sorted(slides_df["group"].unique())
        per_group = build_group_analyses(analysis, groups, out_dir, methods)
    return {"overall": analysis, "by_group": per_group}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def _run_cli(args: argparse.Namespace) -> None:
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    run_cellvit(args.cellvit, args.out, methods=args.methods,
                tile_size=args.tile_size, workers=args.workers)


def register(subparsers: "argparse._SubParsersAction") -> None:
    """Add the ``cellvit`` subcommand."""
    parser = subparsers.add_parser(
        "cellvit",
        help="CellViT nucleus agreement of the original and each method with the reference.",
        description=(
            "Per ROI of OUT/eligibility/common_eligible_rois.csv, compare the CellViT nuclei "
            "of the original and of each method with those of the reference (DQ, SQ, PQ, Dice, "
            "reference nuclei count, status), after moving the reference contours by the "
            "residual shift of OUT/shift/residual_shift.csv. Writes "
            "OUT/cellvit/cellvit_<condition>_roi.csv."
        ),
    )
    parser.add_argument("--cellvit", required=True, type=Path,
                        help="CellViT output root: <root>/<condition>/**/<case_id>_<x>_<y>_cells.json, "
                             f"with the conditions {REFERENCE}, {BASELINE} and one folder per method.")
    parser.add_argument("--out", required=True, type=Path, help="Output folder OUT.")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Methods in the order to report (default: every other folder under "
                             "--cellvit, sorted).")
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE,
                        help=f"ROI width and height in pixels; must equal the size of the ROIs the CellViT outputs were made on (default {TILE_SIZE}).")
    parser.add_argument("--workers", type=int, default=min(32, cpu_count()),
                        help="Parallel workers (default: min(32, CPU count)).")
    parser.set_defaults(func=_run_cli)
