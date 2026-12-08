"""Pixel-colour measure: registration-compensated, tissue-masked CIEDE2000 (Delta-E00).

Per-ROI measurement (``run_colour``): every scored condition (the Original and
each method) is compared with the paired reference ROI.

* Tissue support from the REFERENCE image: max-channel optical density > beta
  (0.15) and R >= G (rejects green-dominant scanner and stitching artefacts).
  tissue_fraction is the unshifted optical-density support fraction.
* The residual translation (shift_dy, shift_dx) of the shift step is applied to
  the reference. The support is moved by the nearest integer shift and cut to
  the valid overlap minus a margin of ceil(3 sigma) + 1 px, and the reference
  colour is sampled bilinearly at the sub-pixel shift. Every method shares the
  Original's geometry, so one shift per ROI serves all conditions.
* Both images are low-passed with a Gaussian of ``blur_sigma`` px before
  CIEDE2000.
* Up to ``subsample_pixels`` support pixels are drawn with a per-ROI stable
  seed (a hash of case_id, x and y), so every condition of an ROI is scored on
  the same pixels.

Writes ``<out>/colour/delta_e_<condition>.csv`` (columns HEADER, sorted by ROI
key) for the Original and every method.

Summaries (``summarise_colour``): recovery = Delta-E00(Original) -
Delta-E00(method) on the eligible_core ROIs of the eligibility manifest;
per-slide tables, the median of per-slide medians with a slide-level cluster
bootstrap interval, overall, by baseline-severity quartile and, when a slides
table is given, by group.
"""

from __future__ import annotations

import os

# One BLAS/OpenMP thread per process, so a process pool does not oversubscribe
# the cores (effective only when set before numpy is first imported).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import map_coordinates
from skimage.color import deltaE_ciede2000, rgb2lab

from fadebench.layout import (
    BASELINE,
    REFERENCE,
    ROI_KEY,
    index_roi_dir,
    read_slides,
    resolve_methods,
)
from fadebench.shift import DEFAULT_WORKERS, shift_csv_path

try:  # progress bar when available
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None

cv2.setNumThreads(1)

COLOUR_DIR = "colour"
ELIGIBILITY_MANIFEST = Path("eligibility") / "roi_eligibility_manifest.csv"

MASK_BETA = 0.15              # optical-density threshold of the reference tissue support
MASK_MIN_PIXELS = 1_000       # below this the masked mean is not reported
BLUR_SIGMA = 2.0
SUBSAMPLE_PIXELS = 200_000

HEADER = [
    "case_id", "x_coord", "y_coord",
    "delta_e_mean", "delta_e_std", "delta_e_median",
    "L_mean_ref", "L_mean_pred", "a_mean_ref", "a_mean_pred", "b_mean_ref", "b_mean_pred",
    "tissue_pixel_count", "tissue_fraction", "he_violation_fraction",
    "mask_pixel_count", "n_sampled", "mask_beta",
    "tissue_fraction_registered", "shift_dy", "shift_dx", "shift_status", "blur_sigma",
    "error",
]
_N_VALUES = len(HEADER) - 4   # columns between the ROI key and 'error'

BOOTSTRAP_REPS = 2_000
BOOTSTRAP_SEED = 20_260_715
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]
BASELINE_QUANTILES = [
    ("min", 0.00), ("p01", 0.01), ("p05", 0.05), ("p10", 0.10), ("q25", 0.25),
    ("q50", 0.50), ("q75", 0.75), ("p80", 0.80), ("p90", 0.90), ("p95", 0.95),
    ("p99", 0.99), ("max", 1.00),
]
SUMMARY_FILES = {
    "roi": "delta_e_recovery_roi.csv",
    "baseline_by_slide": "baseline_delta_e_by_slide.csv",
    "baseline_quantiles": "baseline_delta_e_quantiles.csv",
    "recovery_by_slide": "delta_e_recovery_by_slide.csv",
    "recovery_overall": "delta_e_recovery_overall_summary.csv",
    "recovery_by_slide_quartile": "delta_e_recovery_by_slide_and_quartile.csv",
    "recovery_by_quartile": "delta_e_recovery_quartile_summary.csv",
    "recovery_by_group": "delta_e_recovery_group_summary.csv",
}


# --------------------------------------------------------------------------- #
# Per-ROI Delta-E00
# --------------------------------------------------------------------------- #

def colour_dir(out_dir: Path) -> Path:
    return Path(out_dir) / COLOUR_DIR


def delta_e_path(out_dir: Path, condition: str) -> Path:
    """Per-ROI table of one condition under an output folder."""
    return colour_dir(out_dir) / f"delta_e_{condition}.csv"


def _check_condition_names(conditions: Sequence[str]) -> None:
    clash = [c for c in conditions if f"delta_e_{c}.csv" in SUMMARY_FILES.values()]
    if clash:
        raise ValueError(f"Method name(s) {clash} would overwrite a colour summary table; rename them")


def _progress(iterable: Iterable, total: int, desc: str) -> Iterable:
    if _tqdm is None:
        return iterable
    return _tqdm(iterable, total=total, desc=desc)


def _load_rgb01(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _stable_seed(case_id: str, x: int, y: int) -> int:
    """Return a process-independent seed for reproducible pixel subsampling."""
    payload = f"{case_id}\0{x}\0{y}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def _error_row(case_id: str, x: int, y: int, message: str) -> Tuple:
    return (case_id, x, y, *([None] * _N_VALUES), message)


def build_tissue_mask(ref: np.ndarray, beta: float) -> tuple[np.ndarray, dict]:
    """Tissue support from the reference image (RGB in [0,1]).

    Returns (support, stats). The optical-density rule alone (max OD > beta)
    gives the reported tissue pixel count and fraction; ``support`` additionally
    requires R >= G and is what Delta-E is sampled from.
    """
    # max(OD) > beta  <=>  min(RGB) < exp(-beta)
    lo = np.minimum(np.minimum(ref[..., 0], ref[..., 1]), ref[..., 2])  # = ref.min(axis=2), faster
    od_mask = lo < math.exp(-beta)
    n_od = int(od_mask.sum())
    support = od_mask & (ref[..., 0] >= ref[..., 1])
    n_he = int(support.sum())
    stats = {
        "tissue_pixel_count": n_od,
        "tissue_fraction": n_od / od_mask.size,
        "he_violation_fraction": (1.0 - n_he / n_od) if n_od else float("nan"),
    }
    return support, stats


def _blur_rgb(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass per channel (reflect border)."""
    return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _shift_mask(mask: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """mask translated by the nearest integer (dy, dx): out[y, x] = mask[y - dy, x - dx]."""
    iy, ix = int(round(dy)), int(round(dx))
    h, w = mask.shape
    out = np.zeros_like(mask)
    ys, yd = (slice(0, h - iy), slice(iy, h)) if iy >= 0 else (slice(-iy, h), slice(0, h + iy))
    xs, xd = (slice(0, w - ix), slice(ix, w)) if ix >= 0 else (slice(-ix, w), slice(0, w + ix))
    out[yd, xd] = mask[ys, xs]
    return out


def _sample_shifted(img: np.ndarray, idx: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Values of img translated by (dy, dx) at flat pixel indices idx (bilinear).

    Equals scipy.ndimage.shift(img, (dy, dx), order=1)[idx] inside the valid
    overlap, without interpolating the whole image. Shift and Gaussian blur are
    both linear and shift-invariant, so blurring first and sampling the shifted
    blur is the same as shifting then blurring.
    """
    w = img.shape[1]
    ys, xs = np.divmod(idx, w)
    coords = np.vstack([ys - dy, xs - dx])
    return np.stack([map_coordinates(img[..., c], coords, order=1, mode="nearest") for c in range(3)],
                    axis=-1)


def _valid_region(shape: tuple, dy: float, dx: float, margin: int) -> np.ndarray:
    """Pixels whose shifted source lies inside the canvas, minus a margin."""
    h, w = shape[:2]
    y0 = int(math.ceil(max(dy, 0.0))) + margin
    y1 = h + int(math.floor(min(dy, 0.0))) - margin
    x0 = int(math.ceil(max(dx, 0.0))) + margin
    x1 = w + int(math.floor(min(dx, 0.0))) - margin
    valid = np.zeros((h, w), dtype=bool)
    if y1 > y0 and x1 > x0:
        valid[y0:y1, x0:x1] = True
    return valid


def _registered_reference(ref: np.ndarray, case_id: str, x: int, y: int, subsample_n: int,
                          beta: float, dy: float, dx: float, sigma: float) -> dict:
    """Per-ROI reference side of the measurement (shared by every condition).

    The support is the reference tissue mask (unshifted stats kept for the
    eligibility tissue floor) moved by the nearest integer shift into the
    condition frame and cut to the valid overlap minus a ceil(3 sigma) + 1 px
    margin; the sampled pixel set and its stable seed are therefore the same for
    every condition of the ROI.
    """
    support, st = build_tissue_mask(ref, beta)
    support_al = _shift_mask(support, dy, dx)
    support_al &= _valid_region(ref.shape, dy, dx, int(math.ceil(3 * sigma)) + 1)
    idx = np.flatnonzero(support_al.reshape(-1))
    ctx = {"st": st, "mask_pixel_count": int(len(idx)), "tf_reg": len(idx) / support_al.size,
           "idx": None, "lab_r": None}
    if len(idx) >= MASK_MIN_PIXELS:
        if subsample_n > 0 and subsample_n < len(idx):
            idx = np.random.default_rng(seed=_stable_seed(case_id, x, y)).choice(
                idx, size=subsample_n, replace=False)
        ctx["idx"] = idx
        ctx["lab_r"] = rgb2lab(_sample_shifted(_blur_rgb(ref, sigma), idx, dy, dx)[None, :, :])
    return ctx


def _registered_row(ctx: dict, pred: np.ndarray, case_id: str, x: int, y: int,
                    beta: float, dy: float, dx: float, shift_status: str, sigma: float) -> Tuple:
    """One HEADER row for a condition, given the ROI's reference context."""
    st = ctx["st"]
    if ctx["idx"] is None:
        de_mean = de_std = de_med = float("nan")
        lab_r = lab_p = None
        n_sampled = ctx["mask_pixel_count"]
        err = f"mask_below_min_pixels:{ctx['mask_pixel_count']}"
    else:
        lab_r = ctx["lab_r"]
        lab_p = rgb2lab(_blur_rgb(pred, sigma).reshape(-1, 3)[ctx["idx"]][None, :, :])
        de = deltaE_ciede2000(lab_r, lab_p)
        n_sampled = int(len(ctx["idx"]))
        de_mean, de_std, de_med = float(de.mean()), float(de.std()), float(np.median(de))
        err = ""

    def lab(a: Optional[np.ndarray], c: int) -> float:
        return float(a[..., c].mean()) if a is not None else float("nan")

    return (
        case_id, x, y,
        de_mean, de_std, de_med,
        lab(lab_r, 0), lab(lab_p, 0), lab(lab_r, 1), lab(lab_p, 1), lab(lab_r, 2), lab(lab_p, 2),
        st["tissue_pixel_count"], st["tissue_fraction"], st["he_violation_fraction"],
        ctx["mask_pixel_count"], n_sampled, beta,
        ctx["tf_reg"], float(dy), float(dx), shift_status, float(sigma),
        err,
    )


def compute_roi(args: tuple) -> dict[str, Tuple]:
    """Rows for every condition of one ROI ({condition: row})."""
    ref_path, pred_paths, case_id, x, y, subsample_n, beta, dy, dx, shift_status, sigma = args
    rows = {}
    try:
        ref = _load_rgb01(ref_path)
        ctx = _registered_reference(ref, case_id, x, y, subsample_n, beta, dy, dx, sigma)
    except Exception as e:
        return {m: _error_row(case_id, x, y, f"error:{type(e).__name__}:{e}") for m in pred_paths}
    for method, pred_path in pred_paths.items():
        try:
            pred = _load_rgb01(pred_path)
            if pred.shape != ref.shape:
                rows[method] = _error_row(case_id, x, y, f"shape_mismatch:{ref.shape}vs{pred.shape}")
                continue
            rows[method] = _registered_row(ctx, pred, case_id, x, y, beta, dy, dx, shift_status, sigma)
        except Exception as e:
            rows[method] = _error_row(case_id, x, y, f"error:{type(e).__name__}:{e}")
    return rows


def load_shifts(path: Path) -> dict[tuple[str, int, int], tuple[float, float, str]]:
    """(case_id, x, y) -> (shift_dy, shift_dx, shift_status) from the shift step."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}: run the shift step first")
    df = pd.read_csv(path, dtype={"case_id": str})
    return {(str(c), int(x), int(y)): (float(dy), float(dx), str(st))
            for c, x, y, dy, dx, st in df[["case_id", "x_coord", "y_coord", "shift_dy", "shift_dx",
                                           "shift_status"]].itertuples(index=False)}


def _csv_value(value: Any) -> Any:
    """NaN and None are written as empty fields."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return value


def collect_work(roi_root: Path, conditions: Sequence[str], shifts: dict,
                 slides: Optional[pd.DataFrame] = None, subsample_pixels: int = SUBSAMPLE_PIXELS,
                 mask_beta: float = MASK_BETA, blur_sigma: float = BLUR_SIGMA,
                 shift_source: str = "the shift table") -> list[tuple]:
    """One work item per reference ROI that has an image of at least one condition."""
    roi_root = Path(roi_root)
    missing_dirs = [c for c in (REFERENCE, *conditions) if not (roi_root / c).is_dir()]
    if missing_dirs:
        raise FileNotFoundError(f"No folder for {missing_dirs} under {roi_root}. Nothing written.")
    references = index_roi_dir(roi_root / REFERENCE)
    indexes = {c: index_roi_dir(roi_root / c) for c in conditions}
    keep = None if slides is None else set(slides["case_id"].astype(str))
    work = []
    for key in sorted(references):
        case_id, x, y = key
        if keep is not None and case_id not in keep:
            continue
        preds = {c: indexes[c][key] for c in conditions if key in indexes[c]}
        if not preds:
            continue
        if BASELINE not in preds:
            # Without the Original image the ROI can never be scored or become a candidate.
            continue
        if key not in shifts:
            raise KeyError(f"{shift_source} has no residual shift for ROI {key}: run the shift step "
                           "on the same ROI root (and slides table)")
        dy, dx, status = shifts[key]
        work.append((references[key], preds, case_id, x, y, subsample_pixels, mask_beta,
                     dy, dx, status, blur_sigma))
    absent = [c for c in conditions if not any(c in w[1] for w in work)]
    if absent:
        raise FileNotFoundError(f"No image of a scored ROI under {roi_root} for: {', '.join(absent)}. "
                                "Nothing written.")
    return work


def compute_delta_e(roi_root: Path, shift_csv: Path, methods: Sequence[str],
                    slides: Optional[pd.DataFrame] = None, workers: int = DEFAULT_WORKERS,
                    blur_sigma: float = BLUR_SIGMA, subsample_pixels: int = SUBSAMPLE_PIXELS,
                    mask_beta: float = MASK_BETA) -> dict[str, list[Tuple]]:
    """Per-ROI rows (HEADER order) for the Original and every method, sorted by ROI key."""
    conditions = [BASELINE, *methods]
    _check_condition_names(conditions)
    shifts = load_shifts(shift_csv)
    work = collect_work(roi_root, conditions, shifts, slides, subsample_pixels, mask_beta,
                        blur_sigma, shift_source=str(shift_csv))
    print(f"[colour] {len(work)} ROIs, conditions {conditions}, sigma {blur_sigma}", flush=True)
    rows: dict[str, list[Tuple]] = {c: [] for c in conditions}
    if workers <= 1:
        for item in _progress(work, len(work), "registered dE00"):
            for cond, row in compute_roi(item).items():
                rows[cond].append(row)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(compute_roi, w) for w in work]
            for fut in _progress(as_completed(futures), len(futures), "registered dE00"):
                for cond, row in fut.result().items():
                    rows[cond].append(row)
    failed = [c for c, c_rows in rows.items() if all(row[-1] for row in c_rows)]
    if failed:
        raise RuntimeError(f"No ROI could be scored for: {', '.join(failed)}, "
                           f"e.g. {rows[failed[0]][0][-1]}. Nothing written.")
    for c_rows in rows.values():
        c_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return rows


def write_delta_e(rows: dict[str, list[Tuple]], out_dir: Path) -> dict[str, Path]:
    """Write ``<out_dir>/colour/delta_e_<condition>.csv`` for every condition (atomically)."""
    folder = colour_dir(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for cond, c_rows in rows.items():
        path = delta_e_path(out_dir, cond)
        tmp = path.with_suffix(".tmp.csv")
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows([_csv_value(v) for v in r] for r in c_rows)
        tmp.replace(path)
        n_ok = sum(1 for r in c_rows if not r[-1])
        print(f"[colour] {cond}: {len(c_rows)} rows ({n_ok} ok) -> {path}", flush=True)
        paths[cond] = path
    return paths


def run_colour(roi_root: Path, out_dir: Path, methods: Optional[Sequence[str]] = None,
               slides: Optional[pd.DataFrame] = None, workers: int = DEFAULT_WORKERS,
               blur_sigma: float = BLUR_SIGMA, subsample_pixels: int = SUBSAMPLE_PIXELS,
               mask_beta: float = MASK_BETA) -> dict[str, pd.DataFrame]:
    """Per-ROI Delta-E00 for the Original and each method; writes and returns the tables.

    Reads ``<out_dir>/shift/residual_shift.csv``. ``methods`` is the ordered
    method list (discovered from the ROI root when omitted).
    """
    methods = resolve_methods(roi_root, methods)
    rows = compute_delta_e(roi_root, shift_csv_path(out_dir), methods, slides=slides,
                           workers=workers, blur_sigma=blur_sigma,
                           subsample_pixels=subsample_pixels, mask_beta=mask_beta)
    write_delta_e(rows, out_dir)
    return {c: pd.DataFrame(c_rows, columns=HEADER) for c, c_rows in rows.items()}


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #

def _atomic_write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary, index=False, float_format="%.8f")
    temporary.replace(path)
    print(f"  -> {path}")


def _cluster_draws(n_slides: int, seed: int = BOOTSTRAP_SEED,
                   n_reps: int = BOOTSTRAP_REPS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_slides, size=(n_reps, n_slides))


def load_eligibility_manifest(out_dir: Path) -> pd.DataFrame:
    """Read ``<out_dir>/eligibility/roi_eligibility_manifest.csv``; fail if absent."""
    path = Path(out_dir) / ELIGIBILITY_MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}: run the eligibility step first")
    manifest = pd.read_csv(path, dtype={"case_id": str, "group": str})
    required = {*ROI_KEY, "eligible_core"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Eligibility manifest is missing columns: {missing}")
    if manifest.duplicated(ROI_KEY).any():
        raise ValueError("Eligibility manifest contains duplicate ROI keys")
    return manifest


def _filter_eligible(df: pd.DataFrame, manifest: pd.DataFrame,
                     endpoint: str = "eligible_core") -> pd.DataFrame:
    """Keep the rows of an ROI-level frame that are in one manifest endpoint population."""
    if endpoint not in manifest.columns:
        raise ValueError(f"Unknown eligibility endpoint: {endpoint}")
    missing = [column for column in ROI_KEY if column not in df.columns]
    if missing:
        raise ValueError(f"ROI table is missing key columns: {missing}")
    eligible = manifest.loc[manifest[endpoint].astype(bool), ROI_KEY]
    eligible_index = pd.MultiIndex.from_frame(eligible)
    table_keys = pd.MultiIndex.from_arrays(
        [
            df["case_id"].astype(str),
            pd.to_numeric(df["x_coord"], errors="raise").astype(int),
            pd.to_numeric(df["y_coord"], errors="raise").astype(int),
        ],
        names=ROI_KEY,
    )
    return df.loc[table_keys.isin(eligible_index)].reset_index(drop=True)


def _as_slides(slides: Union[None, pd.DataFrame, str, Path]) -> Optional[pd.DataFrame]:
    if slides is None or isinstance(slides, pd.DataFrame):
        return slides
    return read_slides(Path(slides))


def _check_groups(manifest: pd.DataFrame, slides: pd.DataFrame) -> None:
    """The manifest's group of every listed slide must equal the slides table's."""
    if "group" not in manifest.columns:
        raise ValueError("Eligibility manifest has no 'group' column")
    lookup = dict(zip(slides["case_id"].astype(str), slides["group"].astype(str)))
    pairs = manifest.loc[manifest["case_id"].isin(lookup), ["case_id", "group"]].drop_duplicates()
    bad = pairs.loc[pairs["case_id"].map(lookup).ne(pairs["group"].astype(str))]
    if len(bad):
        raise ValueError("The eligibility manifest assigns other groups than the slides table, e.g. "
                         f"{bad.head(3).to_dict('records')}: run the eligibility step with the "
                         "same slides table")


def discover_colour_methods(out_dir: Path) -> list[str]:
    """Methods with a per-ROI table under ``<out_dir>/colour`` (sorted), Original excluded."""
    folder = colour_dir(out_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing {folder}: run the colour step first")
    found = []
    for path in sorted(folder.glob("delta_e_*.csv")):
        if path.name in SUMMARY_FILES.values():
            continue
        with path.open() as f:
            header = f.readline().rstrip("\r\n").split(",")
        if header != HEADER:
            continue
        name = path.stem[len("delta_e_"):]
        if name != BASELINE:
            found.append(name)
    if not found:
        raise FileNotFoundError(f"No per-ROI method table under {folder}")
    return found


def load_colour_recovery(
    out_dir: Path,
    methods: Sequence[str],
    slides: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the exact common-key Delta-E data and construct positive recovery.

    Returns (wide, long): wide has one row per eligible_core ROI with
    delta_e_<condition> columns; long has one row per ROI and method with
    recovery_delta_e = baseline_delta_e - method_delta_e.
    """
    manifest = load_eligibility_manifest(out_dir)
    required_manifest = [
        *ROI_KEY,
        "group",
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

    keep = manifest["eligible_core"].astype(bool)
    if slides is not None:
        _check_groups(manifest, slides)
        keep &= manifest["case_id"].astype(str).isin(set(slides["case_id"].astype(str)))
    eligible = manifest.loc[keep, required_manifest[:-1]].copy()
    eligible["case_id"] = eligible["case_id"].astype(str)
    for column in ["x_coord", "y_coord"]:
        eligible[column] = pd.to_numeric(eligible[column], errors="raise").astype(int)
    eligible = eligible.sort_values(ROI_KEY).reset_index(drop=True)
    if eligible.empty:
        raise ValueError("No eligible_core ROI to summarise")
    expected_index = pd.MultiIndex.from_frame(eligible[ROI_KEY])
    if expected_index.has_duplicates:
        raise ValueError("eligible_core contains duplicate ROI keys")

    wide = eligible.copy()
    for method in [BASELINE, *methods]:
        path = delta_e_path(out_dir, method)
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, dtype={"case_id": str})
        if slides is not None:
            df = df[df["case_id"].astype(str).isin(set(slides["case_id"].astype(str)))]
            df = df.reset_index(drop=True)
        df = _filter_eligible(df, manifest, endpoint="eligible_core")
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
        wide[f"delta_e_{BASELINE}"].to_numpy(dtype=float)
        - wide["baseline_delta_e_mean"].to_numpy(dtype=float)
    )
    if mismatch.max(initial=0.0) > 1e-6:
        raise ValueError(f"Manifest baseline Delta-E differs from the {BASELINE} table")
    wide["baseline_delta_e"] = wide[f"delta_e_{BASELINE}"].astype(float)

    common_columns = [
        *ROI_KEY,
        "group",
        "severity_quartile",
        "global_upper_25pct",
        "global_upper_20pct",
        "global_upper_10pct",
        "baseline_delta_e",
    ]
    rows = []
    for method in methods:
        frame = wide[common_columns].copy()
        frame["method"] = method
        frame["method_delta_e"] = wide[f"delta_e_{method}"].to_numpy(dtype=float)
        frame["recovery_delta_e"] = (
            frame["baseline_delta_e"] - frame["method_delta_e"]
        )
        rows.append(frame)
    long = pd.concat(rows, ignore_index=True)
    return wide, long


def _recovery_by_slide(long: pd.DataFrame) -> pd.DataFrame:
    return (
        long.groupby(["case_id", "group", "method"], as_index=False, sort=False)
        .agg(
            n_rois=("recovery_delta_e", "size"),
            recovery_mean=("recovery_delta_e", "mean"),
            recovery_median=("recovery_delta_e", "median"),
            recovery_q25=("recovery_delta_e", lambda s: s.quantile(0.25)),
            recovery_q75=("recovery_delta_e", lambda s: s.quantile(0.75)),
        )
    )


def _wsi_median_summary(long: pd.DataFrame, recovery_by_slide: pd.DataFrame,
                        methods: Sequence[str], seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Median of per-slide median recovery with a slide-level cluster bootstrap interval."""
    slides = sorted(long["case_id"].astype(str).unique())
    draws = _cluster_draws(len(slides), seed=seed)
    pivot = recovery_by_slide.pivot(
        index="case_id", columns="method", values="recovery_median"
    ).reindex(index=slides, columns=list(methods))
    if pivot.isna().any().any():
        raise ValueError("Overall recovery is not available for every method and slide")
    bootstrap_overall = np.median(pivot.to_numpy()[draws], axis=1)
    overall_rows = []
    for j, method in enumerate(methods):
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
    return pd.DataFrame(overall_rows)


def build_colour_recovery_analysis(
    out_dir: Path,
    methods: Sequence[str],
    slides: Optional[pd.DataFrame] = None,
) -> dict[str, pd.DataFrame]:
    """All numerical colour summary tables (not written)."""
    wide, long = load_colour_recovery(out_dir, methods, slides)
    slides_list = sorted(wide["case_id"].astype(str).unique())

    baseline_by_slide = (
        wide.groupby(["case_id", "group"], as_index=False)
        .agg(
            n_rois=("baseline_delta_e", "size"),
            baseline_median=("baseline_delta_e", "median"),
            baseline_q25=("baseline_delta_e", lambda s: s.quantile(0.25)),
            baseline_q75=("baseline_delta_e", lambda s: s.quantile(0.75)),
        )
        .sort_values("baseline_median")
        .reset_index(drop=True)
    )
    baseline_quantiles = pd.DataFrame(
        [
            {
                "quantile": label,
                "probability": probability,
                "baseline_delta_e": wide["baseline_delta_e"].quantile(probability),
                "n_rois": len(wide),
                "n_slides": len(slides_list),
            }
            for label, probability in BASELINE_QUANTILES
        ]
    )

    recovery_by_slide = _recovery_by_slide(long)
    recovery_overall = _wsi_median_summary(long, recovery_by_slide, methods)

    recovery_by_slide_quartile = (
        long.groupby(
            ["severity_quartile", "case_id", "group", "method"],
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
        for method in methods:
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
                    f"{quartile}: method is missing a contributing slide summary"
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

    outputs = {
        "roi": long,
        "baseline_by_slide": baseline_by_slide,
        "baseline_quantiles": baseline_quantiles,
        "recovery_by_slide": recovery_by_slide,
        "recovery_overall": recovery_overall,
        "recovery_by_slide_quartile": recovery_by_slide_quartile,
        "recovery_by_quartile": recovery_by_quartile,
    }
    if slides is not None:
        group_frames = []
        for group in sorted(long["group"].astype(str).unique()):
            in_group = long["group"].astype(str).eq(group)
            subset = long.loc[in_group]
            block = _wsi_median_summary(
                subset,
                recovery_by_slide.loc[recovery_by_slide["group"].astype(str).eq(group)],
                methods,
            )
            block.insert(0, "group", group)
            group_frames.append(block)
        outputs["recovery_by_group"] = pd.concat(group_frames, ignore_index=True)
    return outputs


def summarise_colour(
    out_dir: Path,
    methods: Optional[Sequence[str]] = None,
    slides: Union[None, pd.DataFrame, str, Path] = None,
) -> dict[str, pd.DataFrame]:
    """Write the colour summary tables under ``<out_dir>/colour`` and return them.

    Reads ``<out_dir>/colour/delta_e_<condition>.csv`` and the eligibility
    manifest. ``methods`` is the ordered method list (discovered, sorted, from
    the per-ROI tables when omitted). With a slides table, only its slides are
    summarised and ``delta_e_recovery_group_summary.csv`` is also written.
    """
    out_dir = Path(out_dir)
    methods = list(methods) if methods else discover_colour_methods(out_dir)
    slides_df = _as_slides(slides)
    outputs = build_colour_recovery_analysis(out_dir, methods, slides_df)
    for key, frame in outputs.items():
        _atomic_write_table(frame, colour_dir(out_dir) / SUMMARY_FILES[key])
    return outputs


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _cli(args: argparse.Namespace) -> None:
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    run_colour(args.rois, args.out, methods=args.methods, slides=read_slides(args.slides),
               workers=args.workers, blur_sigma=args.blur_sigma,
               subsample_pixels=args.subsample_pixels, mask_beta=args.mask_beta)


def register(subparsers: Any) -> None:
    """Add the ``colour`` subcommand to an argparse subparsers object.

    The summaries are run by ``summarise_colour`` from the ``summarise`` command.
    """
    p = subparsers.add_parser(
        "colour",
        help="registration-compensated, tissue-masked Delta-E00 per ROI",
        description=f"Delta-E00 of the {BASELINE} ROIs and of each method against the paired "
                    f"{REFERENCE} ROI, after the residual shift; writes "
                    "<out>/colour/delta_e_<condition>.csv.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--rois", type=Path, required=True,
                   help=f"ROI root holding {REFERENCE}/, {BASELINE}/ and one folder per method")
    p.add_argument("--out", type=Path, required=True,
                   help="output folder (reads shift/residual_shift.csv there)")
    p.add_argument("--methods", nargs="+", default=None,
                   help="methods in reporting order (default: every other folder under --rois, sorted)")
    p.add_argument("--slides", type=Path, default=None,
                   help="optional slides table (case_id, group); restricts the ROIs to its slides")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--blur-sigma", type=float, default=BLUR_SIGMA,
                   help="Gaussian low-pass (px) applied to both images")
    p.add_argument("--subsample-pixels", type=int, default=SUBSAMPLE_PIXELS,
                   help="support pixels sampled per ROI for CIEDE2000 (0 = all)")
    p.add_argument("--mask-beta", type=float, default=MASK_BETA,
                   help="optical-density threshold of the reference tissue support")
    p.set_defaults(func=_cli)
