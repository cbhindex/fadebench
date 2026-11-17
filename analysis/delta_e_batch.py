#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Registration-compensated, tissue-masked Delta-E00 (CIEDE2000) of every scored
condition against the paired desres reference, for every 3000 x 3000 ROI.

Reference convention: the destained-restained (desres) ROI is the paired
experimental reference; the un-normalised Original and the five normalisers are
scored on how close their colour is to it.

Measurement, per ROI:
  - Tissue support from the REFERENCE image: max-channel optical density > beta
    (0.15, the rule of analysis/stain_vectors.py, so tissue_fraction equals the
    stain-geometry value) and R >= G (H&E is never green; this rejects
    green-dominant scanner and stitching artefacts). tissue_fraction is the
    unshifted OD-support
    fraction that the eligibility tissue floor reads.
  - The residual Original -> desres translation (shift_dy, shift_dx) from
    analysis/registration_residual.py is applied to the reference. The support
    is moved by the nearest integer shift and cut to the valid overlap minus a
    margin of ceil(3 sigma) + 1 px, and the reference colour is sampled bilinearly at the
    sub-pixel shift. Every normaliser shares the Original's geometry, so one
    shift per ROI serves all conditions.
  - Both images are low-passed with a Gaussian of --blur_sigma px before
    CIEDE2000, which absorbs the sub-pixel and small non-rigid residual.
  - Up to --subsample_pixels support pixels are drawn with a per-ROI stable
    seed, so every condition of an ROI is scored on the same pixels.

The reference is decoded, masked, shifted and blurred once per ROI and reused
for all conditions. Only split == 'test' cases of --split_csv are scored.

Writes <out_dir>/delta_e_<condition>.csv, one row per ROI sorted by
(case_id, x_coord, y_coord), with the columns in HEADER. The script stops
without writing when a requested condition has no image of any test ROI, or no
ROI that could be scored.
Filename convention: {case_id}_{x}_{y}.tif, identical in every roi_3000_<condition>/.
"""

import argparse
import csv
import hashlib
import math
import os
import re

# One BLAS/OpenMP thread per worker process, so the process pool does not
# oversubscribe the cores.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import map_coordinates
from skimage.color import deltaE_ciede2000, rgb2lab
from tqdm import tqdm

cv2.setNumThreads(1)

CONDITIONS = ["original", "reinhard", "macenko", "vahadane", "pix2pix", "stainnet"]
MASK_BETA = 0.15              # identical to analysis/stain_vectors.py BETA
MASK_MIN_PIXELS = 1_000       # below this the masked mean is not reported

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

_NAME_RE = re.compile(r"^(?P<case>.+?)_(?P<x>\d+)_(?P<y>\d+)\.(?:tif|tiff|png|jpg|jpeg)$",
                      re.IGNORECASE)


def parse_roi_name(name: str) -> Optional[Tuple[str, int, int]]:
    m = _NAME_RE.match(name)
    if not m:
        return None
    return m.group("case"), int(m.group("x")), int(m.group("y"))


def _load_rgb01(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _stable_seed(case_id: str, x: int, y: int) -> int:
    """Return a process-independent seed for reproducible pixel subsampling."""
    payload = f"{case_id}\0{x}\0{y}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def _error_row(case_id: str, x: int, y: int, message: str) -> Tuple:
    return (case_id, x, y, *([None] * _N_VALUES), message)


def build_tissue_mask(ref: np.ndarray, beta: float):
    """Tissue support from the reference image (RGB in [0,1]).

    Returns (support, stats). The optical-density rule alone (max OD > beta) is
    what stain_vectors.py calls tissue support; its pixel count and fraction are
    reported. ``support`` additionally requires R >= G and is what Delta-E is
    sampled from.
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


def _valid_region(shape, dy: float, dx: float, margin: int) -> np.ndarray:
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
    eligibility floor) moved by the nearest integer shift into the condition
    frame and cut to the valid overlap minus a ceil(3 sigma) + 1 px margin; the sampled pixel
    set and its stable seed are therefore the same for every condition of the ROI.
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
    lab = lambda a, c: float(a[..., c].mean()) if a is not None else float("nan")
    return (
        case_id, x, y,
        de_mean, de_std, de_med,
        lab(lab_r, 0), lab(lab_p, 0), lab(lab_r, 1), lab(lab_p, 1), lab(lab_r, 2), lab(lab_p, 2),
        st["tissue_pixel_count"], st["tissue_fraction"], st["he_violation_fraction"],
        ctx["mask_pixel_count"], n_sampled, beta,
        ctx["tf_reg"], float(dy), float(dx), shift_status, float(sigma),
        err,
    )


def compute_roi(args) -> dict:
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


def load_shifts(path: Path) -> dict:
    """(case_id, x, y) -> (shift_dy, shift_dx, shift_status) from registration_residual.py."""
    df = pd.read_csv(path)
    return {(str(c), int(x), int(y)): (float(dy), float(dx), str(st))
            for c, x, y, dy, dx, st in df[["case_id", "x_coord", "y_coord", "shift_dy", "shift_dx",
                                           "shift_status"]].itertuples(index=False)}


def load_test_cases(split_csv: Path) -> set:
    df = pd.read_csv(split_csv)
    return set(df.loc[df["split"] == "test", "case_ID"].astype(str))


def _csv_value(value):
    """NaN and None are written as empty fields."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return value


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Registration-compensated tissue-masked Delta-E00 against the paired desres reference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--roi_root", required=True,
                    help="Directory holding roi_3000_desres/ and roi_3000_<condition>/.")
    ap.add_argument("--out_dir", required=True, help="Writes delta_e_<condition>.csv here.")
    ap.add_argument("--shift_csv", required=True,
                    help="Per-ROI residual shift table from analysis/registration_residual.py.")
    ap.add_argument("--split_csv", required=True,
                    help="train_val_test_split.csv; only split == 'test' cases are scored.")
    ap.add_argument("--methods", nargs="+", default=CONDITIONS, help="Conditions to score.")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--blur_sigma", type=float, default=2.0,
                    help="Gaussian low-pass (px) applied to both images.")
    ap.add_argument("--subsample_pixels", type=int, default=200_000,
                    help="Support pixels sampled per ROI for CIEDE2000 (0 = all).")
    ap.add_argument("--mask_beta", type=float, default=MASK_BETA,
                    help="Optical-density threshold of the reference tissue support.")
    args = ap.parse_args()

    root, out_dir = Path(args.roi_root), Path(args.out_dir)
    test_cases = load_test_cases(Path(args.split_csv))
    shifts = load_shifts(Path(args.shift_csv))
    work = []
    for ref in sorted((root / "roi_3000_desres").iterdir()):
        parsed = parse_roi_name(ref.name)
        if parsed is None:
            continue
        case_id, x, y = parsed
        if case_id not in test_cases:
            continue
        preds = {m: root / f"roi_3000_{m}" / ref.name for m in args.methods}
        preds = {m: p for m, p in preds.items() if p.is_file()}
        if not preds:
            continue
        if (case_id, x, y) not in shifts:
            raise KeyError(f"{args.shift_csv} has no residual shift for {ref.stem}")
        dy, dx, status = shifts[(case_id, x, y)]
        work.append((ref, preds, case_id, x, y, args.subsample_pixels, args.mask_beta,
                     dy, dx, status, args.blur_sigma))
    absent = [m for m in args.methods if not any(m in w[1] for w in work)]
    if absent:
        raise SystemExit(f"[delta_e] no image of a test ROI under {root} for: {', '.join(absent)}. "
                         "Nothing written.")
    print(f"[delta_e] {len(work)} ROIs, conditions {args.methods}, sigma {args.blur_sigma}", flush=True)

    rows = {m: [] for m in args.methods}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(compute_roi, w) for w in work]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="registered dE00"):
            for method, row in fut.result().items():
                rows[method].append(row)

    failed = [method for method, method_rows in rows.items() if all(row[-1] for row in method_rows)]
    if failed:
        raise SystemExit(f"[delta_e] no ROI could be scored for: {', '.join(failed)}, "
                         f"e.g. {rows[failed[0]][0][-1]}. Nothing written.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for method, method_rows in rows.items():
        method_rows.sort(key=lambda r: (r[0], r[1], r[2]))
        path = out_dir / f"delta_e_{method}.csv"
        tmp = path.with_suffix(".tmp.csv")
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows([_csv_value(v) for v in r] for r in method_rows)
        tmp.replace(path)
        n_ok = sum(1 for r in method_rows if not r[-1])
        print(f"[delta_e] {method}: {len(method_rows)} rows ({n_ok} ok) -> {path}", flush=True)


if __name__ == "__main__":
    main()
