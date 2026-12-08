"""Residual translation between each Original ROI and its reference ROI.

ROI pairs usually come from slide-to-slide registration. Inside an ROI the
Original and its reference can still carry a residual translation, which a
per-pixel comparison at identical coordinates would turn into a spurious
difference. This step measures that translation once per ROI pair so that the
colour and nucleus-segmentation measures can compare both images in a common frame.

Estimator: phase correlation (``skimage.registration.phase_cross_correlation``,
``normalization="phase"``, ``upsample_factor=10``) on the summed optical
density of both images at 2x box downsampling, Hann-windowed, not blurred. The
returned (shift_dy, shift_dx) registers the reference onto the Original:
``scipy.ndimage.shift(reference, (shift_dy, shift_dx))`` is aligned with the
Original.

Quality control uses the normalised cross-correlation (NCC) of the blurred
optical-density images over their overlap, before and after the shift:

* first pass: a shift of at most ``small_shift`` px is accepted if it does not
  lower the NCC; a larger shift must reach ``ncc_after >= min_ncc_large`` and
  raise the NCC by at least ``min_gain_large``; no shift may exceed
  ``max_shift`` px;
* slide consistency (second pass): a large estimate that failed the first pass
  is still accepted (``accepted_slide_consistent``) when its slide has at least
  ``slide_min_n`` accepted shifts above ``small_shift`` px, the estimate lies
  within ``slide_tol`` px of their median and it raises the NCC by at least
  ``slide_min_gain``. This rule needs every ROI of a slide in one run.

A rejected ROI keeps a zero shift with shift_status ``rejected``; an ROI whose
estimation raised keeps a zero shift with shift_status ``error``. est_* is the
raw estimate and shift_* the value to apply.

Writes ``<out>/shift/residual_shift.csv`` with the columns in SHIFT_COLUMNS,
sorted by (case_id, x_coord, y_coord).
"""

from __future__ import annotations

import os

# One BLAS/OpenMP thread per process, so a process pool does not oversubscribe
# the cores (effective only when set before numpy is first imported).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, shift as ndshift
from skimage.filters import window
from skimage.registration import phase_cross_correlation

from fadebench.layout import BASELINE, REFERENCE, index_roi_dir, read_slides

try:  # progress bar when available
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None

DOWN = 2
DEFAULT_WORKERS = 8
SHIFT_DIR = "shift"
SHIFT_FILE = "residual_shift.csv"
DEFAULT_RULE: dict[str, float] = {
    "small_shift": 8.0,
    "min_ncc_large": 0.75,
    "min_gain_large": 0.05,
    "max_shift": 500.0,
    "slide_min_n": 3,
    "slide_tol": 10.0,
    "slide_min_gain": 0.02,
}
RAW_COLUMNS = ["case_id", "x_coord", "y_coord", "est_dy", "est_dx", "ncc_before",
               "ncc_after", "error"]
SHIFT_COLUMNS = ["case_id", "x_coord", "y_coord", "shift_dy", "shift_dx", "shift_px",
                 "est_dy", "est_dx", "ncc_before", "ncc_after", "shift_status", "error"]


def shift_csv_path(out_dir: Path) -> Path:
    """Location of the residual-shift table under an output folder."""
    return Path(out_dir) / SHIFT_DIR / SHIFT_FILE


def _progress(iterable: Iterable, total: int, desc: str) -> Iterable:
    if _tqdm is None:
        return iterable
    return _tqdm(iterable, total=total, desc=desc)


def _od_small(path: Path) -> np.ndarray:
    """Summed optical density at DOWN x box downsampling."""
    img = Image.open(path).convert("RGB")
    small = img.resize((img.width // DOWN, img.height // DOWN), Image.BOX)
    rgb = np.asarray(small, dtype=np.float32)
    return -np.log((rgb + 1.0) / 256.0).sum(axis=2)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def _overlap(n: int, s: float) -> slice:
    """Index range of an axis of length n that is valid after shifting by s."""
    lo = int(np.ceil(max(s, 0.0)))
    hi = n + int(np.floor(min(s, 0.0)))
    return slice(lo, max(hi, lo))


def estimate(args: tuple) -> dict[str, Any]:
    """Raw phase-correlation estimate and the NCC before/after it for one ROI pair.

    ``args`` is (case_id, x, y, original_path, reference_path). An exception is
    recorded in the ``error`` field, never raised.
    """
    case_id, x, y, orig_path, ref_path = args
    row: dict[str, Any] = {"case_id": case_id, "x_coord": x, "y_coord": y, "error": ""}
    try:
        a, b = _od_small(orig_path), _od_small(ref_path)
        w = window("hann", a.shape)
        s, _, _ = phase_cross_correlation(a * w, b * w, upsample_factor=10, normalization="phase")
        row.update(est_dy=float(s[0]) * DOWN, est_dx=float(s[1]) * DOWN)
        b_al = ndshift(b, (s[0], s[1]), order=1, mode="nearest")
        ry, rx = _overlap(a.shape[0], s[0]), _overlap(a.shape[1], s[1])
        ga, gb, gbal = (gaussian_filter(v, 1.5) for v in (a, b, b_al))
        row.update(ncc_before=_ncc(ga[ry, rx], gb[ry, rx]), ncc_after=_ncc(ga[ry, rx], gbal[ry, rx]))
    except Exception as exc:  # recorded, never dropped
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def first_pass_ok(dy: float, dx: float, before: float, after: float, rule: dict) -> bool:
    """First-pass NCC rule for one raw estimate."""
    mag = float(np.hypot(dy, dx))
    if not (np.isfinite(after) and np.isfinite(before)) or mag > rule["max_shift"]:
        return False
    if mag <= rule["small_shift"]:
        return after >= before
    return after >= rule["min_ncc_large"] and after - before >= rule["min_gain_large"]


def label_shifts(df: pd.DataFrame, rule: Optional[dict] = None) -> pd.DataFrame:
    """Apply the first-pass NCC rule and then slide consistency to raw estimates.

    ``df`` holds RAW_COLUMNS for every ROI of each slide concerned.
    """
    rule = dict(DEFAULT_RULE) if rule is None else rule
    df = df.copy()
    failed = df["error"].fillna("").astype(str).ne("")
    ok = [not bad and first_pass_ok(dy, dx, before, after, rule)
          for bad, dy, dx, before, after in zip(failed, df["est_dy"], df["est_dx"],
                                                df["ncc_before"], df["ncc_after"])]
    df["shift_status"] = np.where(failed, "error", np.where(ok, "accepted", "rejected"))
    df["shift_dy"] = np.where(ok, df["est_dy"], 0.0)
    df["shift_dx"] = np.where(ok, df["est_dx"], 0.0)
    df["shift_px"] = np.hypot(df["shift_dy"], df["shift_dx"])
    return apply_slide_consistency(df, rule)


def apply_slide_consistency(df: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Second pass: accept large rejected estimates that match their slide's accepted offset."""
    df = df.copy()
    big = df["shift_status"].eq("accepted") & (df["shift_px"] > rule["small_shift"])
    ref = (df[big].groupby("case_id").agg(n=("shift_px", "size"), mdy=("shift_dy", "median"),
                                          mdx=("shift_dx", "median")))
    ref = ref[ref["n"] >= rule["slide_min_n"]]
    est = np.hypot(df["est_dy"], df["est_dx"])
    cand = df["shift_status"].eq("rejected") & (est > rule["small_shift"]) & df["case_id"].isin(ref.index)
    for i in np.flatnonzero(cand.to_numpy()):
        r = df.iloc[i]
        m = ref.loc[r["case_id"]]
        if (np.hypot(r["est_dy"] - m["mdy"], r["est_dx"] - m["mdx"]) <= rule["slide_tol"]
                and r["ncc_after"] - r["ncc_before"] >= rule["slide_min_gain"]
                and est.iloc[i] <= rule["max_shift"]):
            df.iloc[i, df.columns.get_loc("shift_dy")] = r["est_dy"]
            df.iloc[i, df.columns.get_loc("shift_dx")] = r["est_dx"]
            df.iloc[i, df.columns.get_loc("shift_status")] = "accepted_slide_consistent"
    df["shift_px"] = np.hypot(df["shift_dy"], df["shift_dx"])
    return df


def pair_rois(roi_root: Path, slides: Optional[pd.DataFrame] = None,
              reference: str = REFERENCE, baseline: str = BASELINE) -> list[tuple]:
    """Every ROI present in both ``<roi_root>/<baseline>`` and ``<roi_root>/<reference>``.

    Returns (case_id, x, y, original_path, reference_path) tuples sorted by ROI
    key, restricted to the slides of ``slides`` when it is given.
    """
    roi_root = Path(roi_root)
    originals = index_roi_dir(roi_root / baseline)
    references = index_roi_dir(roi_root / reference)
    keep = None if slides is None else set(slides["case_id"].astype(str))
    keep_keys = [k for k in set(originals) ^ set(references) if keep is None or k[0] in keep]
    only_ref = sorted(k for k in keep_keys if k in references)
    only_orig = sorted(k for k in keep_keys if k in originals)
    for label, keys in ((f"{reference} only", only_ref), (f"{baseline} only", only_orig)):
        if keys:
            c, x, y = keys[0]
            print(f"[shift] note: {len(keys)} ROI(s) with an image in {label} are skipped, "
                  f"e.g. {c}_{x}_{y}", flush=True)
    work = []
    for key in sorted(set(originals) & set(references)):
        case_id, x, y = key
        if keep is not None and case_id not in keep:
            continue
        work.append((case_id, x, y, originals[key], references[key]))
    return work


def estimate_shifts(work: Sequence[tuple], workers: int = DEFAULT_WORKERS) -> pd.DataFrame:
    """Raw estimates (RAW_COLUMNS) for the given pairs, sorted by ROI key."""
    rows = []
    if workers <= 1:
        for item in _progress(work, len(work), "residual shift"):
            rows.append(estimate(item))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(estimate, w) for w in work]
            for fut in _progress(as_completed(futs), len(futs), "residual shift"):
                rows.append(fut.result())
    return (pd.DataFrame(rows, columns=RAW_COLUMNS)
            .sort_values(["case_id", "x_coord", "y_coord"]).reset_index(drop=True))


def compute_shifts(roi_root: Path, slides: Optional[pd.DataFrame] = None,
                   rule: Optional[dict] = None, workers: int = DEFAULT_WORKERS) -> pd.DataFrame:
    """Residual shift table (SHIFT_COLUMNS) for every Original/reference ROI pair.

    Raises when no pair is found or when the estimation fails for every pair.
    """
    rule = dict(DEFAULT_RULE) if rule is None else {**DEFAULT_RULE, **rule}
    roi_root = Path(roi_root)
    work = pair_rois(roi_root, slides)
    if not work:
        scope = "" if slides is None else " of a slide in the slides table"
        raise FileNotFoundError(
            f"No {BASELINE}/{REFERENCE} ROI pair{scope} under {roi_root}. Nothing written.")
    print(f"[shift] {len(work)} {BASELINE}/{REFERENCE} pairs", flush=True)
    if slides is not None:
        without = sorted(set(slides["case_id"].astype(str)) - {w[0] for w in work})
        if without:
            print(f"[shift] note: no ROI pair for {len(without)} slide(s) of the slides table, "
                  f"e.g. {without[:5]}", flush=True)
    raw = estimate_shifts(work, workers)
    out = label_shifts(raw, rule).reindex(columns=SHIFT_COLUMNS)
    if out["shift_status"].eq("error").all():
        raise RuntimeError(f"The shift estimation failed for every ROI pair, e.g. "
                           f"{out['error'].iloc[0]}. Nothing written.")
    return out


def write_shifts(table: pd.DataFrame, out_dir: Path) -> Path:
    """Write the shift table to ``<out_dir>/shift/residual_shift.csv`` (atomically)."""
    path = shift_csv_path(out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    table.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def run_shift(roi_root: Path, out_dir: Path, slides: Optional[pd.DataFrame] = None,
              rule: Optional[dict] = None, workers: int = DEFAULT_WORKERS) -> pd.DataFrame:
    """Compute and write the residual shift table; returns it."""
    table = compute_shifts(roi_root, slides=slides, rule=rule, workers=workers)
    path = write_shifts(table, out_dir)
    print(f"[shift] wrote {path}: {table['shift_status'].value_counts().to_dict()}", flush=True)
    return table


def _cli(args: argparse.Namespace) -> None:
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    rule = {"small_shift": args.small_shift, "min_ncc_large": args.min_ncc_large,
            "min_gain_large": args.min_gain_large, "max_shift": args.max_shift,
            "slide_min_n": args.slide_min_n, "slide_tol": args.slide_tol,
            "slide_min_gain": args.slide_min_gain}
    run_shift(args.rois, args.out, slides=read_slides(args.slides), rule=rule,
              workers=args.workers)


def register(subparsers: Any) -> None:
    """Add the ``shift`` subcommand to an argparse subparsers object."""
    p = subparsers.add_parser(
        "shift",
        help="residual translation between each Original ROI and its reference ROI",
        description="Measure the residual translation between every "
                    f"{BASELINE}/{REFERENCE} ROI pair and accept or reject it by NCC rules; "
                    "writes <out>/shift/residual_shift.csv.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--rois", type=Path, required=True,
                   help=f"ROI root holding {REFERENCE}/ and {BASELINE}/")
    p.add_argument("--out", type=Path, required=True, help="output folder")
    p.add_argument("--slides", type=Path, default=None,
                   help="optional slides table (case_id, group); restricts the ROIs to its slides")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--small-shift", type=float, default=DEFAULT_RULE["small_shift"],
                   help="shifts up to this many px are accepted if they do not lower the NCC")
    p.add_argument("--min-ncc-large", type=float, default=DEFAULT_RULE["min_ncc_large"],
                   help="NCC a larger shift must reach after alignment")
    p.add_argument("--min-gain-large", type=float, default=DEFAULT_RULE["min_gain_large"],
                   help="NCC gain a larger shift must produce")
    p.add_argument("--max-shift", type=float, default=DEFAULT_RULE["max_shift"])
    p.add_argument("--slide-min-n", type=int, default=int(DEFAULT_RULE["slide_min_n"]),
                   help="slide consistency: accepted large shifts needed on the slide")
    p.add_argument("--slide-tol", type=float, default=DEFAULT_RULE["slide_tol"],
                   help="slide consistency: max distance (px) from the slide's median accepted shift")
    p.add_argument("--slide-min-gain", type=float, default=DEFAULT_RULE["slide_min_gain"],
                   help="slide consistency: minimum NCC gain the shift must produce")
    p.set_defaults(func=_cli)
