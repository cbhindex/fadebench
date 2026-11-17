#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Residual Original -> desres rigid shift for every paired 3000 x 3000 ROI of a
test case.

The ROI pairs come from WSI-to-WSI registration (VALIS). Inside a 3000 px ROI
the Original and its destained-restained (desres) reference still carry a
residual translation, which per-pixel comparisons at identical coordinates
(Delta-E00, CellViT IoU matching) would turn into a spurious difference. This
script measures the residual shift once per ROI so that the colour and CellViT
endpoints can compare the two images in a common frame.

Estimator: phase correlation (skimage.registration.phase_cross_correlation,
normalization="phase", upsample_factor 10) on the summed optical density of both
images at 2x box downsampling, Hann-windowed, NOT blurred (a blur before phase
normalisation pins the peak at zero shift). The returned (shift_dy, shift_dx) is
the translation that registers desres onto the Original:
scipy.ndimage.shift(desres, (shift_dy, shift_dx)) is aligned with the Original.

QC on the normalised cross-correlation (NCC) of the blurred OD images over
their overlap, before and after the shift. A small shift (<= --small_shift px)
is accepted if it does not lower the NCC; a larger shift must reach
ncc_after >= --min_ncc_large AND raise the NCC by >= --min_gain_large, and no
shift may exceed --max_shift px.
Slide consistency (second pass): WSI-level registration can leave an offset
shared by a slide's ROIs, so a large estimate that failed the NCC rule is still accepted
("accepted_slide_consistent") when its slide has at least --slide_min_n accepted
shifts above --small_shift px, the estimate lies within --slide_tol px of their
median, and it raises the NCC by at least --slide_min_gain.
A rejected ROI keeps a zero shift with shift_status "rejected"; an ROI whose
estimation raised keeps a zero shift with shift_status "error". Rows:

  case_id, x_coord, y_coord, shift_dy, shift_dx, shift_px,
  est_dy, est_dx, ncc_before, ncc_after, shift_status, error

where est_* is the raw estimate and shift_* the value to apply (0 if rejected).

Output: output/analysis/registration_residual/residual_shift.csv. The script stops
without writing when it finds no ROI pair of a test case, or when the estimation
fails for every pair.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, shift as ndshift
from skimage.filters import window
from skimage.registration import phase_cross_correlation
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FADEBENCH_DATA_ROOT", PROJECT_ROOT / "data"))
ROI_ROOT = DATA_ROOT / "roi"
DOWN = 2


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


def estimate(args) -> dict:
    """Raw phase-correlation estimate and the NCC before/after it for one ROI pair."""
    case_id, x, y, orig_path, ref_path = args
    row = {"case_id": case_id, "x_coord": x, "y_coord": y, "error": ""}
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
    mag = float(np.hypot(dy, dx))
    if not (np.isfinite(after) and np.isfinite(before)) or mag > rule["max_shift"]:
        return False
    if mag <= rule["small_shift"]:
        return after >= before
    return after >= rule["min_ncc_large"] and after - before >= rule["min_gain_large"]


def label_shifts(df: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Apply the first-pass NCC rule and then slide consistency to raw estimates."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=" ".join(__doc__.split("\n\n")[0].split()),
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--roi_root", default=str(ROI_ROOT))
    ap.add_argument("--split_csv", default=str(PROJECT_ROOT / "train_val_test_split" / "train_val_test_split.csv"))
    ap.add_argument("--out_csv", default=str(PROJECT_ROOT / "output" / "analysis" / "registration_residual"
                                             / "residual_shift.csv"))
    ap.add_argument("--small_shift", type=float, default=8.0,
                    help="shifts up to this many px are accepted if they do not lower the NCC")
    ap.add_argument("--min_ncc_large", type=float, default=0.75,
                    help="NCC a larger shift must reach after alignment")
    ap.add_argument("--min_gain_large", type=float, default=0.05,
                    help="NCC gain a larger shift must produce")
    ap.add_argument("--max_shift", type=float, default=500.0)
    ap.add_argument("--slide_min_n", type=int, default=3,
                    help="slide consistency: accepted large shifts needed on the slide")
    ap.add_argument("--slide_tol", type=float, default=10.0,
                    help="slide consistency: max distance (px) from the slide's median accepted shift")
    ap.add_argument("--slide_min_gain", type=float, default=0.02,
                    help="slide consistency: minimum NCC gain the shift must produce")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    rule = {"small_shift": args.small_shift, "min_ncc_large": args.min_ncc_large,
            "min_gain_large": args.min_gain_large, "max_shift": args.max_shift,
            "slide_min_n": args.slide_min_n, "slide_tol": args.slide_tol,
            "slide_min_gain": args.slide_min_gain}
    cols = ["case_id", "x_coord", "y_coord", "shift_dy", "shift_dx", "shift_px", "est_dy", "est_dx",
            "ncc_before", "ncc_after", "shift_status", "error"]
    roi = Path(args.roi_root)
    split = pd.read_csv(args.split_csv)
    test = set(split.loc[split["split"] == "test", "case_ID"].astype(str))
    work = []
    for p in sorted((roi / "roi_3000_original").glob("*.tif")):
        case_id, x, y = p.stem.rsplit("_", 2)
        if case_id not in test:
            continue
        ref = roi / "roi_3000_desres" / p.name
        if ref.is_file():
            work.append((case_id, int(x), int(y), p, ref))
    if not work:
        raise SystemExit(f"[residual] no Original/desres ROI pair of a test case under {roi} "
                         f"(test cases from {args.split_csv}): check FADEBENCH_DATA_ROOT or --roi_root, "
                         "and --split_csv. Nothing written.")
    print(f"[residual] {len(work)} Original/desres pairs")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(estimate, w) for w in work]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="residual shift"):
            rows.append(fut.result())
    raw = (pd.DataFrame(rows, columns=["case_id", "x_coord", "y_coord", "est_dy", "est_dx", "ncc_before",
                                       "ncc_after", "error"])
           .sort_values(["case_id", "x_coord", "y_coord"]).reset_index(drop=True))
    out = label_shifts(raw, rule).reindex(columns=cols)
    if out["shift_status"].eq("error").all():
        raise SystemExit(f"[residual] the estimation failed for every ROI pair, e.g. {out['error'].iloc[0]}. "
                         "Nothing written.")
    path = Path(args.out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    out.to_csv(tmp, index=False)
    tmp.replace(path)
    print(f"[residual] wrote {path}: {out['shift_status'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
