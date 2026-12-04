#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Year of staining and baseline colour difference of the cohort-1 and cohort-3 slides.

Question. Does the colour difference between a faded Original and its paired
destained-restained (desres) reference grow with the time since the slide was
stained?

Population. Every cohort-1 slide (``SDR_<n>``) and every cohort-3 slide
(``case<nn>``) of the split CSV: training, validation and test alike, because
no normaliser is involved (all cohort-3 slides are test slides). The year each
slide was stained and its tumour type are read from
``metadata/slide_staining_year.csv`` (columns slide_id, tumour_type,
staining_year); every cohort-1 and cohort-3 slide of the split must have a
row. For cohort 3 the tumour_type column names the tissue
('gastrointestinal biopsy'); it is not used to stratify. Cohort 2 has no
staining year and is not used.

Measurement, per ROI pair (every 3000 x 3000 px pair of the slide):
  - the residual Original -> desres shift and its acceptance rule, with the
    functions and default rule of analysis/registration_residual.py (slide
    consistency taken over all ROI pairs of the slide);
  - the registration-compensated, tissue-masked Delta-E00 of the Original
    against desres, with the functions and settings of analysis/delta_e_batch.py
    (Gaussian sigma 2 px, OD threshold 0.15, up to 200,000 sampled tissue
    pixels);
  - the test set's ROI rules, applied to every slide alike: reference tissue
    fraction of at least 0.10 (analysis/roi_eligibility.py), and at most 1%
    pure-black pixels (max RGB <= 10 after a LANCZOS resize to half size) in the
    Original and in the reference, the rule behind the curated black-pixel
    exclusions of metadata/roi_qc_exclusions.csv.
On the test slides the ROI values equal those of
output/analysis/delta_e_registered/delta_e_original.csv.

Estimator. Each slide is summarised by the median Delta-E00 over its kept ROIs
(the baseline colour difference S of the slide). The staining year is related
to S by Spearman's rank correlation, separately for the two cohorts. Cohort 1:
within each named tumour type, and pooled within tumour types (year and S
ranked inside each type, the ranks centred and divided by the type's size,
then correlated across all slides). Cohort 3: over all its slides. 95% CIs are
percentile intervals from --n_boot bootstrap resamples of slides drawn with
replacement (within tumour types in cohort 1), with fixed seeds. No rho is
given for 'other', which mixes several tumour types, or for the training,
validation and test rows, which describe the years and S only.

Outputs (--out_dir, default output/analysis/slide_age/):
  slide_age_by_slide.csv  one row per slide, cohort-1 slides first:
      slide_id, split, tumour_type, staining_year, n_roi_pairs, n_roi_used,
      n_excluded_tissue, n_excluded_black, n_roi_error, n_shift_rejected,
      baseline_delta_e_median. An ROI excluded by both rules is counted under
      tissue.
  slide_age_summary.csv   one row per stratum: stratum_kind, stratum,
      n_slides, year_median, year_min, year_max, baseline_median, baseline_q25,
      baseline_q75, spearman_rho, rho_ci_low, rho_ci_high, n_boot_valid. The
      rows are 'all' (cohort 1, rho pooled within tumour types), each cohort-1
      tumour type, each set of cohort 1, then 'cohort' (cohort 3).

The script stops without writing when an input is missing, a cohort-1 or
cohort-3 slide of the split has no staining year or no ROI pair, or a slide is
left without a usable ROI.
"""

from __future__ import annotations

import os

# One BLAS/OpenMP thread per worker process, as in analysis/delta_e_batch.py.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, shift as ndshift
from scipy.stats import rankdata
from skimage.filters import window
from skimage.registration import phase_cross_correlation
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis import delta_e_batch as dE  # noqa: E402
from analysis import registration_residual as rr  # noqa: E402

DATA_ROOT = Path(os.environ.get("FADEBENCH_DATA_ROOT", PROJECT_ROOT / "data"))

# The default acceptance rule of analysis/registration_residual.py.
RESIDUAL_RULE = {"small_shift": 8.0, "min_ncc_large": 0.75, "min_gain_large": 0.05,
                 "max_shift": 500.0, "slide_min_n": 3, "slide_tol": 10.0,
                 "slide_min_gain": 0.02}
# The settings of analysis/run_delta_e_registered.sh and analysis/delta_e_batch.py.
BLUR_SIGMA = 2.0
MASK_BETA = dE.MASK_BETA
SUBSAMPLE_PIXELS = 200_000
TISSUE_FLOOR = 0.10           # analysis/roi_eligibility.py --tissue_floor
BLACK_MAX_RGB = 10            # pure black: every channel <= 10
BLACK_MAX_FRACTION = 0.01     # more than 1% pure-black pixels excludes the ROI
BOOTSTRAP_SEED = 20_261_125
COHORT3_SEED = BOOTSTRAP_SEED + 100   # cohort 1 uses BOOTSTRAP_SEED + 0 to + number of tumour types
SETS = ["train", "val", "test"]
COHORT1_PREFIX, COHORT3_PREFIX = "SDR_", "case"


def _black_fraction(img: Image.Image) -> float:
    small = np.asarray(img.resize((img.width // 2, img.height // 2), Image.LANCZOS))
    return float((small.max(axis=2) <= BLACK_MAX_RGB).mean())


def _od_small(img: Image.Image) -> np.ndarray:
    """registration_residual._od_small() on an image already decoded."""
    small = img.resize((img.width // rr.DOWN, img.height // rr.DOWN), Image.BOX)
    rgb = np.asarray(small, dtype=np.float32)
    return -np.log((rgb + 1.0) / 256.0).sum(axis=2)


def measure_roi(args) -> dict:
    """Shift estimate, black fractions and Original-vs-desres Delta-E00 of one ROI pair.

    The shift estimate repeats registration_residual.estimate() on the decoded
    images. Delta-E is computed at the estimated shift and, when the estimate
    fails the first-pass rule (so that it may end up rejected), also at zero
    shift; select_rows() keeps the one the final shift status calls for.
    """
    case_id, x, y, orig_path, ref_path = args
    row = {"case_id": case_id, "x_coord": x, "y_coord": y, "error": ""}
    try:
        oimg = Image.open(orig_path).convert("RGB")
        rimg = Image.open(ref_path).convert("RGB")
        row["black_fraction_original"] = _black_fraction(oimg)
        row["black_fraction_reference"] = _black_fraction(rimg)
        a, b = _od_small(oimg), _od_small(rimg)
        w = window("hann", a.shape)
        s, _, _ = phase_cross_correlation(a * w, b * w, upsample_factor=10, normalization="phase")
        row.update(est_dy=float(s[0]) * rr.DOWN, est_dx=float(s[1]) * rr.DOWN)
        b_al = ndshift(b, (s[0], s[1]), order=1, mode="nearest")
        ry, rx = rr._overlap(a.shape[0], s[0]), rr._overlap(a.shape[1], s[1])
        ga, gb, gbal = (gaussian_filter(v, 1.5) for v in (a, b, b_al))
        row.update(ncc_before=rr._ncc(ga[ry, rx], gb[ry, rx]), ncc_after=rr._ncc(ga[ry, rx], gbal[ry, rx]))

        ref = np.array(rimg, dtype=np.float32) / 255.0
        pred = np.array(oimg, dtype=np.float32) / 255.0
        shifts = [("est", row["est_dy"], row["est_dx"])]
        if not rr.first_pass_ok(row["est_dy"], row["est_dx"], row["ncc_before"], row["ncc_after"],
                                RESIDUAL_RULE):
            shifts.append(("zero", 0.0, 0.0))
        for tag, dy, dx in shifts:
            ctx = dE._registered_reference(ref, case_id, x, y, SUBSAMPLE_PIXELS, MASK_BETA, dy, dx, BLUR_SIGMA)
            values = dict(zip(dE.HEADER, dE._registered_row(ctx, pred, case_id, x, y, MASK_BETA, dy, dx,
                                                            "", BLUR_SIGMA)))
            row[f"delta_e_mean_{tag}"] = values["delta_e_mean"]
            row[f"error_{tag}"] = values["error"]
            row["tissue_fraction"] = values["tissue_fraction"]   # unshifted; the same for both
    except Exception as exc:  # recorded, never dropped
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def list_roi_pairs(roi_root: Path, slides: set) -> list:
    """(case_id, x, y, original path, desres path) for every ROI pair of the given slides."""
    work = []
    for entry in os.scandir(roi_root / "roi_3000_original"):
        parsed = dE.parse_roi_name(entry.name)
        if parsed is None or parsed[0] not in slides:
            continue
        ref = roi_root / "roi_3000_desres" / entry.name
        if ref.is_file():
            work.append((*parsed, Path(entry.path), ref))
    return sorted(work, key=lambda w: (w[0], w[1], w[2]))


def measure_slides(roi_root: Path, slides: set, workers: int) -> pd.DataFrame:
    """One row per ROI pair, with the final shift status and the Delta-E00 it selects."""
    work = list_roi_pairs(roi_root, slides)
    missing = sorted(slides - {w[0] for w in work})
    if missing:
        raise SystemExit(f"[slide_age] no Original/desres ROI pair under {roi_root} for {missing[:5]}. "
                         "Nothing written.")
    print(f"[slide_age] {len(work)} ROI pairs from {len(slides)} slides", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Chunked map rather than one submit per ROI pair: thousands of single
        # submits can deadlock the Python 3.10 process pool. Rows are re-sorted
        # in select_rows(), so the order of results does not matter.
        for row in tqdm(pool.map(measure_roi, work, chunksize=16), total=len(work), desc="slide age dE00"):
            rows.append(row)
    return select_rows(pd.DataFrame(rows))


def select_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the residual-shift rule and keep the Delta-E00 of the final shift."""
    df = df.sort_values(["case_id", "x_coord", "y_coord"]).reset_index(drop=True)
    for col in ("est_dy", "est_dx", "ncc_before", "ncc_after", "delta_e_mean_est", "delta_e_mean_zero",
                "error_est", "error_zero", "tissue_fraction", "black_fraction_original",
                "black_fraction_reference"):
        if col not in df:
            df[col] = np.nan
    labelled = rr.label_shifts(df[["case_id", "x_coord", "y_coord", "est_dy", "est_dx", "ncc_before",
                                   "ncc_after", "error"]], RESIDUAL_RULE)
    df["shift_status"] = labelled["shift_status"].to_numpy()
    use_est = df["shift_status"].isin(["accepted", "accepted_slide_consistent"]).to_numpy()
    df["delta_e_mean"] = np.where(use_est, df["delta_e_mean_est"], df["delta_e_mean_zero"])
    df["delta_e_error"] = np.where(use_est, df["error_est"], df["error_zero"])
    failed = df["error"].fillna("").astype(str).ne("")
    if (~failed & ~use_est & df["delta_e_mean_zero"].isna() & df["error_zero"].isna()).any():
        raise RuntimeError("a rejected shift has no zero-shift Delta-E row")
    return df


def summarise_slides(roi: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    failed = (roi["error"].fillna("").astype(str).ne("")
              | roi["delta_e_error"].fillna("").astype(str).ne("")
              | roi["delta_e_mean"].isna())
    low_tissue = ~failed & (roi["tissue_fraction"] < TISSUE_FLOOR)
    black = (~failed & ~low_tissue
             & ((roi["black_fraction_original"] > BLACK_MAX_FRACTION)
                | (roi["black_fraction_reference"] > BLACK_MAX_FRACTION)))
    used = ~failed & ~low_tissue & ~black
    roi = roi.assign(_failed=failed, _low=low_tissue, _black=black, _used=used,
                     _rejected=roi["shift_status"].eq("rejected"))
    rows = []
    for slide, g in roi.groupby("case_id"):
        if not g["_used"].any():
            raise SystemExit(f"[slide_age] {slide} has no usable ROI pair. Nothing written.")
        rows.append({"slide_id": slide, "n_roi_pairs": len(g), "n_roi_used": int(g["_used"].sum()),
                     "n_excluded_tissue": int(g["_low"].sum()), "n_excluded_black": int(g["_black"].sum()),
                     "n_roi_error": int(g["_failed"].sum()), "n_shift_rejected": int(g["_rejected"].sum()),
                     "baseline_delta_e_median": float(g.loc[g["_used"], "delta_e_mean"].median())})
    by_slide = meta.merge(pd.DataFrame(rows), on="slide_id", how="left", validate="one_to_one")
    cols = ["slide_id", "split", "tumour_type", "staining_year", "n_roi_pairs", "n_roi_used",
            "n_excluded_tissue", "n_excluded_black", "n_roi_error", "n_shift_rejected",
            "baseline_delta_e_median"]
    by_slide["_cohort3"] = by_slide["slide_id"].str.startswith(COHORT3_PREFIX)
    by_slide["_n"] = by_slide["slide_id"].str.extract(r"(\d+)$", expand=False).astype(int)
    return by_slide.sort_values(["_cohort3", "_n"])[cols].reset_index(drop=True)


def _centred_ranks(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.empty(len(values))
    for g in np.unique(groups):
        k = groups == g
        out[k] = (rankdata(values[k]) - (k.sum() + 1) / 2) / k.sum()
    return out


def _rho(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Spearman's rho of x and y, ranked within groups (one group: the ordinary rho)."""
    rx, ry = _centred_ranks(x, groups), _centred_ranks(y, groups)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _rho_with_ci(x, y, groups, n_boot: int, seed: int):
    """rho and its percentile CI from bootstrap resamples of slides within groups."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(m, size=len(m), replace=True) for m in members])
        draws[i] = _rho(x[idx], y[idx], groups[idx])
    valid = draws[np.isfinite(draws)]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
    return _rho(x, y, groups), float(lo), float(hi), int(len(valid))


def summarise_strata(by_slide: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    def describe(kind: str, name: str, g: pd.DataFrame, rho=(np.nan, np.nan, np.nan, 0)) -> dict:
        s = g["baseline_delta_e_median"]
        return {"stratum_kind": kind, "stratum": name, "n_slides": len(g),
                "year_median": float(g["staining_year"].median()), "year_min": int(g["staining_year"].min()),
                "year_max": int(g["staining_year"].max()), "baseline_median": float(s.median()),
                "baseline_q25": float(s.quantile(0.25)), "baseline_q75": float(s.quantile(0.75)),
                "spearman_rho": rho[0], "rho_ci_low": rho[1], "rho_ci_high": rho[2], "n_boot_valid": rho[3]}

    c1 = by_slide[by_slide["slide_id"].str.startswith(COHORT1_PREFIX)]
    c3 = by_slide[by_slide["slide_id"].str.startswith(COHORT3_PREFIX)]
    x = c1["staining_year"].to_numpy(float)
    y = c1["baseline_delta_e_median"].to_numpy(float)
    types = c1["tumour_type"].to_numpy()
    rows = [describe("all", "all cohort 1, pooled within tumour types", c1,
                     _rho_with_ci(x, y, types, n_boot, BOOTSTRAP_SEED))]
    counts = c1["tumour_type"].value_counts()
    order = [t for t, _ in sorted(counts.items(), key=lambda kv: (kv[0] == "other", -kv[1], kv[0]))]
    for i, t in enumerate(order, start=1):
        g = c1[c1["tumour_type"] == t]
        rho = (np.nan, np.nan, np.nan, 0)
        if t != "other":
            gx, gy = g["staining_year"].to_numpy(float), g["baseline_delta_e_median"].to_numpy(float)
            rho = _rho_with_ci(gx, gy, np.zeros(len(g)), n_boot, BOOTSTRAP_SEED + i)
        rows.append(describe("tumour_type", t, g, rho))
    for s in SETS:
        rows.append(describe("set", s, c1[c1["split"] == s]))
    if len(c3):
        x3 = c3["staining_year"].to_numpy(float)
        y3 = c3["baseline_delta_e_median"].to_numpy(float)
        rows.append(describe("cohort", "cohort 3", c3,
                             _rho_with_ci(x3, y3, np.zeros(len(c3)), n_boot, COHORT3_SEED)))
    return pd.DataFrame(rows)


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False, lineterminator="\n", float_format="%.6f")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--roi_root", default=str(DATA_ROOT / "roi"),
                    help="Directory holding roi_3000_original/ and roi_3000_desres/.")
    ap.add_argument("--split_csv", default=str(PROJECT_ROOT / "train_val_test_split" / "train_val_test_split.csv"))
    ap.add_argument("--year_csv", default=str(PROJECT_ROOT / "metadata" / "slide_staining_year.csv"),
                    help="slide_id, tumour_type, staining_year for every cohort-1 and cohort-3 slide.")
    ap.add_argument("--out_dir", default=str(PROJECT_ROOT / "output" / "analysis" / "slide_age"))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    roi_root, out_dir = Path(args.roi_root), Path(args.out_dir)
    for p in (roi_root / "roi_3000_original", roi_root / "roi_3000_desres"):
        if not p.is_dir():
            raise SystemExit(f"[slide_age] {p} not found: set FADEBENCH_DATA_ROOT or --roi_root. Nothing written.")
    split = pd.read_csv(args.split_csv)
    split = split[split["case_ID"].astype(str).str.startswith((COHORT1_PREFIX, COHORT3_PREFIX))]
    years = pd.read_csv(args.year_csv)
    meta = split.rename(columns={"case_ID": "slide_id"})[["slide_id", "split"]].merge(
        years, on="slide_id", how="left", validate="one_to_one")
    lacking = meta.loc[meta["staining_year"].isna() | meta["tumour_type"].isna(), "slide_id"].tolist()
    if meta.empty or lacking:
        raise SystemExit(f"[slide_age] no staining year or tumour type in {args.year_csv} for "
                         f"{lacking[:5] or 'any cohort-1 or cohort-3 slide'}. Nothing written.")
    meta["staining_year"] = meta["staining_year"].astype(int)

    roi = measure_slides(roi_root, set(meta["slide_id"]), args.workers)
    by_slide = summarise_slides(roi, meta)
    summary = summarise_strata(by_slide, args.n_boot)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write(by_slide, out_dir / "slide_age_by_slide.csv")
    _write(summary, out_dir / "slide_age_summary.csv")
    print(f"[slide_age] {len(by_slide)} slides, {int(by_slide['n_roi_used'].sum())} ROIs used -> {out_dir}")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
