#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This script is for batch SSIM calculation for destained/restained vs original 
ROI pairs. This script support multi-processing.

For each ROI image pair across two folder hierarchies, compute SSIM score
and write results to a CSV with columns:
  1. basename (the case_id parsed from the ROI file name: SDR_<n> / case<n> / A_<n>)
  2. X_coord
  3. Y_coord
  4. SSIM
Only rows with SSIM > --ssim_threshold (default 0.6) are kept.

"""

# Packages import
import argparse
import re
from pathlib import Path
import csv

from multiprocessing import Pool, cpu_count

from tqdm import tqdm

from analysis_utils.helper_ssim import read_gray, compute_ssim, downscale

# Match: <case_id>_<x>_<y>.tif or .tiff
# case_id: SDR_<n> | case<n> | A_<n>
CASE_XY_RE = re.compile(
    r"^(?P<case>(SDR_\d+|case\d+|A_\d+))_(?P<x>\d+)_(?P<y>\d+)\.tif{1,2}$",
    re.IGNORECASE
)

def extract_case_xy(filename: str):
    """
    Parse ROI tile name:
      SDR_70_99000_34500.tif  -> ("SDR_70", 99000, 34500)
      case17_97500_15000.tif  -> ("case17", 97500, 15000)
      A_12_9000_18000.tif     -> ("A_12", 9000, 18000)
    """
    m = CASE_XY_RE.match(filename)
    if not m:
        return None
    case_id = m.group("case")
    x = int(m.group("x"))
    y = int(m.group("y"))
    return case_id, x, y

# Define Worker for multi-processing purposes
def worker(pair):
    """
    pair: (desres_tile_path, original_tile_path, csv_basename, x, y)
    Returns tuple for CSV or None on failure.
    """
    desres_tile, orig_tile, csv_base, x, y = pair
    a = read_gray(orig_tile)
    b = read_gray(desres_tile)
    if a is None or b is None:
        return None
    try:
        score = compute_ssim(downscale(a, target=512), downscale(b, target=512))
        return (csv_base, x, y, score)
    except Exception:
        return None

# Main function
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compute SSIM for ROI pairs across two folder trees.")
    ap.add_argument("--dir_a", required=True, help="Root of destain/restain ROIs (e.g., roi_3000_desres)")
    ap.add_argument("--dir_b", required=True, help="Root of original ROIs (e.g., roi_3000_original)")
    ap.add_argument("--out_csv", required=True, help="Output CSV path")
    ap.add_argument("--workers", type=int, default=cpu_count(), help="Number of CPU workers")
    ap.add_argument("--ssim_threshold", type=float, default=0.6, help="threshold of ssim")
    args = ap.parse_args()

    dir_a = Path(args.dir_a).resolve()   # desres
    dir_b = Path(args.dir_b).resolve()   # original

    if not dir_a.is_dir() or not dir_b.is_dir():
        raise NotADirectoryError("One of the provided roots is not a directory.")

    # Collect all destain/restain tiles and construct expected original counterparts
    pairs = []
    
    # If your folders are flat, rglob is fine; if nested, also fine.
    # Support both .tif and .tiff
    desres_tiles = list(dir_a.rglob("*.tif")) + list(dir_a.rglob("*.tiff"))
    
    for desres_tile in desres_tiles:
        parsed = extract_case_xy(desres_tile.name)
        if parsed is None:
            continue
        case_id, x, y = parsed
    
        # Expect EXACT same filename exists in dir_b
        orig_tile = (dir_b / desres_tile.name)
        if not orig_tile.is_file():
            # Optional fallback: search anywhere under dir_b
            hits = list(dir_b.rglob(desres_tile.name))
            if len(hits) == 1:
                orig_tile = hits[0]
            else:
                continue
    
        # CSV basename is case_id (e.g., SDR_70 / case17 / A_12)
        pairs.append((str(desres_tile), str(orig_tile), case_id, x, y))

    if not pairs:
        raise RuntimeError("No matching pairs found (check folder names and patterns).")

    print(f"Matched {len(pairs)} ROI pairs. Using {args.workers} workers...")

    results = []
    with Pool(processes=args.workers) as pool:
        for r in tqdm(pool.imap_unordered(worker, pairs, chunksize=1),
                      total=len(pairs), desc="Computing SSIM", unit="pair"):
            if r and r[3] > args.ssim_threshold:   # only keep if SSIM > threshold
                results.append(r)

    if not results:
        raise RuntimeError("No pair could be read and scored above the threshold. Nothing written.")

    # Sort for a clean CSV: by basename then X then Y
    results.sort(key=lambda t: (t[0], t[1], t[2]))

    # Write CSV
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["basename", "X_coord", "Y_coord", "SSIM"])
        wr.writerows(results)

    print(f"Done. Wrote {len(results)} rows to {out_path}")
    