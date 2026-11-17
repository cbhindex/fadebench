#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Make pyramidal TIFFs (OpenSlide-friendly) from ROI tiles listed in a CSV. Cell 
segmentation using CellViT++ only takes pyramidal images or slides as input.

CSV format (header optional):
  base_name, X_coord, Y_coord, SSIM
example:
  A_12,100500,16500,0.7324

Folder structure (source):
  {source_root}/.../{base_name}[{suffix}].ome/{base_name}[{suffix}].ome_{X}_{Y}[_{method}].tif
  where {suffix} (_original, _pre, _post, _desres, _post_rescan, -PDR) is dropped when
  matching the CSV base_name and _{method} is the batch-mode suffix of
  colour_normalisation.py; e.g. SDR_1_desres.ome/SDR_1_desres.ome_115500_46500.tif,
  A_12.ome_51000_9000_reinhard.tif

Output:
  All converted files are written directly under --out_dir (flat), named:
    {source_filename with ".ome" removed}

Notes:
  - JPEG compression with configurable quality (default 90).
  - Multiprocessing with a global progress bar.
  - Skips rows where no matching source file is found.
"""

# Packages import
import argparse
import csv
import os
import re
from tqdm import tqdm
from pathlib import Path

from multiprocessing import Pool, cpu_count

import pyvips

# Define helper functions
def parse_csv_rows(csv_path: Path):
    """
    Yield (base, x, y) from csv. Header is optional; extra columns are ignored.
    """
    with csv_path.open(newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 3:
                continue
            base = row[0].strip()
            # try parse coords
            try:
                x = int(row[1])
                y = int(row[2])
            except ValueError:
                # likely header row
                continue
            yield base, x, y

# strip trailing suffixes like: _original, _pre, _post, _desres, _post_rescan, -PDR
_SUFFIX_CLEAN_RE = re.compile(r'(?:_original|_pre|_post|_desres|_post_rescan|-PDR)$', re.IGNORECASE)

def _normalize_base(raw: str) -> str:
    """Remove known trailing suffixes from the base name."""
    b = raw
    while True:
        nb = _SUFFIX_CLEAN_RE.sub('', b)
        if nb == b:
            return b
        b = nb

def build_index(source_root: Path):
    """
    Build a lookup dict mapping (base, x, y) -> Path for all ROI tiles under source_root.
    Matches filenames like:
      A_12.ome_51000_9000_reinhard.tif
      SDR_70_original.ome_99000_52500_reinhard.tif
      case17_pre.ome_99000_21000_reinhard.tif
      A_12-PDR.ome_51000_9000.tif
      SDR_16_desres.ome_67500_69000.tif
      case18_post_rescan.ome_9000_66000.tif
      case17_post.ome_99000_19500.tif
      A_27.ome_94500_66000.tif
      SDR_69_original.ome_9000_54000.tif
      case14_pre.ome_9000_64500.tif
      case18_pre.ome_9000_43500.tif
    and normalizes base to drop suffixes (e.g., SDR_70_original -> SDR_70).
    """
    index = {}
    FILE_RE = re.compile(
        r'^(?P<raw>.+?)(?:\.ome)?_(?P<x>\d+)_(?P<y>\d+)(?:_[^.]*)?\.tif$',
        re.IGNORECASE,
    )

    print(f"Indexing files under {source_root} ...")
    for dirpath, _, filenames in tqdm(os.walk(source_root), desc="Indexing folders"):
        for fn in filenames:
            m = FILE_RE.match(fn)
            if not m:
                continue
            raw = m.group('raw')                               # e.g. 'SDR_70_original'
            base = _normalize_base(raw)                        # -> 'SDR_70'
            x = int(m.group('x'))
            y = int(m.group('y'))
            index[(base, x, y)] = Path(dirpath) / fn

    print(f"Indexed {len(index)} ROI tiles.")
    return index

# Define function for pyramidal tiff file generation
def convert_to_pyramidal(src: Path, dst: Path, tile: int, quality: int):
    """
    Read src with pyvips and write a tiled, JPEG-compressed pyramidal BigTIFF at dst.
    """
    # sequential access reduces memory footprint on large images
    image = pyvips.Image.new_from_file(str(src), access="sequential")
    dst.parent.mkdir(parents=True, exist_ok=True)

    image.tiffsave(
        str(dst),
        tile=True,
        pyramid=True,
        bigtiff=True,
        tile_width=tile,
        tile_height=tile,
        compression="jpeg",
        Q=quality,
    )

# Define multi-processing workers
def _worker(task):
    """
    task: (src_path_str, out_dir_str, tile, quality)
    Returns output path on success, or None on failure.
    """
    src_path_str, out_dir_str, tile, quality = task
    try:
        src = Path(src_path_str)
        out_dir = Path(out_dir_str)
        stem = src.name.replace(".ome", "")
        dst = out_dir / stem
        if dst.exists():
            return str(dst)  # already done
        convert_to_pyramidal(src, dst, tile, quality)
        return str(dst)
    except Exception:
        return None

# Define the main function
def main():
    ap = argparse.ArgumentParser(description="Wrap ROI tiles into pyramidal TIFFs with JPEG compression.")
    ap.add_argument("--csv", required=True, help="Path to CSV: base,x,y[,ssim]")
    ap.add_argument("--source_root", required=True, help="Root folder containing ROI tiles (with subfolders).")
    ap.add_argument("--out_dir", required=True, help="Output folder (flat).")
    ap.add_argument("--workers", type=int, default=cpu_count(), help="Number of parallel workers.")
    ap.add_argument("--tile", type=int, default=512, help="Tile size for pyramidal TIFF (default 512).")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality (default 90).")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    source_root = Path(args.source_root)
    out_dir = Path(args.out_dir)

    # Build task list by resolving each CSV row to a source file
    rows = list(parse_csv_rows(csv_path))
    
    # Build lookup once
    index = build_index(source_root)
    
    tasks = []
    skipped = 0
    for base, x, y in rows:
        src = index.get((base, x, y))
        if src is None:
            skipped += 1
            continue
        tasks.append((str(src), str(out_dir), args.tile, args.quality))

    if not tasks:
        raise SystemExit(f"No CSV row matches a tile under {source_root}. Nothing written.")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Resolved {len(tasks)} tiles from CSV. Skipped {skipped} unmatched rows.")
    print(f"Converting to pyramidal TIFFs → {out_dir}")

    # Multiprocessing with global tqdm progress
    done = 0
    converted = 0
    with Pool(processes=args.workers) as pool:
        for result in tqdm(pool.imap_unordered(_worker, tasks, chunksize=1),
                           total=len(tasks), desc="Retiling to pyramid", unit="tile"):
            # Failed conversions (_worker returns None) are counted too.
            done += 1
            converted += result is not None

    if converted == 0:
        raise SystemExit(f"None of the {done} tiles could be converted.")
    print(f"Finished. {converted} of {done} tiles converted or already present, "
          f"{done - converted} failed. Skipped {skipped} unmatched CSV rows.")

if __name__ == "__main__":
    main()
    