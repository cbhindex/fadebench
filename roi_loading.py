#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WSI patch extraction using cuCIM, from Trident-generated .h5 coords.

Two execution modes — pick with --mode:

  single  Process one WSI given via --wsi and --coords.
  batch   Process many (wsi, coords) pairs listed in a CSV
          (--pairs_csv) with columns "wsi" and "coords",
          where filenames are looked up under --wsi_dir and --coords_dir.

The heavy lifting (GPU-accelerated patch read + save) lives in
`utils/roi_loading.py::process_slide`. This file is just the CLI wrapper
that selects between single-WSI and batch-CSV invocations.

Output structure
----------------
A subdirectory named after each WSI (without extension) is created under
--out_dir, containing patch images named `{WSI_name}_{x}_{y}.tif`.

Usage
-----
  # Single mode
  python roi_loading.py --mode single \\
      --wsi    /path/to/slide.ndpi \\
      --coords /path/to/slide_patches.h5 \\
      --out_dir /path/to/out

  # Batch mode
  python roi_loading.py --mode batch \\
      --wsi_dir    /path/to/wsi_dir \\
      --coords_dir /path/to/coords_dir \\
      --pairs_csv  /path/to/pairs.csv \\
      --out_dir    /path/to/out
"""

import argparse
import csv
import math
import os

import torch
from tqdm import tqdm

from utils.roi_loading import process_slide


def _device_and_level(gpu: int, mag: int):
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    scan_power  = 40.0
    desired_mag = float(max(mag, 1))
    level = 0 if desired_mag >= scan_power else max(0, int(round(math.log(scan_power / desired_mag, 2))))
    return device, level


def _run_single(args, device, level):
    if not os.path.isfile(args.wsi):
        raise FileNotFoundError(f"--wsi not found: {args.wsi}")
    if not os.path.isfile(args.coords):
        raise FileNotFoundError(f"--coords not found: {args.coords}")
    process_slide(
        slide_path=args.wsi, coords_path=args.coords,
        out_dir=args.out_dir, batch_size=args.batch_size,
        device=device, level=level,
    )


def _run_batch(args, device, level):
    if not os.path.isdir(args.wsi_dir):
        raise NotADirectoryError(f"--wsi_dir not found: {args.wsi_dir}")
    if not os.path.isdir(args.coords_dir):
        raise NotADirectoryError(f"--coords_dir not found: {args.coords_dir}")
    if not os.path.isfile(args.pairs_csv):
        raise FileNotFoundError(f"--pairs_csv not found: {args.pairs_csv}")

    pairs = []
    with open(args.pairs_csv, newline="") as f:
        reader = csv.DictReader(f)
        headers = {h.strip().lower() for h in (reader.fieldnames or [])}
        if not {"wsi", "coords"}.issubset(headers):
            raise ValueError('CSV must contain headers "wsi" and "coords".')
        for row in reader:
            wsi_name    = (row.get("wsi")    or row.get("WSI")    or "").strip()
            coords_name = (row.get("coords") or row.get("COORDS") or "").strip()
            if not wsi_name or not coords_name:
                continue
            pairs.append((
                os.path.join(args.wsi_dir, wsi_name),
                os.path.join(args.coords_dir, coords_name),
            ))

    if not pairs:
        raise RuntimeError("No valid (wsi, coords) pairs found in CSV.")
    if not any(os.path.isfile(wsi_path) and os.path.isfile(coords_path) for wsi_path, coords_path in pairs):
        raise RuntimeError(f"None of the listed (wsi, coords) pairs exists under {args.wsi_dir} and "
                           f"{args.coords_dir}. Nothing written.")

    skipped = []
    for wsi_path, coords_path in tqdm(pairs, desc="Processing WSIs", unit="slide"):
        if not os.path.isfile(wsi_path):
            print(f"[SKIP] WSI not found: {wsi_path}")
            skipped.append((wsi_path, coords_path, "missing_wsi"))
            continue
        if not os.path.isfile(coords_path):
            print(f"[SKIP] Coords not found: {coords_path}")
            skipped.append((wsi_path, coords_path, "missing_coords"))
            continue
        try:
            process_slide(
                slide_path=wsi_path, coords_path=coords_path,
                out_dir=args.out_dir, batch_size=args.batch_size,
                device=device, level=level,
            )
        except Exception as e:
            print(f"[ERROR] Failed on {os.path.basename(wsi_path)}: {e}")
            skipped.append((wsi_path, coords_path, f"error:{e}"))

    if skipped:
        print("\nSummary of skipped pairs:")
        for w, c, reason in skipped:
            print(f"  - WSI: {w}\n    H5 : {c}\n    Reason: {reason}\n")
        if len(skipped) == len(pairs):
            raise RuntimeError("No slide could be processed.")


def main():
    ap = argparse.ArgumentParser(
        description="WSI patch extraction using cuCIM (Trident coords).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--mode", required=True, choices=["single", "batch"],
                    help="Process a single WSI (single) or many from a CSV (batch).")

    # single-mode args
    ap.add_argument("--wsi",    type=str, help="[single] Path to one WSI file.")
    ap.add_argument("--coords", type=str, help="[single] Path to the matching *_patches.h5 file.")

    # batch-mode args
    ap.add_argument("--wsi_dir",    type=str, help='[batch] Directory containing the WSIs listed in the CSV.')
    ap.add_argument("--coords_dir", type=str, help='[batch] Directory containing the *_patches.h5 coords files.')
    ap.add_argument("--pairs_csv",  type=str, help='[batch] CSV with headers "wsi","coords" (filenames with extensions).')

    # shared args
    ap.add_argument("--out_dir",    type=str, required=True, help="Output dir; one subfolder per WSI.")
    ap.add_argument("--batch_size", type=int, default=64, help="Patches per GPU batch.")
    ap.add_argument("--gpu",        type=int, default=0,  help="CUDA device index; patch reading uses cuCIM and CuPy and needs a CUDA GPU.")
    ap.add_argument("--mag",        type=int, default=40, help="Read magnification, assuming a 40× scan: pyramid level round(log2(40 / mag)) is read, which equals mag only when each level halves the resolution (default 40 = level 0).")

    args = ap.parse_args()
    device, level = _device_and_level(args.gpu, args.mag)

    if args.mode == "single":
        missing = [name for name, val in [("--wsi", args.wsi), ("--coords", args.coords)] if not val]
        if missing:
            ap.error(f"--mode single requires: {' '.join(missing)}")
        _run_single(args, device, level)
    else:
        missing = [name for name, val in [("--wsi_dir", args.wsi_dir),
                                          ("--coords_dir", args.coords_dir),
                                          ("--pairs_csv", args.pairs_csv)] if not val]
        if missing:
            ap.error(f"--mode batch requires: {' '.join(missing)}")
        _run_batch(args, device, level)


if __name__ == "__main__":
    main()
