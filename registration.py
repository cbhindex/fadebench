#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Slide registration with VALIS.

Register either ONE pair (mode=single) or MANY pairs from a CSV
(mode=batch), warp the moving slide to the reference, and export the
registered slides as pyramidal OME-TIFFs.

Conventions
-----------
- For each pair, the **reference** (--ref in single mode, "destain_restain"
  column in the CSV) is the fixed image. The **moving** slide (--mov in
  single mode, "original" column in the CSV) is warped onto the reference.
- Outputs are written into two subfolders under --outdir:
    * registration_reports/  (VALIS reports + cached registration)
    * registered_slides/     (the warped OME-TIFFs)

All heavy lifting (registrar construction, register(), warp_and_save_slides())
lives in `utils/img_registration.py::register_pair`. The torch.Tensor.numpy
monkey-patch is also in utils.

Usage
-----
  # Single mode
  python registration.py --mode single \\
      --ref /path/to/reference.svs \\
      --mov /path/to/moving.svs \\
      --outdir /path/to/out

  # Batch mode
  python registration.py --mode batch \\
      --srcdir /path/to/all_wsis \\
      --pairs_csv /path/to/pairs.csv \\
      --outdir /path/to/out

CSV (batch mode) must have headers "original" and "destain_restain":
the destain_restain column = reference (fixed), the original column = moving.
"""

import argparse
import csv
import os
import sys

from utils.img_registration import (
    install_cuda_tensor_numpy_patch, register_pair, str2bool, pick_src_dir,
)


def _add_shared_args(ap):
    ap.add_argument("--outdir",     required=True, type=str,
                    help="Output folder. Will create registration_reports/ and registered_slides/ subfolders.")
    ap.add_argument("--crop",       default="reference", choices=["reference", "overlap", "all"],
                    help="'reference' = keep region overlapping the reference; 'overlap' = intersection; 'all' = no crop.")
    ap.add_argument("--nonrigid",   default="true", type=str,
                    help="Apply non-rigid (optical-flow) warping when saving. true/false.")
    ap.add_argument("--max_processed_dim", type=int, default=1500,
                    help="Max dimension (px) for rigid-registration thumbnails.")
    ap.add_argument("--max_nonrigid_dim",  type=int, default=1200,
                    help="Max dimension (px) for the non-rigid step.")
    ap.add_argument("--compression", default="jpeg", type=str,
                    choices=["lzw", "jpeg", "jp2k", "deflate"],
                    help="OME-TIFF compression: lzw/deflate (lossless), jpeg/jp2k (lossy, uint8 only).")
    ap.add_argument("--quality",     type=int, default=90,
                    help="Q factor for lossy JPEG/JP2K (ignored for lossless).")


def _setup_outdirs(outdir: str):
    os.makedirs(outdir, exist_ok=True)
    results_dst_dir = os.path.join(outdir, "registration_reports")
    registered_slide_dst_dir = os.path.join(outdir, "registered_slides")
    os.makedirs(registered_slide_dst_dir, exist_ok=True)
    return results_dst_dir, registered_slide_dst_dir


def _run_single(args):
    install_cuda_tensor_numpy_patch()
    if not os.path.isfile(args.ref):
        raise FileNotFoundError(f"--ref not found: {args.ref}")
    if not os.path.isfile(args.mov):
        raise FileNotFoundError(f"--mov not found: {args.mov}")
    results_dst_dir, registered_slide_dst_dir = _setup_outdirs(args.outdir)

    ok = register_pair(
        ref_path=args.ref, mov_path=args.mov,
        results_dst_dir=results_dst_dir,
        registered_slide_dst_dir=registered_slide_dst_dir,
        src_dir=pick_src_dir(args.ref, args.mov),
        crop=args.crop, nonrigid=str2bool(args.nonrigid),
        max_processed_dim=args.max_processed_dim,
        max_nonrigid_dim=args.max_nonrigid_dim,
        compression=args.compression, quality=args.quality,
    )

    from valis import registration
    try:
        registration.kill_jvm()
    except Exception:
        pass

    if ok:
        print("\nRegistration complete.")
        print(f"Reports:    {results_dst_dir}")
        print(f"OME-TIFFs:  {registered_slide_dst_dir}")
    else:
        sys.exit(1)


def _run_batch(args):
    install_cuda_tensor_numpy_patch()
    if not os.path.isdir(args.srcdir):
        raise NotADirectoryError(f"--srcdir not found: {args.srcdir}")
    src_dir = os.path.abspath(args.srcdir)

    pairs = []
    with open(args.pairs_csv, newline="") as f:
        reader = csv.DictReader(f)
        required = {"original", "destain_restain"}
        if not required.issubset({c.strip().lower() for c in (reader.fieldnames or [])}):
            print('ERROR: CSV must contain headers "original" and "destain_restain".', file=sys.stderr)
            sys.exit(1)
        for row in reader:
            mov_name = (row.get("original") or "").strip()
            ref_name = (row.get("destain_restain") or "").strip()
            if not mov_name or not ref_name:
                continue
            pairs.append((os.path.join(src_dir, ref_name), os.path.join(src_dir, mov_name)))

    if not pairs:
        print("No valid pairs found in CSV.", file=sys.stderr)
        sys.exit(1)
    if not any(os.path.isfile(ref_path) and os.path.isfile(mov_path) for ref_path, mov_path in pairs):
        print(f"None of the listed pairs exists under {src_dir}. Nothing written.", file=sys.stderr)
        sys.exit(1)
    results_dst_dir, registered_slide_dst_dir = _setup_outdirs(args.outdir)

    total = len(pairs)
    success = failed = 0
    for idx, (ref_path, mov_path) in enumerate(pairs, start=1):
        print(f"\n=== Pair {idx}/{total} ===")
        print(f"Reference (fixed): {ref_path}")
        print(f"Moving (warped) : {mov_path}")
        if not os.path.isfile(ref_path):
            print("  SKIP: reference not found", file=sys.stderr); failed += 1; continue
        if not os.path.isfile(mov_path):
            print("  SKIP: moving not found",    file=sys.stderr); failed += 1; continue
        ok = register_pair(
            ref_path=ref_path, mov_path=mov_path,
            results_dst_dir=results_dst_dir,
            registered_slide_dst_dir=registered_slide_dst_dir,
            src_dir=src_dir,
            crop=args.crop, nonrigid=str2bool(args.nonrigid),
            max_processed_dim=args.max_processed_dim,
            max_nonrigid_dim=args.max_nonrigid_dim,
            compression=args.compression, quality=args.quality,
        )
        # Tear down JVM between iterations so VALIS state doesn't leak
        try:
            from valis import registration
            registration.kill_jvm()
        except Exception:
            pass
        if ok:
            success += 1
            print("  Done.")
        else:
            failed += 1

    print("\nBatch registration complete.")
    print(f"Reports dir:    {results_dst_dir}")
    print(f"OME-TIFFs dir:  {registered_slide_dst_dir}")
    print(f"Total pairs:    {total}")
    print(f"Succeeded:      {success}")
    print(f"Failed/Skipped: {failed}")
    if success == 0:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(
        description="Slide registration with VALIS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--mode", required=True, choices=["single", "batch"])

    # single-mode args
    ap.add_argument("--ref", help="[single] Path to the reference slide (fixed).")
    ap.add_argument("--mov", help="[single] Path to the moving slide (will be warped).")

    # batch-mode args
    ap.add_argument("--srcdir",    help="[batch] Directory containing all slides referenced in the CSV.")
    ap.add_argument("--pairs_csv", help='[batch] CSV with headers "original" and "destain_restain" (filenames with extensions).')

    _add_shared_args(ap)
    args = ap.parse_args()

    if args.mode == "single" and not (args.ref and args.mov):
        ap.error("--mode single requires --ref and --mov")
    if args.mode == "batch" and not (args.srcdir and args.pairs_csv):
        ap.error("--mode batch requires --srcdir and --pairs_csv")

    if args.mode == "single":
        _run_single(args)
    else:
        _run_batch(args)


if __name__ == "__main__":
    main()
