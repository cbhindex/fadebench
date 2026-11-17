#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stain colour-normalisation with torch-staintools — Reinhard / Macenko / Vahadane.

Two execution modes — pick with --mode:

  single  Normalise one --source image to the --target image.
  batch   Normalise every image under --input_dir (recursively, preserving
          subfolder hierarchy) to the same --target image. The
          normaliser is fit ONCE on the target.

Shared helpers live in `utils/colour_normalisation.py` (imread / tensor /
NormalizerBuilder / device-picking) so the CLI wrapper here stays small.

Usage
-----
  # Single mode (output saved alongside the source as <stem>_<method>_normalised.tif)
  python colour_normalisation.py --mode single \\
      --target /path/to/target.tif \\
      --source /path/to/source.tif \\
      --method macenko \\
      --gpu 0

  # Batch mode (output mirrors input dir hierarchy under --output_dir)
  python colour_normalisation.py --mode batch \\
      --target     /path/to/target.tif \\
      --input_dir  /path/to/input_root \\
      --output_dir /path/to/output_root \\
      --method     macenko \\
      --gpu 0 --batch_size 32
"""

import argparse
import os
import sys
from tqdm import tqdm

import torch

from utils.colour_normalisation import (
    imread_rgb, to_bchw_float01, save_tensor_image_bchw_uint8,
    pick_device, build_normalizer,
)


_IMG_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _run_single(args, normalizer, device):
    src_rgb = imread_rgb(args.source)
    src_t   = to_bchw_float01(src_rgb, device)
    out     = normalizer(src_t)

    src_dir, src_name = os.path.split(args.source)
    stem, _ext = os.path.splitext(src_name)
    out_path = os.path.join(src_dir, f"{stem}_{args.method}_normalised.tif")
    save_tensor_image_bchw_uint8(out, out_path)
    print(f"Saved normalised image to: {out_path}")


def _run_batch(args, normalizer, device):
    if not os.path.isdir(args.input_dir):
        raise NotADirectoryError(f"--input_dir not found: {args.input_dir}")

    sources = []
    for root, _dirs, files in os.walk(args.input_dir):
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in _IMG_EXTS:
                continue
            src_path = os.path.join(root, fn)
            rel_dir  = os.path.relpath(root, args.input_dir)
            out_root = os.path.join(args.output_dir, rel_dir) if rel_dir != "." else args.output_dir
            os.makedirs(out_root, exist_ok=True)
            base, ext_out = os.path.splitext(fn)
            sources.append((src_path, os.path.join(out_root, f"{base}_{args.method}{ext_out}")))

    if not sources:
        raise SystemExit("No images found under --input_dir with supported extensions. Nothing written.")

    errors = []
    for i in tqdm(range(0, len(sources), args.batch_size), desc="Normalising batches", unit="batch"):
        batch = sources[i : i + args.batch_size]
        imgs, paths = [], []

        for src_path, out_path in batch:
            try:
                imgs.append(to_bchw_float01(imread_rgb(src_path), device))
                paths.append((src_path, out_path))
            except Exception as e:
                print(f"[ERROR-LOAD] {src_path}: {e}", file=sys.stderr)
                errors.append((src_path, str(e)))
        if not imgs:
            continue

        batch_tensor = torch.cat(imgs, dim=0)
        try:
            out_batch = normalizer(batch_tensor)
        except Exception as e:
            for src_path, _ in paths:
                print(f"[ERROR-NORM] {src_path}: {e}", file=sys.stderr)
                errors.append((src_path, str(e)))
            continue

        for b, (src_path, out_path) in enumerate(paths):
            try:
                save_tensor_image_bchw_uint8(out_batch[b:b + 1], out_path)
            except Exception as e:
                print(f"[ERROR-SAVE] {src_path} -> {out_path}: {e}", file=sys.stderr)
                errors.append((src_path, str(e)))

    if errors:
        print("\nCompleted with errors:", file=sys.stderr)
        for pth, msg in errors:
            print(f" - {pth}: {msg}", file=sys.stderr)
        if len(errors) == len(sources):
            raise SystemExit("No image could be normalised.")
    else:
        print("\nAll images normalised successfully.")


def main():
    ap = argparse.ArgumentParser(
        description="Stain colour-normalisation (Reinhard / Macenko / Vahadane) via torch-staintools.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--mode", required=True, choices=["single", "batch"])
    ap.add_argument("--target", required=True,
                    help="Target image the normaliser is fitted to, once, before every source image is normalised.")
    ap.add_argument("--method", required=True, choices=["reinhard", "macenko", "vahadane"])
    ap.add_argument("--gpu",    type=int, default=0, help="GPU index; -1 to force CPU.")

    # single-mode args
    ap.add_argument("--source", help="[single] Path to the source image to normalise.")

    # batch-mode args
    ap.add_argument("--input_dir",  help="[batch] Root folder of source images (searched recursively).")
    ap.add_argument("--output_dir", help="[batch] Root folder for normalised outputs (mirrors input hierarchy).")
    ap.add_argument("--batch_size", type=int, default=32, help="[batch] Images per torch batch.")

    args = ap.parse_args()

    if args.mode == "single" and not args.source:
        ap.error("--mode single requires --source")
    if args.mode == "batch" and (not args.input_dir or not args.output_dir):
        ap.error("--mode batch requires --input_dir and --output_dir")

    if not os.path.isfile(args.target):
        raise FileNotFoundError(f"--target not found: {args.target}")

    device = pick_device(args.gpu)
    normalizer = build_normalizer(args.method, device)
    normalizer.fit(to_bchw_float01(imread_rgb(args.target), device))

    if args.mode == "single":
        _run_single(args, normalizer, device)
    else:
        _run_batch(args, normalizer, device)


if __name__ == "__main__":
    main()
