#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reconstruct 3000×3000 ROIs from per-method patch outputs and save them as
pyramidal BigTIFFs.

Two naming conventions — pick with --naming:

  pix2pix   Input patches are pix2pix inference outputs named
              {basename}_{x}_{y}_fake_B.png
            (other *_real_*.png files in the same folder are ignored).
            Patches are 512×512 (defaults: --scale_from 512); the script
            resizes them down to --tile_out (default 500) before stitching.

  stainnet  Input patches are StainNet inference outputs named
              {roi_stem}_{x}_{y}.{ext}
            (any of .png/.tif/.tiff/.jpg/.jpeg). Patches are already 500×500
            (--scale_from 500).

In both conventions {x}_{y} is the `utils/roi_tiling.py` tile suffix, i.e. the
PIL x,y of the tile's top-left corner: {col}_{row}.

Robustness rules
----------------
  * A ROI whose patch count differs from `--expected_patches` (default 36)
    triggers a warning but is still stitched and saved; missing patches stay
    black and are listed in the log. The expected grid is inferred from the
    largest observed coordinates, so patches missing beyond the largest observed
    x or y are not detected: the ROI is saved smaller, and only found_patches <
    expected_patches shows it.
  * Broken / unreadable patches cause the whole ROI to be skipped + logged.
  * Input folder is never modified; outputs go to --output_dir.
  * A row is written to --log_csv for every ROI (ok / skipped + reason).
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from utils.reconstruct import (
    _SUPPORTED_EXTS,
    build_expected_grid, numpy_rgb_to_vips,
    reconstruct_one_roi, save_pyramid_tiff,
)


# ── filename → (stem, x, y) parsers ───────────────────────────────────────────

_NAMING_PRESETS = {
    "pix2pix":  dict(
        pattern     = r"^(?P<stem>.+)_(?P<a>\d+)_(?P<b>\d+)_fake_B\.(?:png|jpg|jpeg)$",
        scale_from  = 512,
    ),
    "stainnet": dict(
        pattern     = r"^(?P<stem>.+)_(?P<a>\d+)_(?P<b>\d+)\.(?:png|tif|tiff|jpg|jpeg)$",
        scale_from  = 500,
    ),
}


def parse_patch_name(filename: str, regex: re.Pattern) -> Optional[Tuple[str, int, int]]:
    m = regex.match(filename)
    if not m:
        return None
    return m.group("stem"), int(m.group("a")), int(m.group("b"))


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Reconstruct 3000×3000 ROIs from method-output patches → pyramidal BigTIFFs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input_dir",  required=True, help="Folder containing the patches.")
    ap.add_argument("--output_dir", required=True, help="Folder to write reconstructed pyramidal TIFFs.")
    ap.add_argument("--log_csv",    required=True, help="CSV path to log per-ROI status (ok / skipped + reason).")

    ap.add_argument("--naming", required=True, choices=["pix2pix", "stainnet"],
                    help="Patch-filename preset.")
    ap.add_argument("--scale_from", type=int, default=None,
                    help="Original patch size produced by the method (resized to --tile_out before stitching). "
                         "Defaults to the --naming preset's value (pix2pix=512, stainnet=500).")

    ap.add_argument("--tile_out",         type=int, default=500, help="Tile size in the reconstructed canvas.")
    ap.add_argument("--expected_patches", type=int, default=36,  help="Expected patches per ROI (6×6 for 3000px @ 500).")
    ap.add_argument("--compression",      default="jpeg", choices=["jpeg", "lzw", "deflate"])
    ap.add_argument("--jpeg_q",           type=int, default=90, help="JPEG quality if compression=jpeg.")
    ap.add_argument("--tiff_tile",        type=int, default=256, help="Internal TIFF tile size for storage.")
    args = ap.parse_args()

    # Resolve naming
    preset      = _NAMING_PRESETS[args.naming]
    pattern_str = preset["pattern"]
    scale_from  = args.scale_from if args.scale_from is not None else preset["scale_from"]
    regex = re.compile(pattern_str, re.IGNORECASE)

    in_dir  = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    log_csv = Path(args.log_csv)

    if not in_dir.exists():
        raise FileNotFoundError(f"--input_dir not found: {in_dir}")

    # Walk the tree and group every file matching the regex by ROI stem
    by_stem: Dict[str, List[Tuple[int, int, Path]]] = defaultdict(list)
    n_patches = 0
    for p in sorted(in_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in _SUPPORTED_EXTS:
            continue
        parsed = parse_patch_name(p.name, regex)
        if parsed is None:
            continue
        stem, a, b = parsed
        by_stem[stem].append((a, b, p))
        n_patches += 1

    if not by_stem:
        raise SystemExit(f"No patches matched naming preset '{args.naming}' under: {in_dir}. Nothing written.")

    print(f"Found {len(by_stem)} ROIs to reconstruct from {n_patches} patches "
          f"(naming={args.naming}, scale_from={scale_from}).")

    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "roi_stem", "status", "reason", "bad_file",
        "expected_patches", "found_patches",
        "missing_patch_count", "missing_xy_list",
    ]

    n_ok = 0
    with log_csv.open("w", newline="") as f_log:
        writer = csv.writer(f_log)
        writer.writerow(header)

        for stem, items in tqdm(by_stem.items(), desc="Reconstructing", unit="roi"):
            found_xy    = {(a, b) for a, b, _ in items}
            found_count = len(found_xy)
            expected_xy = build_expected_grid(args.tile_out, items)
            missing_xy  = sorted(expected_xy - found_xy)

            if found_count != args.expected_patches:
                print(f"  [WARN] {stem}: {found_count} patches (expected {args.expected_patches}).")

            ok, reason, bad_file, canvas = reconstruct_one_roi(
                items, args.tile_out, scale_from,
            )

            if not ok or canvas is None:
                writer.writerow([
                    stem, "skipped", reason, bad_file,
                    args.expected_patches, found_count,
                    len(missing_xy),
                    ";".join(f"{a},{b}" for a, b in missing_xy),
                ])
                continue

            try:
                save_pyramid_tiff(
                    numpy_rgb_to_vips(canvas),
                    out_dir / f"{stem}.tif",
                    compression=args.compression,
                    q=args.jpeg_q,
                    tile_width=args.tiff_tile,
                    tile_height=args.tiff_tile,
                )
                writer.writerow([
                    stem, "ok", "", "",
                    args.expected_patches, found_count,
                    len(missing_xy),
                    ";".join(f"{a},{b}" for a, b in missing_xy),
                ])
                n_ok += 1
            except Exception as e:
                writer.writerow([
                    stem, "skipped", f"tiffsave_error:{type(e).__name__}",
                    str(e),
                    args.expected_patches, found_count,
                    len(missing_xy),
                    ";".join(f"{a},{b}" for a, b in missing_xy),
                ])

    if n_ok == 0:
        raise SystemExit(f"No ROI could be reconstructed; the reasons are in {log_csv}.")
    print(f"\nDone. Pyramidal TIFFs saved to : {out_dir}")
    print(f"Log written to                  : {log_csv}")


if __name__ == "__main__":
    main()
