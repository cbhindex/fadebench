#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate CSV metadata for CellViT-Plus-Plus nuclei segmentation.

Outputs
----------
A CSV file with columns: path, slide_mpp, magnification
    - path: full absolute path to each image
    - slide_mpp: fixed at 0.25
    - magnification: fixed at 40
  
"""

import argparse
import csv
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Generate CSV metadata for CellViT Plus Plus.")
    parser.add_argument("--img_dir", required=True, help="Folder whose files (all of them, recursively, with no extension filter) are listed.")
    parser.add_argument("--out_csv", required=True, help="Path to output CSV file.")
    args = parser.parse_args()

    img_dir = Path(args.img_dir).resolve()
    if not img_dir.is_dir():
        raise NotADirectoryError(f"{img_dir} is not a valid directory")

    # Collect every file under img_dir (recursive, no extension filter)
    image_files = [p for p in img_dir.rglob("*") if p.is_file()]

    if not image_files:
        raise SystemExit(f"No file found under {img_dir}. Nothing written.")

    # Write CSV
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "slide_mpp", "magnification"])
        for img in image_files:
            writer.writerow([str(img), 0.25, 40])

    print(f"CSV written with {len(image_files)} entries → {args.out_csv}")

if __name__ == "__main__":
    main()
    