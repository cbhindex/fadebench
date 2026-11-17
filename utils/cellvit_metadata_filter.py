#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filter CellViT metadata CSV by removing entries already processed.

Outputs
----------
A CSV file with the same columns as src_csv, minus the rows whose image stem
already has all four CellViT output files in out_dir.

"""

import argparse
import csv
from pathlib import Path

def all_outputs_exist(base_stem: str, out_dir: Path) -> bool:
    """
    Check whether all 4 expected output files exist for a given image stem.
    """
    expected = [
        f"{base_stem}_cell_detection.geojson",
        f"{base_stem}_cell_detection.json",
        f"{base_stem}_cells.geojson",
        f"{base_stem}_cells.json",
    ]
    return all((out_dir / fname).exists() for fname in expected)

def main():
    parser = argparse.ArgumentParser(description="Update CellViT metadata by removing already processed images.")
    parser.add_argument("--src_csv", required=True, help="Path to source metadata CSV file.")
    parser.add_argument("--out_dir", required=True, help="Path to previous output directory containing results.")
    parser.add_argument("--dst_csv", required=True, help="Path to output (filtered) metadata CSV file.")
    args = parser.parse_args()

    src_csv = Path(args.src_csv)
    out_dir = Path(args.out_dir)
    dst_csv = Path(args.dst_csv)

    if not src_csv.is_file():
        raise FileNotFoundError(f"Source CSV not found: {src_csv}")
    if not out_dir.is_dir():
        raise NotADirectoryError(f"Output directory not found: {out_dir}")

    kept = []
    skipped = 0

    with src_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if "path" not in fieldnames:
            raise ValueError("CSV must contain a 'path' column")

        for row in reader:
            img_path = Path(row["path"])
            base_stem = img_path.stem
            
            # Skip if already processed in main output
            if all_outputs_exist(base_stem, out_dir):
                skipped += 1
                continue
            
            kept.append(row)

    if not kept and not skipped:
        raise SystemExit(f"{src_csv} lists no image. Nothing written.")

    # Write new CSV
    with dst_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)

    print(f"Processed {len(kept) + skipped} rows.")
    print(f"  - {skipped} rows removed (already processed).")
    print(f"  - {len(kept)} rows kept → {dst_csv}")

if __name__ == "__main__":
    main()
    