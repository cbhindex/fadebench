#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Split images into train / val / test folders based on case_ID mapping CSV.

Behaviour
---------
For each row in split_csv, the script:
  * Finds the .tif / .tiff files directly in src_dir whose name starts with "<case_ID>_"
  * Copies them into the corresponding split folder
"""

import argparse
import csv
import shutil
from pathlib import Path

from tqdm import tqdm


def load_split_map(csv_path: Path):
    """
    Read CSV and return dict: case_ID -> split ('train' / 'val' / 'test').
    """
    split_map = {}
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if "case_ID" not in reader.fieldnames or "split" not in reader.fieldnames:
            raise ValueError("CSV must contain 'case_ID' and 'split' columns.")
        for row in reader:
            case_id = row["case_ID"].strip()
            split = row["split"].strip().lower()
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Invalid split '{split}' for case_ID '{case_id}'. "
                                 "Must be one of: train, val, test.")
            split_map[case_id] = split
    return split_map


def main():
    parser = argparse.ArgumentParser(
        description="Copy image tiles into train/val/test folders based on case_ID split CSV."
    )
    parser.add_argument("--src_dir", required=True, help="Source folder containing .tif/.tiff files.")
    parser.add_argument("--split_csv", required=True, help="CSV with columns: case_ID, split.")
    parser.add_argument("--train_dir", required=True, help="Output folder for train split.")
    parser.add_argument("--val_dir", required=True, help="Output folder for val split.")
    parser.add_argument("--test_dir", required=True, help="Output folder for test split.")
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    if not src_dir.is_dir():
        raise NotADirectoryError(f"Source directory not found: {src_dir}")

    split_csv = Path(args.split_csv)
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")

    split_map = load_split_map(split_csv)
    if not any(any(src_dir.glob(f"{case_id}_*.tif")) or any(src_dir.glob(f"{case_id}_*.tiff"))
               for case_id in split_map):
        raise SystemExit(f"No file of any case listed in {split_csv} found in {src_dir}. Nothing written.")

    # Prepare output dirs
    train_dir = Path(args.train_dir); train_dir.mkdir(parents=True, exist_ok=True)
    val_dir   = Path(args.val_dir);   val_dir.mkdir(parents=True, exist_ok=True)
    test_dir  = Path(args.test_dir);  test_dir.mkdir(parents=True, exist_ok=True)

    # For progress reporting
    all_cases = sorted(split_map.keys())
    total_copied = 0
    missing_cases = []

    print(f"Found {len(all_cases)} cases in split CSV.")
    print(f"Source dir: {src_dir}")

    for case_id in tqdm(all_cases, desc="Processing cases"):
        split = split_map[case_id]

        # Select target directory based on split
        if split == "train":
            out_root = train_dir
        elif split == "val":
            out_root = val_dir
        else:
            out_root = test_dir

        # Match files like "case_ID_*.tif" and "case_ID_*.tiff"
        pattern_tif = f"{case_id}_*.tif"
        pattern_tiff = f"{case_id}_*.tiff"

        matched_files = list(src_dir.glob(pattern_tif)) + list(src_dir.glob(pattern_tiff))

        if not matched_files:
            missing_cases.append(case_id)
            continue

        for src_path in matched_files:
            dst_path = out_root / src_path.name
            # Copy with metadata (timestamps, etc.)
            shutil.copy2(src_path, dst_path)
            total_copied += 1

    print("\n=== Summary ===")
    print(f"Total files copied: {total_copied}")
    if missing_cases:
        print(f"{len(missing_cases)} case_IDs had no matching files in {src_dir}:")
        for cid in missing_cases:
            print(f"  - {cid}")
    else:
        print("All case_IDs had at least one matching file.")


if __name__ == "__main__":
    main()