#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This is a helper script (a General Image Tiler) to split ROI images into 
non-overlapping tiles of size N x N. This helper script is used to generate
dataset that fits generative networks.

Example:
    python utils/roi_tiling.py --src_dir /path/to/src \
                               --dst_dir /path/to/tiles \
                               --tile_size 500 \
                               --workers 64

For each input image "name.tif", this will create tiles:
    name_0_0.tif, name_0_500.tif, name_0_1000.tif, ...
where the suffix is "{x}_{y}" = top-left coordinates of the tile.

Pixels at the right/bottom boundary are dropped if image size is not exactly 
divisible by tile_size.

"""

# packages import
import argparse
from pathlib import Path
from multiprocessing import Pool, cpu_count

from tqdm import tqdm
from PIL import Image

# define tiling function
def process_one(args):
    """
    Worker function: tile a single image into tile_size x tile_size patches.

    args: (img_path_str, dst_dir_str, tile_size)
    """
    img_path_str, dst_dir_str, tile_size = args
    img_path = Path(img_path_str)
    dst_dir = Path(dst_dir_str)

    try:
        with Image.open(img_path) as img:
            w, h = img.size

            # Number of full tiles in each direction
            nx = w // tile_size
            ny = h // tile_size
            if nx == 0 or ny == 0:
                # Image is smaller than one tile in at least one dimension
                return 0

            stem = img_path.stem  # original basename without extension

            tiles_created = 0
            for y in range(0, ny * tile_size, tile_size):
                for x in range(0, nx * tile_size, tile_size):
                    box = (x, y, x + tile_size, y + tile_size)
                    tile = img.crop(box)

                    # Name: {original_basename}_{x}_{y}.tif
                    out_name = f"{stem}_{x}_{y}.tif"
                    out_path = dst_dir / out_name

                    if not out_path.exists():
                        tile.save(out_path)
                    tiles_created += 1

            return tiles_created

    except Exception:
        # If anything goes wrong for this image, just skip it
        return 0

def main():
    
    parser = argparse.ArgumentParser(description="Tile images into non-overlapping N x N patches.")
    
    parser.add_argument("--src_dir", required=True,
                        help="Folder containing source images.")
    parser.add_argument("--dst_dir", required=True,
                        help="Folder to write tiles into.")
    parser.add_argument("--tile_size", type=int, default=500,
                        help="Tile size (default 500).")
    parser.add_argument("--workers", type=int, default=min(64, cpu_count()),
                        help="Number of parallel workers (default: min(64, n_cores)).")
    
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)

    # Collect images (you can add more extensions if needed)
    img_paths = []
    for ext in ("*.tif", "*.tiff", "*.TIF", "*.TIFF", "*.png", "*.jpg", "*.jpeg"):
        img_paths.extend(src_dir.rglob(ext))
    img_paths = sorted(set(img_paths))

    if not img_paths:
        raise SystemExit(f"No images found under {src_dir}. Nothing written.")
    dst_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(img_paths)} images.")
    print(f"Tiling each into {args.tile_size}x{args.tile_size} patches "
          f"(dropping boundary pixels if not divisible).")

    tasks = [(str(p), str(dst_dir), args.tile_size) for p in img_paths]

    total_tiles = 0
    with Pool(processes=args.workers) as pool:
        for produced in tqdm(
            pool.imap_unordered(process_one, tasks, chunksize=8),
            total=len(tasks),
            desc="Tiling images",
            unit="img",
        ):
            total_tiles += produced

    if total_tiles == 0:
        raise SystemExit(f"No tile could be written from the images under {src_dir}.")
    print(f"Done. Created {total_tiles} tiles in {dst_dir}")

if __name__ == "__main__":
    main()
    