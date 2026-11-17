#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared 3000×3000 ROI reconstruction helpers — read patches, stitch to a
canvas, save as pyramidal BigTIFF.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pyvips


_SUPPORTED_EXTS = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}


def cv2_read_rgb(path: Path) -> Optional[np.ndarray]:
    """Read image via OpenCV; return HxWx3 uint8 RGB array or None on failure."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def numpy_rgb_to_vips(arr: np.ndarray) -> pyvips.Image:
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8, copy=False)
    h, w, c = arr.shape
    assert c == 3, f"Expected 3 channels, got {c}"
    return pyvips.Image.new_from_memory(arr.reshape(-1).tobytes(), w, h, 3, "uchar")


def save_pyramid_tiff(
    im: pyvips.Image,
    out_path: Path,
    compression: str = "jpeg",
    q: int = 90,
    tile_width: int = 256,
    tile_height: int = 256,
) -> None:
    """Save a pyvips.Image as a tiled pyramidal BigTIFF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    options = dict(tile=True, pyramid=True, bigtiff=True, compression=compression,
                   tile_width=tile_width, tile_height=tile_height)
    if compression.lower() == "jpeg":
        options["Q"] = q  # the quality factor applies to JPEG only
    im.tiffsave(str(out_path), **options)


def build_expected_grid(tile_out: int, items: List[Tuple[int, int, Path]]) -> set:
    """Expected (a, b) grid from observed max coordinates, step = tile_out, starting at 0."""
    if not items:
        return set()
    max_a = max(a for a, _, _ in items)
    max_b = max(b for _, b, _ in items)
    return {
        (a, b)
        for a in range(0, max_a + tile_out, tile_out)
        for b in range(0, max_b + tile_out, tile_out)
    }


def reconstruct_one_roi(
    items: List[Tuple[int, int, Path]],
    tile_out: int,
    scale_from: int,
) -> Tuple[bool, str, str, Optional[np.ndarray]]:
    """
    Assemble one ROI from a list of (a, b, patch_path) and return
    (ok, reason, bad_file, canvas).

    Coordinate convention: filename is {col}_{row}  →  left=a, top=b
    (the PIL x,y convention used by `utils/roi_tiling.py` — column is x,
    row is y).
    """
    if not items:
        return False, "no_patches", "", None

    a_vals = [a for a, _, _ in items]
    b_vals = [b for _, b, _ in items]

    width  = max(a_vals) + tile_out
    height = max(b_vals) + tile_out

    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    for a, b, p in items:
        img = cv2_read_rgb(p)
        if img is None:
            return False, "bad_patch_read", str(p), None
        if scale_from != tile_out or img.shape[:2] != (tile_out, tile_out):
            img = cv2.resize(img, (tile_out, tile_out), interpolation=cv2.INTER_AREA)

        left, top = a, b

        canvas[top : top + tile_out, left : left + tile_out] = img

    return True, "", "", canvas
