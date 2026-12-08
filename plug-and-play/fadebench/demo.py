"""Synthetic example data for a first run of FadeBench.

``fadebench demo --out DIR`` writes a small dataset in the input layout of
``fadebench run``, so that an installation can be checked and the inputs and
outputs inspected without any real slides. Everything in it is synthetic: no
patient data, no real normalisation method, no CellViT and no foundation model.
Its numbers say nothing about any real method.

Images follow a Beer-Lambert model of H&E. Each ROI is drawn on a slightly
larger canvas: tissue regions with eosin, and round nuclei with haematoxylin,
under the optical-density vectors of Ruifrok and Johnston. The reference is the
canvas as drawn. The faded Original has less of each stain (by a factor drawn
per slide and varied per ROI), a yellow cast on the tissue, and is cut a few
pixels away from the reference, a residual translation of the kind the shift
step measures. Two stand-in methods recolour the Original:

- ``od_rescale`` scales the optical density so that its 99th percentile over
  the tissue reaches a fixed target;
- ``grey_world`` equalises the mean of the three channels.

The CellViT stand-in files hold one circular contour per nucleus whose mean
optical density in that image reaches three quarters of the median nucleus in
the reference ROI, each in the frame of its own image. The embedding stand-ins
are two simple descriptors of each image: ``rgb_histogram`` (16-bin histograms
of the three channels over the tissue) and ``od_statistics`` (mean, standard
deviation and three percentiles of the optical density of each channel over
the tissue).

Layout written under DIR::

    rois/<condition>/<case_id>_<x>_<y>.png
    cellvit/<condition>/<case_id>_<x>_<y>_cells.json
    embeddings/<encoder>/embeddings_<condition>.h5
    slides.csv                     case_id, group

with the conditions ``reference``, ``original``, ``od_rescale`` and
``grey_world``.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from . import layout

CONDITIONS = (layout.REFERENCE, layout.BASELINE, "od_rescale", "grey_world")
ENCODERS = ("rgb_histogram", "od_statistics")
GROUPS = ("groupA", "groupB")

# Optical-density vectors of haematoxylin and eosin (Ruifrok & Johnston 2001), RGB order.
H_VECTOR = np.array([0.650, 0.704, 0.286])
E_VECTOR = np.array([0.072, 0.990, 0.105])
YELLOW = np.array([0.0, 0.04, 0.16])     # optical density of a yellow cast (absorbs blue)
MARGIN = 8                               # canvas margin, larger than any residual translation
MAX_TRANSLATION = 3                      # px
OD_TISSUE = 0.15                         # tissue support threshold on the summed optical density
OD_TARGET_P99 = 2.8                      # od_rescale: target 99th percentile of the summed OD (about the drawn references' value)

DEFAULT_N_SLIDES = 6
MIN_N_SLIDES = 4                         # two groups of at least two slides each
DEFAULT_ROIS_PER_SLIDE = 4
DEFAULT_SIZE = 512
DEFAULT_SEED = 0


def _rgb_from_od(od: np.ndarray) -> np.ndarray:
    """uint8 RGB image from an optical-density image (natural log, I = 255 exp(-OD))."""
    return np.clip(np.round(255.0 * np.exp(-od)), 0, 255).astype(np.uint8)


def _od_from_rgb(rgb: np.ndarray) -> np.ndarray:
    return -np.log((rgb.astype(np.float64) + 1.0) / 256.0)


def _smooth_field(rng: np.random.Generator, shape: Tuple[int, int], sigma: float) -> np.ndarray:
    """Zero-mean, unit-variance Gaussian random field with smoothing scale sigma (px).

    Drawn on a grid 8 times coarser and upsampled, which is much faster than
    smoothing at full resolution with a large sigma.
    """
    coarse = (shape[0] // 8 + 2, shape[1] // 8 + 2)
    field = ndimage.gaussian_filter(rng.standard_normal(coarse), sigma / 8.0, mode="wrap")
    field = ndimage.zoom(field, 8, order=1)[:shape[0], :shape[1]]
    field -= field.mean()
    return field / (field.std() + 1e-12)


def _draw_scene(rng: np.random.Generator, size: int) -> Dict[str, np.ndarray]:
    """Stain concentrations and nuclei of one canvas of side size + 2 * MARGIN."""
    side = size + 2 * MARGIN
    tissue = _smooth_field(rng, (side, side), side / 10.0) > -0.2          # about 60% tissue
    eosin = tissue * (0.55 + 0.15 * _smooth_field(rng, (side, side), side / 25.0))
    haem = tissue * 0.08
    rows, cols = np.nonzero(tissue[MARGIN:-MARGIN, MARGIN:-MARGIN])
    n_nuclei = int(rng.integers(60, 120))
    pick = rng.choice(len(rows), size=min(n_nuclei, len(rows)), replace=False)
    centres = np.stack([rows[pick] + MARGIN, cols[pick] + MARGIN], axis=1).astype(np.float64)
    radii = rng.uniform(4.0, 8.0, size=len(pick))
    strength = rng.uniform(0.8, 1.4, size=len(pick))
    yy, xx = np.mgrid[0:side, 0:side]
    for (r, c), rad, s in zip(centres, radii, strength):
        r0, r1 = int(max(r - rad - 2, 0)), int(min(r + rad + 3, side))
        c0, c1 = int(max(c - rad - 2, 0)), int(min(c + rad + 3, side))
        d2 = (yy[r0:r1, c0:c1] - r) ** 2 + (xx[r0:r1, c0:c1] - c) ** 2
        haem[r0:r1, c0:c1] = np.maximum(haem[r0:r1, c0:c1], s * (d2 <= rad ** 2))
    return {"tissue": tissue, "eosin": eosin, "haem": haem, "centres": centres, "radii": radii}


def _od_image(scene: Dict[str, np.ndarray], fade_h: float, fade_e: float,
              yellow: float, rng: np.random.Generator) -> np.ndarray:
    od = (fade_h * scene["haem"][..., None] * H_VECTOR
          + fade_e * scene["eosin"][..., None] * E_VECTOR
          + yellow * scene["tissue"][..., None] * YELLOW)
    od = od + 0.01 * rng.standard_normal(od.shape)
    return np.clip(od, 0.0, None)


def _crop(image: np.ndarray, dy: int, dx: int, size: int) -> np.ndarray:
    return image[MARGIN + dy:MARGIN + dy + size, MARGIN + dx:MARGIN + dx + size]


def _od_rescale(rgb: np.ndarray) -> np.ndarray:
    od = _od_from_rgb(rgb)
    total = od.sum(axis=-1)
    support = total > OD_TISSUE
    if support.sum() < 100:
        return rgb.copy()
    scale = OD_TARGET_P99 / max(float(np.percentile(total[support], 99)), 1e-6)
    return _rgb_from_od(od * scale)


def _grey_world(rgb: np.ndarray) -> np.ndarray:
    img = rgb.astype(np.float64)
    means = img.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(np.round(img * gains), 0, 255).astype(np.uint8)


def _nucleus_scores(rgb: np.ndarray, centres: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Mean summed optical density inside each nucleus (centres in this image's frame)."""
    total = _od_from_rgb(rgb).sum(axis=-1)
    h, w = total.shape
    scores = np.full(len(centres), np.nan)
    for i, ((r, c), rad) in enumerate(zip(centres, radii)):
        r0, r1 = int(max(r - rad, 0)), int(min(r + rad + 1, h))
        c0, c1 = int(max(c - rad, 0)), int(min(c + rad + 1, w))
        if r1 <= r0 or c1 <= c0:
            continue
        yy, xx = np.mgrid[r0:r1, c0:c1]
        inside = (yy - r) ** 2 + (xx - c) ** 2 <= rad ** 2
        if inside.any():
            scores[i] = float(total[r0:r1, c0:c1][inside].mean())
    return scores


def _cells_json(centres: np.ndarray, radii: np.ndarray, keep: np.ndarray, size: int) -> dict:
    cells: List[dict] = []
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    for (r, c), rad, k in zip(centres, radii, keep):
        if not k or not (0 <= r < size and 0 <= c < size):
            continue
        xs = np.clip(c + rad * np.cos(angles), 0, size - 1)
        ys = np.clip(r + rad * np.sin(angles), 0, size - 1)
        cells.append({
            "centroid": [round(float(c), 2), round(float(r), 2)],
            "contour": [[round(float(x), 2), round(float(y), 2)] for x, y in zip(xs, ys)],
        })
    return {"cells": cells}


def _embeddings(rgb: np.ndarray, support: np.ndarray) -> Dict[str, np.ndarray]:
    pixels = rgb[support] if support.sum() >= 100 else rgb.reshape(-1, 3)
    hist = np.concatenate([np.histogram(pixels[:, k], bins=16, range=(0, 256))[0] for k in range(3)])
    hist = hist.astype(np.float64) / max(hist.sum(), 1)
    od = _od_from_rgb(pixels)
    stats = np.concatenate([od.mean(axis=0), od.std(axis=0),
                            np.percentile(od, [10, 50, 90], axis=0).ravel()])
    return {"rgb_histogram": hist.astype(np.float32), "od_statistics": stats.astype(np.float32)}


def make_demo(out: Path, n_slides: int = DEFAULT_N_SLIDES, rois_per_slide: int = DEFAULT_ROIS_PER_SLIDE,
              size: int = DEFAULT_SIZE, seed: int = DEFAULT_SEED) -> Path:
    """Write the synthetic dataset under ``out`` (which must be new or empty) and return it."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"[demo] {out} exists and is not an empty folder: choose a new one. Nothing written.")
    if n_slides < MIN_N_SLIDES:
        raise SystemExit(f"[demo] --n-slides must be at least {MIN_N_SLIDES} (two groups of at least two slides; "
                         "the intervals resample slides). Nothing written.")
    if rois_per_slide < 1:
        raise SystemExit("[demo] --rois-per-slide must be at least 1. Nothing written.")
    if size < 128:
        raise SystemExit("[demo] --size must be at least 128 px. Nothing written.")
    if seed < 0:
        raise SystemExit("[demo] --seed must be 0 or more. Nothing written.")

    for condition in CONDITIONS:
        (out / "rois" / condition).mkdir(parents=True, exist_ok=True)
        (out / "cellvit" / condition).mkdir(parents=True, exist_ok=True)
    vectors: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        e: {c: {} for c in CONDITIONS} for e in ENCODERS}
    slides = []
    for s in range(n_slides):
        case_id = f"demo{s + 1:02d}"
        slides.append({"case_id": case_id, "group": GROUPS[s % len(GROUPS)]})
        slide_rng = np.random.default_rng([seed, 0, s])      # stream 0: per-slide draws
        fade_h_slide = slide_rng.uniform(0.35, 0.75)
        fade_e_slide = slide_rng.uniform(0.55, 0.90)
        for i in range(rois_per_slide):
            rng = np.random.default_rng([seed, 1, s, i])     # stream 1: per-ROI draws
            x, y = (i % 4) * size, (i // 4) * size
            key = f"{case_id}_{x}_{y}"
            scene = _draw_scene(rng, size)
            fade_h = float(np.clip(fade_h_slide * rng.uniform(0.85, 1.15), 0.1, 1.0))
            fade_e = float(np.clip(fade_e_slide * rng.uniform(0.85, 1.15), 0.1, 1.0))
            dy, dx = (int(v) for v in rng.integers(-MAX_TRANSLATION, MAX_TRANSLATION + 1, size=2))

            reference = _rgb_from_od(_crop(_od_image(scene, 1.0, 1.0, 0.0, rng), 0, 0, size))
            original = _rgb_from_od(_crop(_od_image(scene, fade_h, fade_e, rng.uniform(0.5, 1.0), rng),
                                          dy, dx, size))
            images = {layout.REFERENCE: reference, layout.BASELINE: original,
                      "od_rescale": _od_rescale(original), "grey_world": _grey_world(original)}

            centres_ref = scene["centres"] - MARGIN
            ref_scores = _nucleus_scores(reference, centres_ref, scene["radii"])
            threshold = 0.75 * float(np.nanmedian(ref_scores))
            support = _od_from_rgb(reference).sum(axis=-1) > OD_TISSUE
            for condition, rgb in images.items():
                Image.fromarray(rgb).save(out / "rois" / condition / f"{key}.png", compress_level=1)
                offset = np.array([0.0, 0.0]) if condition == layout.REFERENCE else np.array([dy, dx], float)
                centres = centres_ref - offset
                scores = _nucleus_scores(rgb, centres, scene["radii"])
                keep = np.nan_to_num(scores, nan=-1.0) >= threshold
                with open(out / "cellvit" / condition / f"{key}_cells.json", "w", encoding="utf-8") as f:
                    json.dump(_cells_json(centres, scene["radii"], keep, size), f)
                for encoder, vec in _embeddings(rgb, support).items():
                    vectors[encoder][condition][key] = vec

    for encoder in ENCODERS:
        folder = out / "embeddings" / encoder
        folder.mkdir(parents=True, exist_ok=True)
        for condition in CONDITIONS:
            with h5py.File(folder / f"embeddings_{condition}.h5", "w") as handle:
                for key, vec in vectors[encoder][condition].items():
                    handle.create_dataset(key, data=vec)
    pd.DataFrame(slides).to_csv(out / "slides.csv", index=False)
    return out


def _run_cli(args: argparse.Namespace) -> None:
    out = make_demo(args.out, args.n_slides, args.rois_per_slide, args.size, args.seed)
    n = args.n_slides * args.rois_per_slide
    print(f"[demo] wrote {n} synthetic ROIs in {len(CONDITIONS)} conditions under {out}")
    print("[demo] run FadeBench on them with:")
    q = {name: shlex.quote(str(out / name)) for name in ("rois", "slides.csv", "cellvit", "embeddings", "run")}
    print(f"  fadebench run --rois {q['rois']} --slides {q['slides.csv']} "
          f"--cellvit {q['cellvit']} --embeddings {q['embeddings']} --out {q['run']}")


def register(subparsers: "argparse._SubParsersAction") -> None:
    p = subparsers.add_parser(
        "demo",
        help="Write a small synthetic dataset to try the steps on.",
        description="Write a small, fully synthetic dataset (ROI images, CellViT-format contours, "
                    "embeddings and a slides table) in the input layout of 'fadebench run'. It contains "
                    "no patient data and its results say nothing about any real method.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--out", type=Path, required=True, help="Output folder (new or empty).")
    p.add_argument("--n-slides", type=int, default=DEFAULT_N_SLIDES,
                   help=f"Number of synthetic slides (at least {MIN_N_SLIDES}), alternating between two groups.")
    p.add_argument("--rois-per-slide", type=int, default=DEFAULT_ROIS_PER_SLIDE, help="ROIs per slide.")
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help="ROI side in pixels.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    p.set_defaults(func=_run_cli)
