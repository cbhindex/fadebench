#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared helpers for stain colour-normalisation with torch-staintools.

Used by colour_normalisation.py.
"""

from __future__ import annotations

import sys
import cv2
import torch
from torchvision.transforms import ToTensor

from torch_staintools.normalizer import NormalizerBuilder


def imread_rgb(path: str):
    """Read an image file via cv2 and return an HWC uint8 RGB numpy array."""
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def to_bchw_float01(img_rgb_hwc, device):
    """HWC uint8 RGB → 1×C×H×W float32 in [0, 1] on the requested device."""
    return ToTensor()(img_rgb_hwc).unsqueeze(0).to(device)


def save_tensor_image_bchw_uint8(out: torch.Tensor, out_path: str):
    """
    Save the first image of a B×C×H×W float-[0,1] batch tensor as an 8-bit RGB
    image (converted to OpenCV's BGR order for cv2.imwrite).
    """
    out  = out.detach().clamp(0, 1)
    out0 = (out[0] * 255.0).round().byte().cpu().permute(1, 2, 0).numpy()  # HWC RGB
    out_bgr = cv2.cvtColor(out0, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(out_path, out_bgr):
        raise IOError(f"Failed to write output image: {out_path}")


def pick_device(gpu: int) -> torch.device:
    """Resolve --gpu integer to a torch.device; -1 = CPU; falls back to CPU if CUDA unavailable."""
    if gpu >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    if gpu >= 0 and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.", file=sys.stderr)
    return torch.device("cpu")


def build_normalizer(method: str, device: torch.device):
    """Build a torch-staintools Normalizer on `device`; use ISTA solver for macenko/vahadane."""
    build_kwargs = {}
    if method in ("macenko", "vahadane"):
        build_kwargs["concentration_method"] = "ista"
    return NormalizerBuilder.build(method, **build_kwargs).to(device)
