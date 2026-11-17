#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helper functions for VALIS-based slide registration.
"""

from __future__ import annotations

import os
import sys


def str2bool(v) -> bool:
    return str(v).lower() in {"1", "true", "t", "yes", "y"}


def pick_src_dir(ref_path: str, mov_path: str) -> str:
    """
    Choose a valid `src_dir` for VALIS — it cannot be None. Prefer the deepest
    common parent of the two files; fall back to the reference's directory if
    the common path turns out to be the filesystem root.
    """
    a = os.path.abspath(ref_path)
    b = os.path.abspath(mov_path)
    try:
        common = os.path.commonpath([a, b])
    except ValueError:
        common = os.path.dirname(a)
    if common in {os.path.sep, ""} or not os.path.isdir(common):
        common = os.path.dirname(a)
    return common


def install_cuda_tensor_numpy_patch():
    """
    Monkey-patch torch.Tensor.numpy() so calls on CUDA tensors silently
    move the tensor to CPU first. VALIS internals trigger the bare .numpy()
    on CUDA tensors in some paths; without this patch they raise.

    Safe to call multiple times. Silently no-ops if torch is not importable.
    """
    try:
        import torch
    except Exception:
        return
    if getattr(torch.Tensor, "_fadebench_numpy_patched", False):
        return
    _orig = torch.Tensor.numpy

    def _numpy_safe(self, *args, **kwargs):
        if getattr(self, "is_cuda", False):
            return self.detach().cpu().numpy()
        return _orig(self, *args, **kwargs)

    torch.Tensor.numpy = _numpy_safe
    torch.Tensor._fadebench_numpy_patched = True


def register_pair(
    ref_path: str,
    mov_path: str,
    results_dst_dir: str,
    registered_slide_dst_dir: str,
    *,
    src_dir: str,
    crop: str = "reference",
    nonrigid: bool = True,
    max_processed_dim: int = 1500,
    max_nonrigid_dim: int = 1200,
    compression: str = "jpeg",
    quality: int = 90,
) -> bool:
    """
    Run VALIS on one (reference, moving) pair and save warped OME-TIFFs.
    Returns True on success, False on failure (errors logged to stderr).
    Caller is responsible for calling `valis.registration.kill_jvm()` if
    the JVM should be torn down between iterations.
    """
    from valis import registration  # imported lazily — heavy + JVM-spinning

    crop_arg = False if crop == "all" else crop
    img_list = [os.path.abspath(ref_path), os.path.abspath(mov_path)]
    run_name = os.path.splitext(os.path.basename(ref_path))[0]

    registrar = registration.Valis(
        src_dir=src_dir,
        dst_dir=results_dst_dir,
        img_list=img_list,
        reference_img_f=os.path.abspath(ref_path),
        align_to_reference=True,
        max_processed_image_dim_px=max_processed_dim,
        max_non_rigid_registration_dim_px=max_nonrigid_dim,
        create_masks=True,
        name=run_name,
    )

    try:
        registrar.register()
    except Exception as e:
        print(f"  Registration failed: {e}", file=sys.stderr)
        return False

    try:
        registrar.warp_and_save_slides(
            dst_dir=registered_slide_dst_dir,
            crop=crop_arg,
            non_rigid=nonrigid,
            compression=compression,
            Q=quality,
            pyramid=True,
        )
        return True
    except Exception as e:
        print(f"  Warping / saving failed: {e}", file=sys.stderr)
        return False
