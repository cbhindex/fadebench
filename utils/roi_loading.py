#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helper functions for ROI / Tile loading using cuCIM and Trident for GPU accelaration.

"""

# Package import
import os
from tqdm import tqdm

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

from trident.IO import read_coords

from cucim import CuImage
import cupy

# Construct a cuCIM-based patch loader that returns torch tensors on GPU
def make_patch_loader(slide_path: str, patch_size: int, device: torch.device, level: int):
    cuimg = CuImage(slide_path)

    def load_xy(x: int, y: int) -> torch.Tensor:
        region = cuimg.read_region(location=(int(x), int(y)), size=(patch_size, patch_size), level=level)
        # Convert the region to a CuPy array (GPU) and then to a Torch tensor on the GPU
        cp_arr = cupy.asarray(region)  # H x W x C (uint8)
        tensor = torch.as_tensor(cp_arr, device=device)  # H x W x C (uint8 on GPU)
        # Permute to (C, H, W) and convert to float [0,1] for consistency
        tensor = tensor.permute(2, 0, 1).float() / 255.0  # C x H x W in [0,1]
        # If an alpha channel is present, drop it (keep only RGB channels)
        if tensor.shape[0] > 3:
            tensor = tensor[:3, ...]
        return tensor

    return load_xy

class PatchDataset(Dataset):
    """
    Dataset that yields (patch_tensor, (x, y)) pairs for a single slide.
    Loader returns GPU tensors (C,H,W) in [0,1].
    """
    def __init__(self, loader, coords: np.ndarray):
        super().__init__()
        self.loader = loader
        self.coords = coords

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int):
        x, y = self.coords[idx]
        patch_tensor = self.loader(x, y)
        return patch_tensor, (int(x), int(y))

# Custom collate function to handle batch of patches
def _collate_batch(batch):
    patches, coords = zip(*batch)  # patches: tuple(Tensor), coords: tuple((x,y), ...)
    patches = torch.stack(patches, dim=0)  # (N, C, H, W)
    coords = torch.tensor(coords, dtype=torch.int32)  # (N, 2) on CPU
    return patches, coords

def process_slide(slide_path: str, coords_path: str, out_dir: str, batch_size: int, device: torch.device, level: int) -> None:
    """
    Extract patches from the given WSI using coordinates from the .h5 file, 
    and save each patch as an image in the output directory.
    """
    # Read patch coordinates and attributes using Trident's function
    attrs, coords = read_coords(coords_path)
    patch_size = attrs.get('patch_size')
    if patch_size is None:
        raise KeyError(f"patch_size missing in {coords_path}")
    if len(coords) == 0:
        raise ValueError(f"no patch coordinates in {coords_path}")

    loader = make_patch_loader(slide_path, patch_size, device, level)
    dataset = PatchDataset(loader, coords)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False, collate_fn=_collate_batch)

    # Prepare output directory for this slide's patches
    slide_name = os.path.basename(slide_path)
    wsi_name, _ = os.path.splitext(slide_name)
    slide_out_dir = os.path.join(out_dir, wsi_name)
    os.makedirs(slide_out_dir, exist_ok=True)

    for patches, batch_coords in tqdm(dataloader, desc=f"Extracting patches from {slide_name}"):
        # Patches are already on GPU as floats in [0,1] range; ensure they are on target device
        patches = patches.to(device, non_blocking=True)
        # Iterate through each patch in the batch and save it
        for i in range(patches.size(0)):
            # Extract one patch tensor (C,H,W) and convert to uint8 image on CPU
            patch_tensor = patches[i]
            # Convert float [0,1] to uint8 [0,255]
            patch_uint8 = (patch_tensor * 255.0).round().clamp(0, 255).to(torch.uint8)
            # Move to CPU and convert to numpy (H, W, C)
            patch_img_array = patch_uint8.permute(1, 2, 0).cpu().numpy()
            # Create PIL image from numpy array
            img = Image.fromarray(patch_img_array)
            # Determine the coordinate for this patch
            x_coord = int(batch_coords[i, 0].item())
            y_coord = int(batch_coords[i, 1].item())
            # Compose the output filename
            tile_filename = f"{wsi_name}_{x_coord}_{y_coord}.tif"
            out_path = os.path.join(slide_out_dir, tile_filename)
            # Save the image tile
            img.save(out_path)

    print(f"Completed extracting patches for {slide_name}. Saved images to {slide_out_dir}.")