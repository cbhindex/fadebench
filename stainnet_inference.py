#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StainNet batch colour-normalisation inference script.

Takes a directory of source images (e.g. destained-restained 500×500 patches),
runs the trained StainNet model to colour-normalise them, and saves the results
as PNG files preserving the original filename stem.

The model is resolution-agnostic (all 1×1 convolutions), so this script works
for any image size: 500×500 patches or 3000×3000 ROIs.

I/O performance notes
---------------------
• pin_memory=True   — allocates host tensors in page-locked (pinned) memory,
                      enabling faster DMA transfers to the GPU.
• non_blocking=True — makes the host-to-device copy asynchronous so CPU-side
                      work (loading the next batch) can overlap with the GPU.
• num_workers       — pre-fetches and decodes images in parallel worker
                      processes; frees the main process to submit GPU work.
• batch_size        — StainNet is 1×1-conv only (memory-bandwidth bound, not
                      compute bound), so larger batches amortise per-batch
                      launch overhead and improve throughput significantly.
                      Default 64 works well for 500×500 images on a modern GPU.

Usage
-----
    python stainnet_inference.py \\
        --input_dir  /path/to/roi/train_val_test/roi_500_desres_test \\
        --output_dir /path/to/roi/stainnet_output_test \\
        --model_path /path/to/StainNet/checkpoints/StainNet_layer3_ch32.pth \\
        --gpu 3

    # Or with the public pre-trained histopathology model:
    python stainnet_inference.py \\
        --input_dir  /path/to/roi/train_val_test/roi_500_desres_test \\
        --output_dir /path/to/roi/stainnet_output_test_public \\
        --model_path /path/to/StainNet/checkpoints/aligned_histopathology_dataset/StainNet-Public_layer3_ch32.pth \\
        --gpu 3

Environment: the `fadebench` conda env (README, Installation).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ---------------------------------------------------------------------------
# StainNet model
# Re-implements the StainNet architecture (https://github.com/khtao/StainNet;
# Kang et al., "StainNet: a fast and robust stain normalization network",
# Front. Med. 8, 746307, 2021) with the same layer and attribute names, so that
# the published StainNet checkpoints load; kept in this script so that it runs
# without the StainNet repository on sys.path.
# Architecture: a sequence of 1×1 Conv → ReLU blocks.
# ---------------------------------------------------------------------------
class StainNet(nn.Module):
    """
    Pixel-wise colour-transformation network (all 1×1 convolutions).
    Fully resolution-agnostic — works on any spatial image size.
    """
    def __init__(
        self,
        input_nc: int = 3,
        output_nc: int = 3,
        n_layer: int = 3,
        n_channel: int = 32,
        kernel_size: int = 1,
    ):
        super().__init__()
        layers = []
        layers.append(
            nn.Conv2d(input_nc, n_channel,
                      kernel_size=kernel_size, bias=True,
                      padding=kernel_size // 2)
        )
        layers.append(nn.ReLU(inplace=True))
        for _ in range(n_layer - 2):
            layers.append(
                nn.Conv2d(n_channel, n_channel,
                          kernel_size=kernel_size, bias=True,
                          padding=kernel_size // 2)
            )
            layers.append(nn.ReLU(inplace=True))
        layers.append(
            nn.Conv2d(n_channel, output_nc,
                      kernel_size=kernel_size, bias=True,
                      padding=kernel_size // 2)
        )
        self.rgb_trans = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rgb_trans(x)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
_SUPPORTED_EXTS = {
    '.tif', '.tiff', '.TIF', '.TIFF',
    '.png', '.PNG',
    '.jpg', '.jpeg', '.JPG', '.JPEG',
    '.bmp', '.BMP',
}


class ImageFolderDataset(Dataset):
    """
    Flat image folder dataset.
    Returns (float32 CHW tensor in [-1, 1], filename string) per item.

    Normalisation matches StainNet training convention:
        pixel [0,255] → /255 → [0,1] → subtract 0.5, multiply 2 → [-1,1]
    """

    def __init__(self, root: str):
        root = Path(root)
        if not root.is_dir():
            raise NotADirectoryError(f"Input directory not found: {root}")
        self.files = sorted(
            p for p in root.iterdir() if p.suffix in _SUPPORTED_EXTS
        )
        if not self.files:
            raise FileNotFoundError(
                f"No supported images found in: {root}\n"
                f"Supported extensions: {sorted(_SUPPORTED_EXTS)}"
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.files[idx]
        img = np.array(Image.open(path).convert('RGB'), dtype=np.float32)
        # [0, 255]  →  [0, 1]  →  [-1, 1]
        img = (img / 255.0 - 0.5) * 2.0
        tensor = torch.from_numpy(img).permute(2, 0, 1)  # HWC → CHW
        return tensor, path.name


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def run_inference(args: argparse.Namespace) -> None:

    # ── Device ──────────────────────────────────────────────────────────────
    if not torch.cuda.is_available():
        print("[WARNING] CUDA not available — falling back to CPU.", file=sys.stderr)
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.gpu}')
        # Restrict visibility to the chosen GPU only so other jobs on the
        # machine are unaffected.
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu))

    # ── Model ────────────────────────────────────────────────────────────────
    model = StainNet(
        input_nc=args.input_nc,
        output_nc=args.output_nc,
        n_layer=args.n_layer,
        n_channel=args.channels,
    )

    state = torch.load(args.model_path, map_location='cpu')

    # A checkpoint saved from an nn.DataParallel wrapper (model.state_dict()
    # instead of model.module.state_dict()) carries a "module." prefix on every
    # key; strip it so that both kinds of checkpoint load.
    if any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.', '', 1): v for k, v in state.items()}

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # ── Dataset / DataLoader ─────────────────────────────────────────────────
    dataset = ImageFolderDataset(args.input_dir)

    # persistent_workers keeps worker processes alive between batches,
    # avoiding the per-epoch fork overhead.  Requires num_workers > 0.
    use_persistent = args.num_workers > 0

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=use_persistent,
    )

    # ── Output directory ─────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print(f"  Input dir : {args.input_dir}")
    print(f"  Images    : {len(dataset)}")
    print(f"  Output dir: {out_dir}")
    print(f"  Model     : {args.model_path}")
    print(f"  Device    : {device}")
    print(f"  Batch size: {args.batch_size}  |  Workers: {args.num_workers}")
    print(f"  StainNet  : n_layer={args.n_layer}, channels={args.channels}")
    print("=" * 60)

    # ── Main inference loop ───────────────────────────────────────────────────
    n_saved = 0
    with torch.no_grad():
        for imgs, filenames in tqdm(loader, desc='StainNet', unit='batch'):

            # Async host→device copy (overlaps with CPU pre-fetch of next batch)
            imgs = imgs.to(device, non_blocking=True)

            # Forward pass: input in [-1, 1], output in [-1, 1]
            outputs = model(imgs)

            # De-normalise: [-1, 1] → [0, 1] → clamp → uint8
            outputs = (outputs * 0.5 + 0.5).clamp(0.0, 1.0)

            # Move to CPU as uint8 numpy: shape (B, C, H, W)
            outputs_np = (
                outputs.cpu().numpy() * 255.0 + 0.5
            ).astype(np.uint8)

            for arr, fname in zip(outputs_np, filenames):
                # arr: (C, H, W) → (H, W, C) for PIL
                pil_img = Image.fromarray(arr.transpose(1, 2, 0))
                stem = Path(fname).stem
                out_path = out_dir / f'{stem}.{args.output_ext}'
                pil_img.save(out_path)
                n_saved += 1

    print(f"\nDone. Saved {n_saved} images → {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='StainNet colour-normalisation inference.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required
    p.add_argument('--input_dir', required=True,
                   help='Directory of source images to colour-normalise.')
    p.add_argument('--output_dir', required=True,
                   help='Directory to write normalised PNG images.')
    p.add_argument('--model_path', required=True,
                   help='Path to the trained StainNet .pth checkpoint.')

    # Hardware
    p.add_argument('--gpu', type=int, default=0,
                   help='CUDA device index. Default: 0.')
    p.add_argument('--batch_size', type=int, default=64,
                   help=(
                       'Images per batch. StainNet is 1×1-conv (memory-BW '
                       'bound), so larger batches improve throughput.'
                   ))
    p.add_argument('--num_workers', type=int, default=8,
                   help='DataLoader worker processes for parallel image loading.')

    # Model architecture — must match the checkpoint
    p.add_argument('--input_nc', type=int, default=3,
                   help='Input image channels.')
    p.add_argument('--output_nc', type=int, default=3,
                   help='Output image channels.')
    p.add_argument('--n_layer', type=int, default=3,
                   help='Number of conv layers in StainNet.')
    p.add_argument('--channels', type=int, default=32,
                   help='Feature channels per layer.')
    p.add_argument('--output_ext', type=str, default='png',
                   choices=['png', 'tif', 'tiff'],
                   help='Output image format/extension. Default: png.')

    return p.parse_args()


if __name__ == '__main__':
    run_inference(parse_args())
