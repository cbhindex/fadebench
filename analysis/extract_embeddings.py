#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-foundation-model embedding extraction for the 3000×3000 ROIs of one
condition (the paired desres reference, the faded Original or a normaliser's output).

Embeds ROIs with several *patch/tile-level* foundation models under one fixed
extraction regime, so that only the encoder differs between runs:

  - tile each ROI into 224×224 patches (13×13 = 169 tiles per ROI, dropping the
    88-px right/bottom margin)
  - encode each tile with the chosen model's canonical eval-transform + forward
  - mean-pool the (169, D) tile embeddings to a single (D,) ROI embedding
  - fp32, no autocast, model.eval(), torch.no_grad()
  - filter to the test set via --split_csv; every test ROI is encoded

Encoders (--model):
  uni_v2     timm create_model('hf-hub:MahmoodLab/UNI2-h')             1536-d
  virchow    Trident encoder_factory('virchow')    (paige-ai/Virchow)  2560-d
  conch_v15  Trident encoder_factory('conch_v15')  (MahmoodLab/conchv1_5) 768-d
  resnet50   Trident encoder_factory('resnet50')   (timm resnet50)     1024-d
  phikon_v2  Trident encoder_factory('phikon_v2')  (owkin/phikon-v2)   1024-d

For every model except uni_v2 the encoder is built through Trident's
`encoder_factory`, which supplies the model-specific eval transform and forward
pass (e.g. Virchow's CLS⊕mean-patch concat, Phikon's CLS token, ResNet50's
global pool). uni_v2 is built directly with timm (UNI2-h architecture kwargs and
the eval transform from its pretrained config). All models are forced to fp32
with no autocast, so every encoder and condition shares one extraction regime.

Output: one .h5 per encoder × condition (--out_h5; one dataset per ROI):
    key      = "{case_id}_{x}_{y}"
    value    = float32 array of shape (D,)
    attrs    = case_id, x, y, n_tiles
    file attr: model = <model name>

Environment: the `fadebench` conda env (README, Installation: requirements.txt with
torch 2.6.0 and timm 0.9.16, plus Trident commit 475e593).
Gated HuggingFace models require `huggingface-cli login` with an approved token.
"""

import argparse
import re
from pathlib import Path
from typing import Callable, Optional, Tuple

import h5py
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import pandas as pd

Image.MAX_IMAGE_PIXELS = None

MODELS = ("uni_v2", "virchow", "conch_v15", "resnet50", "phikon_v2")

_NAME_RE = re.compile(r"^(?P<case>.+?)_(?P<x>\d+)_(?P<y>\d+)\.(?:tif|tiff|png|jpg|jpeg)$",
                      re.IGNORECASE)


def parse_roi_name(name: str) -> Optional[Tuple[str, int, int]]:
    m = _NAME_RE.match(name)
    if not m:
        return None
    return m.group("case"), int(m.group("x")), int(m.group("y"))


# ── encoder factory ───────────────────────────────────────────────────────────

def build_encoder(model_name: str, device: torch.device) -> Tuple[Callable, Callable]:
    """
    Build a tile-level encoder.

    Returns (forward_fn, transform):
        forward_fn(batch)  batch is a (B, 3, H, W) float tensor on `device`;
                           returns a (B, D) tensor of tile embeddings.
        transform(pil_img) PIL.Image → CHW float tensor (the model's canonical
                           eval preprocessing).

    All models run in fp32 with NO autocast.
    """
    if model_name == "uni_v2":
        # UNI2-h through timm: its published architecture kwargs, and the eval
        # transform resolved from its pretrained config.
        import timm
        from timm.data import resolve_data_config
        from timm.data.transforms_factory import create_transform

        timm_kwargs = dict(
            img_size=224, patch_size=14, depth=24, num_heads=24,
            init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2,
            num_classes=0, no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
            reg_tokens=8, dynamic_img_size=True,
        )
        model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **timm_kwargs)
        model = model.eval().to(device).float()
        transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

        def forward_fn(batch):
            return model(batch)

        return forward_fn, transform

    # Every other model: Trident's canonical loader (per-model transform + forward).
    from trident.patch_encoder_models.load import encoder_factory

    enc = encoder_factory(model_name)
    enc = enc.eval().to(device).float()   # force fp32; ignore enc.precision metadata
    transform = enc.eval_transforms

    def forward_fn(batch):
        return enc(batch)

    return forward_fn, transform


# ── tiling + pooling ──────────────────────────────────────────────────────────

def tile_indices(W: int, H: int, tile: int):
    for y in range(0, H - tile + 1, tile):
        for x in range(0, W - tile + 1, tile):
            yield x, y


@torch.no_grad()
def extract_roi_embedding(forward_fn, transform, img: Image.Image, tile: int,
                          batch_size: int, device: torch.device) -> Tuple[np.ndarray, int]:
    W, H = img.size
    coords = list(tile_indices(W, H, tile))
    tensors = [transform(img.crop((x, y, x + tile, y + tile))) for (x, y) in coords]
    embs = []
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i:i + batch_size]).to(device, non_blocking=True).float()
        out = forward_fn(batch).float().cpu().numpy()
        embs.append(out)
    arr = np.concatenate(embs, axis=0)
    return arr.mean(axis=0).astype(np.float32), len(tensors)


def _load_test_cases(split_csv: Optional[Path]) -> Optional[set]:
    if split_csv is None:
        return None
    df = pd.read_csv(split_csv)
    return set(df.loc[df["split"] == "test", "case_ID"].astype(str))


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS,
                    help="Tile-level foundation model to use as the encoder.")
    ap.add_argument("--roi_dir",    required=True, help="3000×3000 ROI directory.")
    ap.add_argument("--out_h5",     required=True, help="Output .h5 path.")
    ap.add_argument("--split_csv",  default=None,  help="train_val_test_split.csv (test filter).")
    ap.add_argument("--tile_size",  type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--gpu",        type=int, default=0,
                    help="CUDA device index (the CPU is used when CUDA is not available).")
    ap.add_argument("--num_threads", type=int, default=12,
                    help="Cap torch intra-op CPU threads (torch.set_num_threads).")
    args = ap.parse_args()

    torch.set_num_threads(args.num_threads)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    roi_dir = Path(args.roi_dir)
    out_h5  = Path(args.out_h5)
    test_cases = _load_test_cases(Path(args.split_csv)) if args.split_csv else None

    # Group ROIs by case_id; cases are encoded in sorted order, ROIs within a case
    # in filename order.
    from collections import defaultdict
    by_case = defaultdict(list)
    for p in sorted(roi_dir.iterdir()):
        parsed = parse_roi_name(p.name)
        if parsed is None:
            continue
        case_id, x, y = parsed
        if test_cases is not None and case_id not in test_cases:
            continue
        by_case[case_id].append((p, case_id, x, y))

    work = []
    for case_id, items in sorted(by_case.items()):
        work.extend(items)

    if not work:
        raise SystemExit(f"No matching ROIs found under {roi_dir}. Nothing written.")

    print(f"Loading '{args.model}' on {device} …")
    forward_fn, transform = build_encoder(args.model, device)

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    # Resume support: skip ROIs whose key already exists in the H5
    existing = set()
    if out_h5.is_file():
        with h5py.File(out_h5, "r") as f:
            existing = set(f.keys())
        print(f"Resuming — {len(existing)} ROIs already encoded in {out_h5}")

    import time
    total = len(work)
    print(f"Encoding {total} ROIs (model={args.model}, tile={args.tile_size}, "
          f"batch={args.batch_size}) → {out_h5}", flush=True)
    t_start = time.time()
    processed = 0  # newly-encoded this run (excludes resumed/skipped)
    failed = 0
    with h5py.File(out_h5, "a") as f_out:
        f_out.attrs["model"] = args.model
        for idx, (p, case_id, x, y) in enumerate(tqdm(work, desc=f"{args.model}:{out_h5.stem}")):
            key = f"{case_id}_{x}_{y}"
            if key in existing:
                continue
            try:
                with Image.open(p) as img:
                    img_rgb = img.convert("RGB")
                    emb, n_tiles = extract_roi_embedding(
                        forward_fn, transform, img_rgb,
                        args.tile_size, args.batch_size, device,
                    )
            except Exception as e:
                print(f"  skip {p.name}: {type(e).__name__}: {e}")
                failed += 1
                continue
            dset = f_out.create_dataset(key, data=emb, compression="gzip", compression_opts=4)
            dset.attrs["case_id"] = case_id
            dset.attrs["x"]       = x
            dset.attrs["y"]       = y
            dset.attrs["n_tiles"] = n_tiles
            processed += 1
            if processed % 100 == 0:
                keys_in_file = len(existing) + processed
                rate = processed / max(time.time() - t_start, 1e-6)  # ROIs/s (this run)
                remaining = total - (idx + 1)
                eta_h = (remaining / rate) / 3600 if rate > 0 else float("nan")
                # One flushed, fixed-format line, so progress can be read from the
                # run log without opening the h5.
                print(f"PROGRESS model={args.model} file={out_h5.stem} "
                      f"pos={idx + 1}/{total} keys={keys_in_file} "
                      f"rate={rate:.2f}roi/s eta={eta_h:.1f}h", flush=True)

    if processed == 0 and failed:
        raise SystemExit(f"None of the {failed} ROIs left to encode could be read. Nothing encoded.")
    print(f"Done. model={args.model} file={out_h5.stem} "
          f"encoded_this_run={processed} total_keys={len(existing) + processed}",
          flush=True)


if __name__ == "__main__":
    main()
