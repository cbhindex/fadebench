#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helper functions for SSIM calculation.

"""

# package import
import cv2
from skimage.metrics import structural_similarity as ssim
from pathlib import Path

# Read image in gray scale for SSIM score calculation
def read_gray(p: Path):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# SSIM score calculation
def compute_ssim(gray_a, gray_b):
    # ensure same size; resize B to A if needed
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(gray_b, (gray_a.shape[1], gray_a.shape[0]), interpolation=cv2.INTER_AREA)
        
    # skimage.ssim expects data_range; our dtype is uint8 -> range 255
    return ssim(gray_a, gray_b, data_range=255)

# Downscale image to compare large-level structual similarity with SSIM
def downscale(img, target=512):
    h, w = img.shape[:2]
    scale = target / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    return img