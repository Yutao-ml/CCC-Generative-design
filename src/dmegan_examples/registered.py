"""Footprint integration for the 512-to-100 field transfer."""
import numpy as np
import torch


def overlap():
    i = np.arange(100)[:, None] * 512
    j = np.arange(512)[None, :] * 100
    return np.maximum(0, np.minimum(i + 512, j + 100) - np.maximum(i, j)) / 512


def area_tensor(images):
    if images.shape[-2:] != (512, 512):
        raise ValueError("Expected 512 by 512 sections")
    a = torch.as_tensor(overlap(), dtype=images.dtype, device=images.device)
    return a @ images @ a.T


def encode(images):
    a = overlap()
    if images.shape[-2:] != (512, 512) or images.dtype != np.uint8:
        raise ValueError("Expected 8-bit 512 by 512 sections")
    return np.rint(a @ images @ a.T).astype(np.uint8)
