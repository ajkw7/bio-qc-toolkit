"""Synthetic microscopy images with known, controllable defects."""

from __future__ import annotations

import cv2
import numpy as np

SIZE = 512


def fluorescence(
    seed: int,
    blur: float = 0.0,
    vignette: float = 0.0,
    tilt: float = 0.0,
    gain: float = 1.0,
    n_cells: int = 60,
    dark_offset: float = 0.0,
    patchy: float = 0.0,
) -> np.ndarray:
    """16-bit fluorescence field: bright blobs on dark background with shot + read noise."""
    rng = np.random.default_rng(seed)
    img = np.zeros((SIZE, SIZE), np.float32)
    for _ in range(n_cells):
        cx, cy = rng.integers(20, SIZE - 20, 2)
        r = rng.uniform(5, 9)
        cv2.circle(img, (int(cx), int(cy)), int(r), float(rng.uniform(0.6, 1.0)), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)  # in-focus optical softness
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / (SIZE - 1) - 0.5
    field = 1.0 - vignette * (xx**2 + yy**2) / 0.5 + tilt * xx
    if patchy > 0:
        field = field + patchy * np.sin(4 * np.pi * xx) * np.cos(4 * np.pi * yy)
    img = (0.05 + 0.6 * img) * gain * field
    img = rng.poisson(np.clip(img, 0, None) * 2000) / 2000.0 + rng.normal(0, 0.004, img.shape)
    vals = img * 65535.0 + dark_offset
    return np.clip(vals, 0, 65535).astype(np.uint16)


def brightfield(
    seed: int,
    blur: float = 0.0,
    vignette: float = 0.0,
    hematoxylin: float = 1.0,
    eosin: float = 1.0,
    wb_shift: tuple = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """8-bit RGB H&E-like field: pink background, purple nuclei, controllable stain strength."""
    rng = np.random.default_rng(seed)
    nuc = np.zeros((SIZE, SIZE), np.float32)
    for _ in range(80):
        cx, cy = rng.integers(20, SIZE - 20, 2)
        cv2.circle(nuc, (int(cx), int(cy)), int(rng.uniform(5, 9)), 1.0, -1)
    nuc = cv2.GaussianBlur(nuc, (0, 0), 1.2)
    tissue = cv2.GaussianBlur(rng.random((SIZE, SIZE)).astype(np.float32), (0, 0), 15)
    tissue = (tissue - tissue.min()) / (np.ptp(tissue) + 1e-6)
    od_h = np.array([0.65, 0.70, 0.29]) * (0.9 * nuc[..., None]) * hematoxylin
    od_e = np.array([0.07, 0.99, 0.11]) * (0.15 + 0.2 * tissue[..., None]) * eosin
    img = 0.96 * np.exp(-(od_h + od_e))
    if blur > 0:
        img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / (SIZE - 1) - 0.5
    img = img * (1.0 - vignette * (xx**2 + yy**2) / 0.5)[..., None]
    img = img * np.asarray(wb_shift, dtype=np.float32)[None, None, :]
    img = img + rng.normal(0, 0.005, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
