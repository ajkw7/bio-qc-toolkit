"""Estimate a per-group flat-field (illumination correction) image.

The correction is the median, across the group's images, of each image's fitted
background surface divided by its own mean, so it has mean 1 and captures the systematic
shading (vignetting, tilt) shared by the group. Apply it as ``corrected = image / flat``.
For fluorescence it treats the fitted background as purely multiplicative; subtract a
dark/camera offset first if you have one.
"""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .io import PathLike, load_image, to_float
from .metrics import _FINE, _poly_design, illumination_fit, to_gray


def flatfield_from_coefs(coefs: Sequence[Sequence[float]], shape: Tuple[int, int]) -> np.ndarray:
    """Reconstruct a median flat-field (mean 1, float32) from 6-term polynomial coefficients."""
    fy, fx = np.mgrid[0:_FINE, 0:_FINE]
    D = _poly_design(fx / (_FINE - 1) - 0.5, fy / (_FINE - 1) - 0.5)
    surfaces = []
    for c in coefs:
        surf = (D @ np.asarray(c, dtype=np.float64)).reshape(_FINE, _FINE)
        m = float(surf.mean())
        if m > 1e-9:
            surfaces.append(surf / m)
    if not surfaces:
        raise ValueError("no valid illumination surfaces to estimate a flat-field from")
    flat = np.median(np.stack(surfaces), axis=0).astype(np.float32)
    flat = cv2.resize(flat, (int(shape[1]), int(shape[0])), interpolation=cv2.INTER_CUBIC)
    flat = np.clip(flat, 0.05, None)
    return (flat / flat.mean()).astype(np.float32)


def flatfield_preview_b64(flat: np.ndarray, size: int = 180) -> str:
    """Base64 PNG preview of a flat-field surface using the viridis colormap."""
    lo, hi = float(flat.min()), float(flat.max())
    if hi - lo < 1e-6:
        norm = np.full(flat.shape, 128, dtype=np.uint8)
    else:
        norm = np.clip((flat - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    h, w = norm.shape[:2]
    s = size / max(h, w)
    if s < 1:
        norm = cv2.resize(norm, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
    ok, buf = cv2.imencode(".png", colored)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def estimate_flatfield(
    paths: Sequence[PathLike],
    modality: str = "fluorescence",
    channel: Optional[int] = None,
    stack: str = "error",
    dark_offset: float = 0.0,
    bit_depth: Optional[int] = None,
    series: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Flat-field (mean 1, float32) at the pixel size of the first readable image.

    ``series`` gives the image series to read from each path (default: the first).
    """
    coefs, shape = [], None
    for p, s in zip(paths, series if series is not None else [0] * len(paths)):
        try:
            raw = load_image(p, channel=channel, stack=stack, rgb_any_dtype=(modality == "brightfield"), series=s)
            if dark_offset > 0:
                arr_sub = np.maximum(raw.astype(np.float32) - float(dark_offset), 0.0)
                if bit_depth is not None:
                    img = to_float(arr_sub, bit_depth=bit_depth)
                elif np.issubdtype(raw.dtype, np.integer):
                    img = arr_sub / float(np.iinfo(raw.dtype).max)
                else:
                    img = to_float(arr_sub)
            else:
                img = to_float(raw, bit_depth=bit_depth)
            gray = to_gray(img, modality)
        except Exception:  # noqa: BLE001 - skip unreadable files
            continue
        if shape is None:
            shape = gray.shape
        if gray.shape != shape:
            continue
        coefs.append(illumination_fit(gray, modality)["coef"])
    if not coefs or shape is None:
        raise ValueError("no readable images of a common size to estimate a flat-field from")
    return flatfield_from_coefs(coefs, shape)


def save_flatfields(
    df,
    out_dir: Path,
    modality: str = "fluorescence",
    channel: Optional[int] = None,
    stack: str = "error",
    dark_offset: float = 0.0,
    bit_depth: Optional[int] = None,
    previews_out: Optional[Dict[str, Dict[str, object]]] = None,
) -> Dict[str, Path]:
    """Write one ``flatfield_<group>.tif`` per group of a scored table; return the paths.

    Uses cached ``_illum_coef`` from ``df`` when available to avoid re-reading images.
    If ``previews_out`` dict is passed, populates it with base64 previews and shading bounds.
    """
    import re

    import tifffile

    out_dir.mkdir(parents=True, exist_ok=True)
    by_group = defaultdict(list)
    has_coefs = "_illum_coef" in df.columns and {"height", "width"}.issubset(df.columns)
    for _, r in df[df["error"].isna()].iterrows():
        by_group[str(r["group"])].append(r)

    written: Dict[str, Path] = {}
    for group, rows in by_group.items():
        flat = None
        if has_coefs:
            shapes = [
                (int(r["height"]), int(r["width"]))
                for r in rows
                if isinstance(r.get("_illum_coef"), (list, tuple, np.ndarray))
                and np.isfinite(r.get("height", np.nan))
            ]
            if shapes:
                modal_shape = Counter(shapes).most_common(1)[0][0]
                coefs = [
                    r["_illum_coef"]
                    for r in rows
                    if isinstance(r.get("_illum_coef"), (list, tuple, np.ndarray))
                    and (int(r["height"]), int(r["width"])) == modal_shape
                ]
                try:
                    flat = flatfield_from_coefs(coefs, modal_shape)
                except ValueError:
                    flat = None
        if flat is None:
            paths = [r["path"] for r in rows]
            series = [int(r["series"]) if np.isfinite(r.get("series", np.nan)) else 0 for r in rows]
            ch_val = rows[0].get("channel")
            has_ch = "channel" in df.columns and ch_val is not None and np.isfinite(ch_val)
            ch = int(ch_val) if has_ch else channel
            try:
                flat = estimate_flatfield(
                    paths, modality, ch, stack, dark_offset=dark_offset, bit_depth=bit_depth, series=series
                )
            except ValueError:
                continue
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", group) or "group"
        target = out_dir / f"flatfield_{safe}.tif"
        tifffile.imwrite(target, flat)
        written[group] = target
        if previews_out is not None:
            previews_out[group] = {
                "b64": flatfield_preview_b64(flat),
                "min": float(flat.min()),
                "max": float(flat.max()),
                "path": target.name,
            }
    return written
