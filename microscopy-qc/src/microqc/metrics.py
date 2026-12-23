"""Per-image quality metrics: blur, illumination uniformity and staining.

Everything here is computed on one image in isolation. Turning the raw numbers into
scores relative to the rest of the experiment happens in :mod:`microqc.scoring`.
"""

from __future__ import annotations

import base64
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from skimage import color, filters

from .io import PathLike, load_image, to_float

EPS = 1e-8
MODALITIES = ("fluorescence", "brightfield")
_COMMON_MAXES = {255, 1023, 4095, 16383, 65535}


def to_gray(img: np.ndarray, modality: str) -> np.ndarray:
    """Single-channel float32 version of an image (luminance for brightfield RGB)."""
    if img.ndim == 2:
        return np.ascontiguousarray(img, dtype=np.float32)
    if modality == "brightfield":
        g = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        g = img.mean(axis=-1)
    return np.ascontiguousarray(g, dtype=np.float32)


# --------------------------------------------------------------------------- blur
def _hf_ratio(g: np.ndarray) -> float:
    """Fraction of spectral power at spatial frequencies >= 0.1 cycles/pixel."""
    h, w = g.shape
    ch, cw = min(h, 1024), min(w, 1024)
    if ch < 2 or cw < 2:
        return 0.0
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    crop = g[y0 : y0 + ch, x0 : x0 + cw]
    crop = crop - crop.mean()
    win = np.outer(np.hanning(ch), np.hanning(cw)).astype(np.float32)
    spec = np.fft.rfft2(crop * win)
    power = spec.real**2 + spec.imag**2
    r = np.hypot(np.fft.fftfreq(ch)[:, None], np.fft.rfftfreq(cw)[None, :])
    total = power[r > 0.01].sum()
    return float(power[r >= 0.1].sum() / (total + EPS))


def segment_foreground(gray: np.ndarray, modality: str):
    """Otsu foreground mask on a smoothed image (bright objects for fluorescence, dark for brightfield).

    Returns ``(mask, fraction)``; ``mask`` is None when there is no meaningful foreground
    (constant image, or under 0.05% / over 98% of pixels).
    """
    sm = cv2.GaussianBlur(gray, (0, 0), 2.0)
    try:
        thr = float(filters.threshold_otsu(sm))
    except ValueError:  # constant image
        return None, float("nan")
    fg = sm > thr if modality == "fluorescence" else sm < thr
    frac = float(fg.mean())
    if frac < 0.0005 or frac > 0.98:
        return None, frac
    return fg, frac


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def blur_metrics(
    gray: np.ndarray,
    presmooth: float = 1.0,
    fg: Optional[np.ndarray] = None,
    compute_hf: bool = False,
) -> Dict[str, float]:
    """Focus measures that do not depend on how many cells are in the field.

    The image is lightly smoothed first so shot noise does not masquerade as sharpness.
    When a foreground mask is given, Laplacian variance and Tenengrad are averaged only
    over the neighbourhood of foreground objects and divided by the squared
    foreground/background contrast, so an almost empty field is not scored as blurry
    and dim images are not scored as blurry either. ``edge_sharp`` is the mean gradient
    magnitude along object boundaries over that same contrast: roughly one over the
    edge width in pixels. Without a mask everything falls back to whole-image averages
    normalised by mean intensity squared. Values are log10 because they are heavy-tailed.
    ``log10_hf_ratio`` is only computed when ``compute_hf=True``.
    """
    g = cv2.GaussianBlur(gray, (0, 0), presmooth) if presmooth > 0 else gray
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ten = gx * gx + gy * gy
    mag = np.sqrt(ten) / 8.0  # Sobel 3x3 gain on a unit step is 8 (4 x 2)

    edge_sharp = np.nan
    mask = None
    contrast = 0.0
    if fg is not None and fg.any() and (~fg).any():
        contrast = abs(float(gray[fg].mean()) - float(gray[~fg].mean()))
        mask = cv2.dilate(fg.astype(np.uint8), _disk(7)).astype(bool)
        boundary = (fg.astype(np.uint8) - cv2.erode(fg.astype(np.uint8), _disk(1))).astype(bool)
        if contrast > EPS and boundary.sum() >= 50:
            edge_sharp = float(mag[boundary].mean()) / contrast
    if mask is not None and contrast > EPS:
        norm = contrast**2
        lap_var = float(lap[mask].var()) / norm
        tenengrad = float(ten[mask].mean()) / norm
    else:
        norm = float(gray.mean()) ** 2 + EPS
        lap_var = float(lap.var()) / norm
        tenengrad = float(ten.mean()) / norm
    out = {
        "lap_var": lap_var,
        "log10_lap_var": float(np.log10(lap_var + 1e-12)),
        "log10_tenengrad": float(np.log10(tenengrad + 1e-12)),
        "log10_edge_sharp": float(np.log10(edge_sharp + 1e-12)) if np.isfinite(edge_sharp) else np.nan,
    }
    if compute_hf:
        out["log10_hf_ratio"] = float(np.log10(_hf_ratio(g) + 1e-12))
    return out


# ------------------------------------------------------------------- illumination
_FINE = 33  # resolution of the evaluated illumination surface


def _poly_design(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(x.size), x.ravel(), y.ravel(), (x * x).ravel(), (x * y).ravel(), (y * y).ravel()])


def illumination_fit(
    gray: np.ndarray, modality: str = "fluorescence", grid: int = 10, max_side: int = 512
) -> Dict[str, object]:
    """Fit a smooth (quadratic) surface to the background illumination.

    The image is divided into a grid; each block contributes a low percentile
    (fluorescence, dark background) or high percentile (brightfield, bright background),
    so cells and debris barely affect it. A quadratic surface is then fitted with a
    one-sided pilot trim plus MAD-based outlier rejection, which ignores blocks still
    contaminated by large cells, tissue, or debris.

    Returns ``coef`` (6 polynomial coefficients in coordinates x, y in [-0.5, 0.5]),
    ``ref`` (reference level the metrics are divided by: mean of the fitted surface,
    floored at 5% of the image's bright end for fluorescence so a near-zero background
    cannot explode ratios), ``surface`` (33 x 33 fitted field) and ``resid`` (RMS of the
    block field around the fit, relative to ``ref``; high = patchy rather than smooth).
    """
    if grid < 2:
        raise ValueError(f"grid must be >= 2, got {grid}")
    h, w = gray.shape
    s = min(1.0, max_side / max(h, w))
    small = gray
    if s < 1.0:
        small = cv2.resize(
            gray, (max(grid * 4, int(w * s)), max(grid * 4, int(h * s))), interpolation=cv2.INTER_AREA
        )
    if small.shape[0] < grid or small.shape[1] < grid:
        small = cv2.resize(
            small, (max(small.shape[1], grid), max(small.shape[0], grid)), interpolation=cv2.INTER_LINEAR
        )
    hs, ws = small.shape
    ys = np.linspace(0, hs, grid + 1).astype(int)
    xs = np.linspace(0, ws, grid + 1).astype(int)
    q = 20 if modality == "fluorescence" else 80
    field = np.array(
        [
            [np.percentile(small[ys[i] : ys[i + 1], xs[j] : xs[j + 1]], q) for j in range(grid)]
            for i in range(grid)
        ]
    )
    yy, xx = np.mgrid[0:grid, 0:grid]
    x = xx / (grid - 1) - 0.5
    y = yy / (grid - 1) - 0.5
    D, f = _poly_design(x, y), field.ravel()

    keep = np.ones(f.size, bool)
    if f.size >= 25:
        if modality == "fluorescence":
            keep = f <= np.percentile(f, 85)
        else:
            keep = f >= np.percentile(f, 15)
        if keep.sum() < 12:
            keep = np.ones(f.size, bool)

    coef = np.zeros(6)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(D[keep], f[keep], rcond=None)
        res = f - D @ coef
        sd = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new_keep = np.abs(res) < 2.5 * max(sd, 1e-6 * abs(f.mean()) + 1e-9)
        if new_keep.sum() < 12 or (new_keep == keep).all():
            break
        keep = new_keep

    fy, fx = np.mgrid[0:_FINE, 0:_FINE]
    gx = fx / (_FINE - 1) - 0.5
    gy = fy / (_FINE - 1) - 0.5
    surface = (_poly_design(gx, gy) @ coef).reshape(_FINE, _FINE)
    ref = float(surface.mean())
    if modality == "fluorescence":
        ref = max(ref, 0.05 * float(np.percentile(small, 99.5)))
    ref = max(ref, 1e-6)
    resid = float(np.sqrt(np.mean((f[keep] - (D @ coef)[keep]) ** 2)) / ref)
    return {"coef": coef, "ref": ref, "surface": surface, "resid": resid}


def illumination_metrics(
    gray: np.ndarray,
    modality: str = "fluorescence",
    grid: int = 10,
    max_side: int = 512,
    fit: Optional[Dict[str, object]] = None,
) -> Dict[str, float]:
    """Describe how uneven the illumination is, from the fitted background surface.

    * illum_cv       coefficient of variation of the fitted surface
    * illum_range    (p90 - p10) of the surface / reference level
    * illum_tilt     slope amplitude of the linear terms across the full field
    * illum_vignette (centre - edge) / reference level; positive = darker corners
    * illum_resid    patchiness: scatter of the block field around the smooth fit
    """
    fit = fit if fit is not None else illumination_fit(gray, modality, grid, max_side)
    surf, ref, coef = fit["surface"], fit["ref"], fit["coef"]
    fy, fx = np.mgrid[0:_FINE, 0:_FINE]
    rr = np.hypot(fx / (_FINE - 1) - 0.5, fy / (_FINE - 1) - 0.5)
    return {
        "illum_cv": float(surf.std() / ref),
        "illum_range": float((np.percentile(surf, 90) - np.percentile(surf, 10)) / ref),
        "illum_tilt": float(np.hypot(coef[1], coef[2]) / ref),
        "illum_vignette": float((surf[rr < 0.25].mean() - surf[rr > 0.45].mean()) / ref),
        "illum_resid": float(fit["resid"]),
    }


# ---------------------------------------------------------------------- staining
def _subsample(px: np.ndarray, limit: int = 50_000) -> np.ndarray:
    step = max(1, len(px) // limit)
    return px[::step]


_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def pixel_noise(gray: np.ndarray, where: np.ndarray) -> float:
    """Robust pixel noise SD over ``where`` from a high-pass filter that cancels image structure (Immerkaer 1996)."""
    h = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, _NOISE_KERNEL)[where]
    return float(1.4826 * np.median(np.abs(h - np.median(h))) / 6.0)


def staining_metrics(
    img: np.ndarray,
    gray: np.ndarray,
    modality: str = "fluorescence",
    fg: Optional[np.ndarray] = None,
    frac: float = np.nan,
    bg_surface: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Stain intensity and colour features computed on the segmented foreground.

    ``fg_valid`` is False when no meaningful foreground exists (empty field, pure noise);
    feature values are then NaN. In fluorescence the signal is compared with pixel noise, not
    with the spread of the background: in confluent or defocused fields the background is dim
    cells and halo, and judging by its spread would call those fields empty.

    fluorescence:
      log10_obj_integrated  median over objects of background-subtracted intensity summed
                            over the object and a small halo. Blur redistributes light but
                            conserves it, so unlike peak/mean intensity this barely moves
                            with focus: it is the one used for scoring.
      log10_fg_signal, log10_snr   mean foreground signal and signal over background noise.
    brightfield:  log10 foreground optical density; for RGB also mean haematoxylin and eosin
                  (skimage HED deconvolution) and CIELAB colour of foreground and background
                  (the latter catches white-balance / lamp-colour drift).
    """
    out: Dict[str, float] = {"fg_fraction": frac, "fg_valid": False}
    if fg is None or not fg.any() or not (~fg).any():
        return out

    fg_pix, bg_pix = gray[fg], gray[~fg]
    fg_mean, bg_mean = float(fg_pix.mean()), float(bg_pix.mean())

    if modality == "fluorescence":
        if bg_surface is not None:
            bg_sub = gray - bg_surface
            bg_res = bg_sub[~fg]
            bg_res_med = float(np.median(bg_res))
            bg_sd = float(1.4826 * np.median(np.abs(bg_res - bg_res_med)))
            signal = float(bg_sub[fg].mean() - bg_res_med)
            weights = bg_sub
        else:
            bg_med = float(np.median(bg_pix))
            bg_sd = float(1.4826 * np.median(np.abs(bg_pix - bg_med)))
            signal = fg_mean - bg_mean
            weights = gray - bg_med
        if signal <= 5 * max(pixel_noise(gray, ~fg), 1e-6):
            return out
        out["log10_fg_signal"] = float(np.log10(signal))
        out["log10_snr"] = float(np.log10(signal / max(bg_sd, 1e-6)))
        region = cv2.dilate(fg.astype(np.uint8), _disk(3))
        n, labels = cv2.connectedComponents(region)
        sums = np.bincount(labels.ravel(), weights=weights.ravel(), minlength=n)[1:]
        areas = np.bincount(labels.ravel(), minlength=n)[1:]
        sums = sums[areas >= 20]
        if len(sums) == 0 or np.median(sums) <= 0:
            return out
        out["log10_obj_integrated"] = float(np.log10(np.median(sums)))
    else:
        od = -np.log10(max(fg_mean, 1e-4) / max(bg_mean, 1e-4))
        if od <= 0.01:
            return out
        out["log10_fg_od"] = float(np.log10(od))
        if img.ndim == 3:
            px_fg = np.clip(_subsample(img[fg]), 0, 1)
            px_bg = np.clip(_subsample(img[~fg]), 0, 1)
            bg_rgb = np.maximum(px_bg.mean(axis=0), 1e-3)
            px_fg_wb = np.clip(px_fg / bg_rgb * 0.96, 0, 1)
            hed = color.rgb2hed(px_fg_wb)
            out["hed_h"] = float(hed[:, 0].mean())
            out["hed_e"] = float(hed[:, 1].mean())
            lab_fg = color.rgb2lab(px_fg_wb)
            lab_bg = color.rgb2lab(px_bg)
            out["fg_lab_a"] = float(lab_fg[:, 1].mean())
            out["fg_lab_b"] = float(lab_fg[:, 2].mean())
            out["bg_lab_a"] = float(lab_bg[:, 1].mean())
            out["bg_lab_b"] = float(lab_bg[:, 2].mean())
    out["fg_valid"] = True
    return out


def clip_metrics(raw: np.ndarray, modality: str) -> Dict[str, float]:
    """Fraction of pixels stuck at sensor maximum (``clip_frac_hi``) or zero (``clip_frac_lo``)."""
    del modality  # applies to both fluorescence and brightfield integer sensors
    if not np.issubdtype(raw.dtype, np.integer):
        return {"clip_frac_hi": np.nan, "clip_frac_lo": np.nan}
    top = int(raw.max())
    clip_hi = float((raw == top).mean()) if top in _COMMON_MAXES else 0.0
    clip_lo = float((raw <= 0).mean())
    return {"clip_frac_hi": clip_hi, "clip_frac_lo": clip_lo}


# -------------------------------------------------------------------- thumbnails
def make_thumbnail(img: np.ndarray, gray: np.ndarray, modality: str, size: int = 160) -> str:
    """Base64 JPEG preview. Fluorescence is contrast-stretched per image for visibility."""
    if img.ndim == 3 and modality == "brightfield":
        disp = (np.clip(img, 0, 1) * 255).astype(np.uint8)[..., ::-1]  # RGB -> BGR for OpenCV
    else:
        lo, hi = np.percentile(gray, [1, 99.8])
        disp = (np.clip((gray - lo) / max(hi - lo, EPS), 0, 1) * 255).astype(np.uint8)
    h, w = disp.shape[:2]
    s = size / max(h, w)
    if s < 1:
        disp = cv2.resize(disp, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


# ------------------------------------------------------------------------ driver
def analyze_image(
    path: PathLike,
    modality: str = "fluorescence",
    thumbnail: bool = True,
    channel: Optional[int] = None,
    stack: str = "error",
    dark_offset: float = 0.0,
    bit_depth: Optional[int] = None,
    scale: Optional[float] = None,
    series: int = 0,
) -> Tuple[Dict[str, object], Optional[str]]:
    """Compute all raw metrics for one file. Never raises: failures go into ``error``.

    ``scale`` is the full-scale value for float images (see ``to_float``); ``series`` picks one
    image series of a multi-series file.
    """
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
    row: Dict[str, object] = {"path": str(path)}
    thumb = None
    try:
        raw = load_image(path, channel=channel, stack=stack, rgb_any_dtype=(modality == "brightfield"), series=series)
        row.update(clip_metrics(raw, modality))
        if dark_offset > 0:
            arr_sub = np.maximum(raw.astype(np.float32) - float(dark_offset), 0.0)
            if bit_depth is not None:
                img = to_float(arr_sub, bit_depth=bit_depth)
            elif np.issubdtype(raw.dtype, np.integer):
                img = arr_sub / float(np.iinfo(raw.dtype).max)
            else:
                img = to_float(arr_sub, scale=scale)
        else:
            img = to_float(raw, bit_depth=bit_depth, scale=scale)

        gray = to_gray(img, modality)
        row["height"], row["width"] = int(gray.shape[0]), int(gray.shape[1])

        fit = illumination_fit(gray, modality)
        row.update(illumination_metrics(gray, modality, fit=fit))
        row["_illum_coef"] = np.asarray(fit["coef"], dtype=float).tolist()

        bg_surf = cv2.resize(
            np.asarray(fit["surface"], dtype=np.float32),
            (gray.shape[1], gray.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        norm_surf = np.clip(bg_surf / max(float(fit["ref"]), 1e-6), 0.25, 4.0)
        if modality == "brightfield":
            gray_flat = gray / norm_surf
        else:
            p995 = float(np.percentile(gray[::4, ::4], 99.5))
            if float(bg_surf.mean()) > 0.02 * p995:
                gray_flat = gray / norm_surf
            else:
                gray_flat = gray - bg_surf

        fg, frac = segment_foreground(gray_flat, modality)
        stain = staining_metrics(img, gray, modality, fg, frac, bg_surface=bg_surf)
        row.update(stain)

        if fg is not None and stain["fg_valid"]:
            row.update(blur_metrics(gray_flat, fg=fg))
        else:
            row.update({
                "lap_var": np.nan,
                "log10_lap_var": np.nan,
                "log10_tenengrad": np.nan,
                "log10_edge_sharp": np.nan,
            })

        if thumbnail:
            thumb = make_thumbnail(img, gray, modality)
        row["error"] = None
    except Exception as exc:  # noqa: BLE001 - one bad file must not abort a whole run
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row, thumb
