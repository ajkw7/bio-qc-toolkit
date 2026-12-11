"""Image discovery and loading."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np

IMAGE_EXTS = {".tif", ".tiff", ".stk", ".lsm", ".png", ".jpg", ".jpeg", ".bmp"}
_TIFF_EXTS = {".tif", ".tiff", ".stk", ".lsm"}

PathLike = Union[str, Path]


def find_images(inputs: Iterable[PathLike], recursive: bool = True) -> List[Path]:
    """Expand files and directories into a sorted, de-duplicated list of image paths."""
    found = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            found.extend(f for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"No such file or directory: {p}")
    seen = set()
    unique: List[Path] = []
    for p in sorted(found, key=lambda x: str(x.resolve())):
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


STACK_MODES = ("error", "max", "mid", "first")


def _reduce_stack(arr: np.ndarray, stack: str, name: str) -> np.ndarray:
    """Collapse the leading (z / time) axis of a 3-D array to one 2-D image."""
    if stack == "max":
        return arr.max(axis=0)
    if stack == "mid":
        return arr[arr.shape[0] // 2]
    if stack == "first":
        return arr[0]
    raise ValueError(
        f"{name}: array shape {arr.shape} is a multi-page stack or multi-channel image; "
        "choose one plane with --channel N and/or --stack max|mid|first"
    )


def _read_with_axes(path: Path) -> Tuple[np.ndarray, Optional[str]]:
    """Read pixel array and optional axis string (e.g. 'ZCYX', 'YXS', 'CZYX')."""
    if path.suffix.lower() in _TIFF_EXTS:
        import tifffile

        with tifffile.TiffFile(path) as tf:
            series = tf.series[0]
            axes = series.axes.upper() if getattr(series, "axes", None) else None
            arr = series.asarray()
            return arr, axes
    from skimage import io as skio

    return skio.imread(path), None


def _squeeze_with_axes(
    arr: np.ndarray, axes: Optional[str], keep_channel: bool = False
) -> Tuple[np.ndarray, Optional[str]]:
    """Squeeze singleton dimensions while keeping Y, X (and optionally C) aligned."""
    if axes is None or len(axes) != arr.ndim:
        return np.squeeze(arr), None
    keep = [
        i
        for i, (dim, ax) in enumerate(zip(arr.shape, axes))
        if dim > 1 or ax in ("Y", "X") or (keep_channel and ax == "C")
    ]
    if len(keep) == arr.ndim:
        return arr, axes
    drop = tuple(i for i in range(arr.ndim) if i not in keep)
    new_axes = "".join(axes[i] for i in keep)
    return np.squeeze(arr, axis=drop), new_axes


def _is_colour_ok(arr: np.ndarray, rgb_any_dtype: bool) -> bool:
    return rgb_any_dtype or arr.dtype == np.uint8 or np.issubdtype(arr.dtype, np.floating)


def _infer_channel_axis_3d(shape: Tuple[int, ...]) -> Optional[int]:
    """Pick the short axis of a 3-D array as channel axis, or None if ambiguous."""
    h, w = shape[1], shape[2]
    if shape[0] < min(h, w):
        return 0
    if shape[2] < min(shape[0], shape[1]):
        return 2
    return None


def get_channel_count(path: PathLike, rgb_any_dtype: bool = False) -> int:
    """Return number of selectable channels for ``path`` (1 for plain 2-D or RGB images)."""
    path = Path(path)
    if path.suffix.lower() in _TIFF_EXTS:
        import tifffile

        with tifffile.TiffFile(path) as tf:
            series = tf.series[0]
            shape = series.shape
            axes = series.axes.upper() if getattr(series, "axes", None) else None
            dtype = np.dtype(series.dtype)
    else:
        from skimage import io as skio

        arr = skio.imread(path)
        shape, axes, dtype = arr.shape, None, arr.dtype

    colour_ok = rgb_any_dtype or dtype == np.uint8 or np.issubdtype(dtype, np.floating)
    if axes and len(axes) == len(shape):
        if "C" in axes:
            c_len = int(shape[axes.index("C")])
            if c_len in (3, 4) and len(shape) == 3 and colour_ok:
                return 1
            return max(1, c_len)
        if "S" in axes:
            s_len = int(shape[axes.index("S")])
            if s_len in (3, 4) and colour_ok and len(shape) == 3:
                return 1
            if len(shape) == 4 and s_len > 1 and not colour_ok:
                return s_len

    squeezed = tuple(d for d in shape if d > 1)
    if len(squeezed) <= 2:
        return 1
    if len(squeezed) == 3:
        if colour_ok and (squeezed[-1] in (3, 4) or squeezed[0] in (3, 4)):
            return 1
        ax = _infer_channel_axis_3d(squeezed)
        return int(squeezed[ax]) if ax is not None else 1
    if len(squeezed) == 4:
        return int(squeezed[1])
    return 1


def _collapse_remaining_axes(arr: np.ndarray, axes: str, stack: str, name: str) -> np.ndarray:
    """Collapse any non-YX axes on an array whose C/S axis has already been handled."""
    if arr.ndim == 2:
        if axes == "XY":
            return np.swapaxes(arr, 0, 1)
        return arr
    if "Y" in axes and "X" in axes:
        y_i, x_i = axes.index("Y"), axes.index("X")
        other = [i for i in range(arr.ndim) if i not in (y_i, x_i)]
        arr = np.moveaxis(arr, other + [y_i, x_i], list(range(arr.ndim)))
        if arr.ndim > 3:
            arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
        return _reduce_stack(arr, stack, name)
    raise ValueError(f"{name}: unsupported axis layout {axes!r} with shape {arr.shape}")


def load_image(
    path: PathLike, channel: Optional[int] = None, stack: str = "error", rgb_any_dtype: bool = False
) -> np.ndarray:
    """Load an image as a 2-D (grayscale) or 3-D (H, W, 3) array in its native dtype.

    Plain 2-D images and RGB images (channels last or first) load directly. Anything else
    needs help: ``channel`` picks one channel of a multi-channel image, and ``stack``
    (``max``, ``mid`` or ``first``) collapses the leading z/time axis of a multi-page
    stack. Multi-dimensional OME-TIFF / ImageJ axes (e.g. ``ZCYX``, ``CZYX``, ``ZYXC``,
    ``TCZYX``) are respected when present. With neither given, multi-plane files raise
    ``ValueError`` so a stack is never silently misread as one field of view.

    Arrays with 3 or 4 planes are only taken to be colour (RGB) images when they are 8-bit
    or float, or when ``rgb_any_dtype`` is true (the pipeline sets it for brightfield).
    A 16-bit 3-channel fluorescence file therefore needs an explicit ``channel`` instead of
    being silently averaged as if it were colour.
    """
    if stack not in STACK_MODES:
        raise ValueError(f"stack must be one of {STACK_MODES}, got {stack!r}")
    path = Path(path)
    arr, axes = _read_with_axes(path)
    orig_shape = arr.shape
    name = path.name
    arr, axes = _squeeze_with_axes(arr, axes, keep_channel=(channel is not None))

    if arr.ndim == 2:
        if channel is not None and channel != 0:
            raise ValueError(f"{name}: channel {channel} is out of range for array shape {orig_shape}")
        if axes == "XY":
            return np.swapaxes(arr, 0, 1)
        return arr

    colour_ok = _is_colour_ok(arr, rgb_any_dtype)

    if axes is not None and len(axes) == arr.ndim:
        # Handle explicit 'C' (channel) axis
        if "C" in axes:
            c_idx = axes.index("C")
            n_ch = arr.shape[c_idx]
            if channel is not None:
                if channel < 0 or channel >= n_ch:
                    raise ValueError(f"{name}: channel {channel} is out of range for array shape {orig_shape}")
                arr = np.take(arr, channel, axis=c_idx)
                axes = axes[:c_idx] + axes[c_idx + 1 :]
                return _collapse_remaining_axes(arr, axes, stack, name)
            if arr.ndim == 3 and n_ch in (3, 4) and colour_ok and stack == "error":
                arr = np.moveaxis(arr, c_idx, -1)
                return arr[..., :3]
            if n_ch > 1:
                raise ValueError(
                    f"{name}: array shape {orig_shape} (axes {axes!r}) has {n_ch} channels; "
                    "select one with --channel N"
                )

        # Handle explicit 'S' (samples/RGB) axis
        if "S" in axes:
            s_idx = axes.index("S")
            n_s = arr.shape[s_idx]
            if channel is not None:
                if channel < 0 or channel >= n_s:
                    raise ValueError(f"{name}: channel {channel} is out of range for array shape {orig_shape}")
                arr = np.take(arr, channel, axis=s_idx)
                axes = axes[:s_idx] + axes[s_idx + 1 :]
                return _collapse_remaining_axes(arr, axes, stack, name)
            if arr.ndim == 3 and n_s in (3, 4) and colour_ok and stack == "error":
                arr = np.moveaxis(arr, s_idx, -1)
                return arr[..., :3]

    # Fallback for non-TIFF or TIFFs without explicit C/S channel axis
    try:
        if arr.ndim == 3 and channel is None:
            if colour_ok and arr.shape[-1] in (3, 4) and arr.shape[0] > 8:
                return arr[..., :3]
            if colour_ok and arr.shape[0] in (3, 4) and arr.shape[1] > 16 and stack == "error":  # channel-first
                return np.moveaxis(arr[:3], 0, -1)
            return _reduce_stack(arr, stack, name)
        if arr.ndim == 3:  # channel given: find the short axis
            ax = _infer_channel_axis_3d(arr.shape)
            if ax is None:
                raise ValueError(f"{name}: cannot tell which axis of shape {orig_shape} holds channels")
            n_ch = arr.shape[ax]
            if channel < 0 or channel >= n_ch:
                raise ValueError(f"{name}: channel {channel} is out of range for array shape {orig_shape}")
            return arr[channel] if ax == 0 else arr[..., channel]
        if arr.ndim == 4 and channel is not None:
            if channel < 0 or channel >= arr.shape[1]:
                raise ValueError(f"{name}: channel {channel} is out of range for array shape {orig_shape}")
            return _reduce_stack(arr[:, channel], stack, name)
    except IndexError:
        raise ValueError(f"{name}: channel {channel} is out of range for array shape {orig_shape}") from None
    raise ValueError(
        f"{name}: unsupported array shape {orig_shape} (use --channel and --stack to select one 2-D plane)"
    )


def to_float(arr: np.ndarray, bit_depth: Optional[int] = None) -> np.ndarray:
    """Convert to float32 on a 0-1 scale using the dtype's range (or explicit ``bit_depth``).

    Absolute intensities are preserved (no per-image rescaling) so that staining
    intensity can be compared across images. Unnormalized float TIFFs (> 1.5) are
    scaled by 255 or 65535 depending on their range; NaN/Inf are replaced with 0.
    """
    if bit_depth is not None:
        if bit_depth <= 0:
            raise ValueError(f"bit_depth must be positive, got {bit_depth}")
        denom = float((1 << bit_depth) - 1)
        out = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return out / denom
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    out = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mx = float(out.max()) if out.size else 0.0
    if mx > 255.0:
        out = out / 65535.0
    elif mx > 1.5:
        out = out / 255.0
    return out
