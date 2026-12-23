"""Run QC over a set of images: discover, group, measure, score."""

from __future__ import annotations

import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .io import (
    MicroQCWarning,
    PathLike,
    find_images,
    float_peak,
    float_scale,
    get_channel_count,
    is_float_image,
    list_series,
    load_image,
    to_float,
)
from .metrics import analyze_image, make_thumbnail, to_gray
from .scoring import ScoringConfig, reference_float_scale, score_table


def assign_group(path: Path, group_by: str = "all") -> str:
    """Name of the comparison group for an image.

    group_by:
      "all"      every image is compared with every other one (default)
      "folder"   compare within the parent folder (e.g. one folder per plate or channel)
      <regex>    anything else is a regular expression matched against the file name
                 (or POSIX path if the pattern contains ``/``); the captured groups
                 (or the whole match if there are none) are joined into the group name.
                 Images that do not match go to group "unmatched".
    """
    if group_by == "all":
        return "all"
    if group_by == "folder":
        return path.parent.name or "."
    m = re.search(group_by, path.name)
    if not m and "/" in group_by:
        m = re.search(group_by, path.as_posix())
    if not m:
        return "unmatched"
    parts = [g for g in m.groups() if g is not None]
    return "_".join(parts) if parts else m.group(0)


_WELL_EXPLICIT = r"(?<![A-Za-z0-9])well[_\-]?([A-Pa-p])(0?[1-9]|1\d|2[0-4])(?=$|[_\-. ])"
_WELL_DEFAULT = r"(?:^|[_\-. ])([A-Pa-p])(0?[1-9]|1\d|2[0-4])(?=$|[_\-. ])"
_AMBIGUOUS_WELL_LETTERS = set("CFP")


def parse_well(name: str, regex: Optional[str] = None) -> Optional[str]:
    """Plate well such as "A01" from a file name, or None.

    The default looks for a token made of a row letter A-P and column 1-24
    ("..._a01_...", "B7.tif"), preferring explicit ``well_A01`` tokens or
    non-ambiguous row letters over common prefixes like ``c01``/``p01``/``f01``
    when multiple candidates appear. Pass ``regex`` with two capture groups
    (row letter, column number) if your naming differs.
    """
    if regex is not None:
        m = re.search(regex, name)
        if not m:
            return None
        return f"{m.group(1).upper()}{int(m.group(2)):02d}"

    m = re.search(_WELL_EXPLICIT, name, flags=re.IGNORECASE)
    if m:
        return f"{m.group(1).upper()}{int(m.group(2)):02d}"

    matches = list(re.finditer(_WELL_DEFAULT, name))
    if not matches:
        return None
    unambiguous = [m for m in matches if m.group(1).upper() not in _AMBIGUOUS_WELL_LETTERS]
    chosen = unambiguous[0] if unambiguous else matches[0]
    return f"{chosen.group(1).upper()}{int(chosen.group(2)):02d}"


def _disambiguate_folders(paths: List[Path]) -> Dict[Path, str]:
    """Return folder group names, disambiguating colliding leaf folder names."""
    parents = {p: p.parent for p in paths}
    by_leaf: Dict[str, set] = {}
    for p, parent in parents.items():
        by_leaf.setdefault(parent.name or ".", set()).add(parent.resolve())
    colliding = {leaf for leaf, dirs in by_leaf.items() if len(dirs) > 1}
    if not colliding:
        return {p: (parent.name or ".") for p, parent in parents.items()}
    resolved_parents = [str(parent.resolve()) for parent in parents.values()]
    try:
        common = Path(os.path.commonpath(resolved_parents))
    except ValueError:
        common = None
    out: Dict[Path, str] = {}
    for p, parent in parents.items():
        leaf = parent.name or "."
        if leaf not in colliding or common is None:
            out[p] = leaf
        else:
            try:
                rel = parent.resolve().relative_to(common).as_posix()
            except ValueError:
                rel = leaf
            out[p] = rel if rel and rel != "." else leaf
    return out


def _analyze_task(task: Tuple[Path, str, bool, Optional[int], str, float, Optional[int], int, Optional[float]]):
    path, modality, thumbnail, channel, stack, dark_offset, bit_depth, series, scale = task
    return analyze_image(
        path,
        modality=modality,
        thumbnail=thumbnail,
        channel=channel,
        stack=stack,
        dark_offset=dark_offset,
        bit_depth=bit_depth,
        scale=scale,
        series=series,
    )


def _validate_patterns(group_by: str, well_regex: Optional[str]) -> None:
    if group_by not in ("all", "folder"):
        try:
            re.compile(group_by)
        except re.error as exc:
            raise ValueError(f"invalid --group-by regex {group_by!r}: {exc}") from exc
    if well_regex is not None:
        try:
            pat = re.compile(well_regex)
        except re.error as exc:
            raise ValueError(f"invalid --well-regex {well_regex!r}: {exc}") from exc
        if pat.groups < 2:
            raise ValueError("well_regex must have at least two capture groups (row letter, column number)")


def _populate_flagged_thumbnails(
    df: pd.DataFrame,
    modality: str,
    stack: str,
    dark_offset: float,
    bit_depth: Optional[int],
) -> None:
    """Compute thumbnails for flagged images (plus up to 20 lowest-scoring non-flagged)."""
    need_idx = list(df.index[df["flagged"] & df["error"].isna()])
    if len(need_idx) < 20:
        extra = (
            df[(~df["flagged"]) & df["error"].isna()]
            .sort_values("overall_score", na_position="last")
            .head(20 - len(need_idx))
            .index
        )
        need_idx.extend(extra)
    for idx in need_idx:
        r = df.loc[idx]
        scale = r.get("_float_scale")
        scale = float(scale) if pd.notna(scale) else None
        ch = int(r["channel"]) if "channel" in df.columns and pd.notna(r.get("channel")) else None
        series = int(r["series"]) if "series" in df.columns and pd.notna(r["series"]) else 0
        try:
            raw = load_image(
                r["path"], channel=ch, stack=stack, rgb_any_dtype=(modality == "brightfield"), series=series
            )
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
            df.at[idx, "thumb"] = make_thumbnail(img, gray, modality)
        except Exception:  # noqa: BLE001
            df.at[idx, "thumb"] = None


def _series_or_first(path: Path) -> List[int]:
    try:
        return list_series(path)
    except Exception:  # noqa: BLE001 - let analyze_image capture the read error
        return [0]


def _reference_scales(reference: dict, guessed: Dict[str, float]) -> Dict[str, float]:
    """Replace the guessed float scale of each group by the one its reference statistics were made with."""
    scales, unknown = {}, []
    for group, guess in guessed.items():
        known = reference_float_scale(reference, group)
        if known is None:
            unknown.append(group)
        scales[group] = float(known if known is not None else guess)
    if unknown:
        why = (
            "has no single float scale for them"
            if "float_scales" in reference
            else "was saved by an older microqc and does not record the float scale"
        )
        warnings.warn(
            f"float images in group(s) {', '.join(unknown[:5])}{', ...' if len(unknown) > 5 else ''}: the reference "
            f"{why}, so their scale is guessed from this run and may differ from the reference; save the reference "
            "again, or pass the same --bit-depth to both runs",
            MicroQCWarning,
            stacklevel=3,
        )
    return scales


def run_qc(
    inputs: Iterable[PathLike],
    modality: str = "fluorescence",
    group_by: str = "all",
    workers: Optional[int] = None,
    thumbnails: Union[bool, str] = True,
    config: Optional[ScoringConfig] = None,
    channel: Optional[Union[int, str]] = None,
    stack: str = "error",
    well_regex: Optional[str] = None,
    dark_offset: float = 0.0,
    bit_depth: Optional[int] = None,
    reference: Optional[dict] = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Score every image under ``inputs`` and return one row per image.

    Group your images so that each group is one *comparable* set: same stain/channel,
    same magnification, same experiment. Scores are relative to the group unless
    ``reference`` is supplied.

    ``channel`` may be an integer index, ``None``, or ``"all"`` (scores every channel
    in multi-channel files as separate groups). ``thumbnails`` may be ``True``/``"all"``,
    ``False``/``"none"``, or ``"flagged"``.

    Every image series of an OME-TIFF gets its own row, numbered in a ``series`` column that is
    only present if some file has more than one.
    """
    _validate_patterns(group_by, well_regex)
    if isinstance(thumbnails, bool):
        thumb_mode = "all" if thumbnails else "none"
    else:
        thumb_mode = str(thumbnails)
    if thumb_mode not in ("all", "flagged", "none"):
        raise ValueError(f"thumbnails must be bool or 'all'|'flagged'|'none', got {thumbnails!r}")

    paths = find_images(inputs)
    if not paths:
        raise ValueError("no images found")

    folder_groups = _disambiguate_folders(paths) if group_by == "folder" else {}

    workers = workers or min(os.cpu_count() or 1, 8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        path_series = [(p, s) for p, found in zip(paths, ex.map(_series_or_first, paths)) for s in found]
    multi_series = any(s > 0 for _, s in path_series)

    tasks = []
    meta: List[Tuple[Path, Optional[int], int]] = []
    for p, s in path_series:
        if channel == "all":
            try:
                n_ch = get_channel_count(p, rgb_any_dtype=(modality == "brightfield"), series=s)
            except Exception:  # noqa: BLE001 - let analyze_image capture the read error
                n_ch = 1
            ch_list = list(range(n_ch)) if n_ch > 1 else [None]
            for ch in ch_list:
                tasks.append((p, modality, thumb_mode == "all", ch, stack, dark_offset, bit_depth, s))
                meta.append((p, ch, s))
        else:
            ch = int(channel) if channel is not None else None
            tasks.append((p, modality, thumb_mode == "all", ch, stack, dark_offset, bit_depth, s))
            meta.append((p, ch, s))

    total = len(tasks)

    groups = []
    for p, ch, _ in meta:
        group = folder_groups[p] if group_by == "folder" else assign_group(p, group_by)
        if channel == "all" and ch is not None:
            group = f"ch{ch}" if group == "all" else f"{group}_ch{ch}"
        groups.append(group)

    # Float images carry no full-scale value, so it is guessed once per group from the brightest pixel,
    # unless the reference they are compared with says which one it used.
    scales: List[Optional[float]] = [None] * total
    if bit_depth is None:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            peaks = list(ex.map(lambda m: float_peak(m[0], m[1], stack, modality == "brightfield", m[2]), meta))
        group_peak: Dict[str, float] = {}
        for group, peak in zip(groups, peaks):
            if peak is not None:
                group_peak[group] = max(peak, group_peak.get(group, peak))
        group_scale = {g: float_scale(pk) for g, pk in group_peak.items()}
        if reference is not None and group_scale:
            group_scale = _reference_scales(reference, group_scale)
        scales = [None if pk is None else group_scale[g] for g, pk in zip(groups, peaks)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            is_float = list(ex.map(lambda m: is_float_image(m[0], m[2]), meta))
        scales = [float((1 << bit_depth) - 1) if f else None for f in is_float]
    tasks = [(*t, s) for t, s in zip(tasks, scales)]

    if workers > 1 and total > 8:
        results: List[Optional[tuple]] = [None] * total
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_to_idx = {ex.submit(_analyze_task, t): i for i, t in enumerate(tasks)}
            done = 0
            for fut in as_completed(fut_to_idx):
                i = fut_to_idx[fut]
                results[i] = fut.result()
                done += 1
                if progress and (done % max(1, total // 20) == 0 or done == total):
                    print(f"\rprocessed {done}/{total} images...", end="", file=sys.stderr, flush=True)
        if progress:
            print(file=sys.stderr)
    else:
        results = []
        for done, t in enumerate(tasks, 1):
            results.append(_analyze_task(t))
            if progress and (done % max(1, total // 20) == 0 or done == total):
                print(f"\rprocessed {done}/{total} images...", end="", file=sys.stderr, flush=True)
        if progress:
            print(file=sys.stderr)

    rows = []
    for res, (p, ch, s), group, scale in zip(results, meta, groups, scales):
        row, thumb = res  # type: ignore[misc]
        row["group"] = group
        if multi_series:
            row["series"] = s
        if ch is not None:
            row["channel"] = ch
        row["_float_scale"] = float("nan") if scale is None else scale
        row["well"] = parse_well(p.name, well_regex)
        row["thumb"] = thumb
        rows.append(row)

    df = pd.DataFrame(rows)
    for col in ("fg_valid", "clip_frac_hi", "clip_frac_lo"):
        if col not in df:
            df[col] = False if col == "fg_valid" else float("nan")
    df["fg_valid"] = df["fg_valid"].fillna(False).astype(bool)

    scored = score_table(df, config, reference=reference)
    if thumb_mode == "flagged":
        _populate_flagged_thumbnails(scored, modality, stack, dark_offset, bit_depth)
    return scored
