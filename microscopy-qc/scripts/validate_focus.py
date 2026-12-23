#!/usr/bin/env python3
"""Check that blur metrics track known defocus, using a BBBC focus z-stack (e.g. BBBC006).

BBBC006 images the same fields at many z offsets, so defocus is known for every image:
distance from the best-focus plane. A good blur metric should fall monotonically with
that distance. This script groups images by field (well + site), scores each group, and
reports the Spearman correlation between |z - z_focus| and ``blur_z`` (continuous, no
one-sided 100-clipping plateau) as well as ``blur_score``, averaged over fields.

    uv run scripts/validate_focus.py data/BBBC006 --z-regex "images_z_(\\d+)" --z-focus 16 \\
        --field-regex "(_[a-p]\\d{2}_s\\d_w\\d)" --channel-regex "(_w\\d)"

* --z-regex is searched in the full path (folder or file name), first capture group = z index.
* --field-regex is matched on the file name; images sharing the captured text are one field.
* --channel-regex (optional) is matched on the field text. The nominal focus plane is where the autofocus
  put it, which can be a few planes off, so each channel is also scored against the sharpest plane of the
  *other* channel of the same field: a focus reference that does not come from the images being scored.
Both patterns depend on how the archive names its files: check a few names first and adjust.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, Union

import numpy as np
from scipy.stats import spearmanr

from microqc import run_qc
from microqc.io import find_images


def evaluate_focus(df, z_focus: Union[int, Dict[str, int]], min_z: int = 5) -> Dict[str, np.ndarray]:
    """Compute per-field Spearman correlation of ``|z - z_focus|`` with ``blur_z`` and ``blur_score``.

    ``z_focus`` is one plane for every field, or a dict of field -> plane (fields not in it are skipped).
    """
    work = df.copy()
    focus = work["group"].map(z_focus) if isinstance(z_focus, dict) else z_focus
    work["defocus"] = (work["z"] - focus).abs()
    work = work.dropna(subset=["defocus"])
    rhos_z = []
    rhos_score = []
    for name, g in work.groupby("group"):
        g = g.dropna(subset=["blur_z", "blur_score"])
        if name == "unmatched" or g["z"].nunique() < min_z or g["blur_z"].nunique() < 2:
            continue
        rhos_z.append(float(spearmanr(g["defocus"], g["blur_z"]).statistic))
        if g["blur_score"].nunique() >= 2:
            rhos_score.append(float(spearmanr(g["defocus"], g["blur_score"]).statistic))
    return {"blur_z": np.asarray(rhos_z, dtype=float), "blur_score": np.asarray(rhos_score, dtype=float)}


def companion_focus(df, channel_regex: str) -> Dict[str, int]:
    """For each field, the sharpest plane (largest ``blur_z``) of another channel of the same field."""
    scored = df.dropna(subset=["blur_z"])
    best = scored.loc[scored.groupby("group")["blur_z"].idxmax()].set_index("group")["z"]
    out = {}
    for name in best.index:
        site = re.sub(channel_regex, "", name)
        others = [z for g, z in best.items() if g != name and re.sub(channel_regex, "", g) == site]
        if others:
            out[name] = int(others[0])
    return out


def _report(label: str, res: Dict[str, np.ndarray]) -> None:
    rhos_z = res["blur_z"]
    print(f"{label}: {len(rhos_z)} fields, median Spearman(defocus, blur_z) = {np.median(rhos_z):.3f}")
    print(f"  fields with rho < -0.8: {(rhos_z < -0.8).mean():.0%}   (closer to -1 is better)")
    if len(res["blur_score"]) > 0:
        print(f"  median Spearman(defocus, blur_score) = {np.median(res['blur_score']):.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--z-regex", default=r"z_?(\d+)")
    ap.add_argument("--z-focus", type=int, required=True, help="z index of best focus")
    ap.add_argument("--field-regex", required=True)
    ap.add_argument("--channel-regex", help="part of the field text that names the channel, e.g. (_w\\d)")
    ap.add_argument("--min-z", type=int, default=5, help="skip fields with fewer z-levels (default 5)")
    ap.add_argument("-j", "--workers", type=int, default=None)
    args = ap.parse_args(argv)

    paths = find_images([args.root])
    zs = {}
    for p in paths:
        m = re.search(args.z_regex, str(p))
        if m:
            zs[str(p)] = int(m.group(1))
    if not zs:
        print("no z index found; adjust --z-regex", file=sys.stderr)
        return 2

    df = run_qc([Path(p) for p in zs], group_by=args.field_regex, workers=args.workers, thumbnails=False)
    df["z"] = df["path"].map(zs)
    failed = df[df["error"].notna()]
    if len(failed):
        print(f"{len(failed)} of {len(df)} images could not be read, e.g. {failed['error'].iloc[0]}", file=sys.stderr)
    res = evaluate_focus(df, z_focus=args.z_focus, min_z=args.min_z)
    if len(res["blur_z"]) == 0:
        print("no field had enough z-levels to evaluate", file=sys.stderr)
        return 2
    if not args.channel_regex:
        _report(f"focus at z = {args.z_focus}", res)
        return 0
    companion = companion_focus(df, args.channel_regex)
    channel = df["group"].str.extract(args.channel_regex, expand=False)
    for ch, part in df.groupby(channel):
        print(f"\nchannel {ch}")
        _report(f"focus at z = {args.z_focus}", evaluate_focus(part, args.z_focus, args.min_z))
        planes = {k: v for k, v in companion.items() if k in set(part["group"])}
        if planes:
            print(f"sharpest plane in the other channel: median z = {np.median(list(planes.values())):.0f}, "
                  f"range {min(planes.values())}-{max(planes.values())}")
            _report("focus from the other channel", evaluate_focus(part, planes, args.min_z))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
