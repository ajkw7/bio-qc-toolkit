#!/usr/bin/env python3
"""Check that blur metrics track known defocus, using a BBBC focus z-stack (e.g. BBBC006).

BBBC006 images the same fields at many z offsets, so defocus is known for every image:
distance from the best-focus plane. A good blur metric should fall monotonically with
that distance. This script groups images by field (well + site), scores each group, and
reports the Spearman correlation between |z - z_focus| and ``blur_z`` (continuous, no
one-sided 100-clipping plateau) as well as ``blur_score``, averaged over fields.

    python scripts/validate_focus.py data/BBBC006 --z-regex "z_?(\\d+)" --z-focus 16 \\
        --field-regex "(_[a-p]\\d{2}_s\\d_w1)"

* --z-regex is searched in the full path (folder or file name), first capture group = z index.
* --field-regex is matched on the file name; images sharing the captured text are one field.
Both patterns depend on how the archive names its files: check a few names first and adjust.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.stats import spearmanr

from microqc import run_qc
from microqc.io import find_images


def evaluate_focus(df, z_focus: int, min_z: int = 5) -> Dict[str, np.ndarray]:
    """Compute per-field Spearman correlation of ``|z - z_focus|`` with ``blur_z`` and ``blur_score``."""
    work = df.copy()
    work["defocus"] = (work["z"] - z_focus).abs()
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--z-regex", default=r"z_?(\d+)")
    ap.add_argument("--z-focus", type=int, required=True, help="z index of best focus")
    ap.add_argument("--field-regex", required=True)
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
    res = evaluate_focus(df, z_focus=args.z_focus, min_z=args.min_z)
    rhos_z = res["blur_z"]
    if len(rhos_z) == 0:
        print("no field had enough z-levels to evaluate", file=sys.stderr)
        return 2
    print(f"{len(rhos_z)} fields, median Spearman(|z - z_focus|, blur_z) = {np.median(rhos_z):.3f}")
    print(f"  fields with rho < -0.8: {(rhos_z < -0.8).mean():.0%}   (closer to -1 is better)")
    if len(res["blur_score"]) > 0:
        print(f"  median Spearman(|z - z_focus|, blur_score) = {np.median(res['blur_score']):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
