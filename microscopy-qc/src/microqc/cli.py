"""Command-line interface: ``microqc IMAGES... -o results/``."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from . import __version__
from .flatfield import save_flatfields
from .io import STACK_MODES, MicroQCWarning
from .pipeline import run_qc
from .report import write_csv, write_html
from .scoring import ScoringConfig, fit_reference, load_reference, save_reference

SENSITIVITY = {"strict": 0.5, "normal": 1.0, "lenient": 3.0}


def _parse_channel(val: str) -> Union[int, str]:
    if val.strip().lower() == "all":
        return "all"
    try:
        ch = int(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"channel must be an integer or 'all', got {val!r}") from exc
    if ch < 0:
        raise argparse.ArgumentTypeError(f"channel must be >= 0, got {ch}")
    return ch


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="microqc",
        description="Score blur, uneven illumination and staining variation across microscopy images.",
    )
    p.add_argument("inputs", nargs="+", help="image files and/or folders (searched recursively)")
    p.add_argument("-o", "--out", default="microqc_out", help="output folder (default: microqc_out)")
    p.add_argument("-m", "--modality", choices=["fluorescence", "brightfield"], default="fluorescence",
                   help="fluorescence = bright objects on dark background; brightfield = dark on bright, RGB stains")
    p.add_argument("-g", "--group-by", default="all",
                   help='comparison groups: "all", "folder", or a regex on the file name, e.g. "(w[12])"')
    p.add_argument("-c", "--channel", type=_parse_channel, default=None,
                   help='channel index to use from multi-channel files (0-based), or "all"')
    p.add_argument("--stack", choices=STACK_MODES[1:], default="error",
                   help="how to collapse a multi-page z/time stack: max projection, middle plane or first plane "
                        "(default: refuse stacks)")
    p.add_argument("--well-regex", default=None,
                   help="regex with two groups (row letter, column) to read plate wells from file names")
    p.add_argument("-j", "--workers", type=int, default=None, help="parallel processes (default: up to 8)")
    p.add_argument("--thumbnails", choices=["all", "flagged", "none"], default="all",
                   help="which previews to embed in the HTML report (default: all)")
    p.add_argument("--no-thumbnails", action="store_true", help="omit previews from the HTML report")
    p.add_argument("--config", default=None, help="JSON/YAML ScoringConfig file")
    p.add_argument("--sensitivity", choices=list(SENSITIVITY), default=None,
                   help="strict catches small differences, lenient ignores them (default: normal)")
    p.add_argument("--flag-below", type=float, default=None, help="flag dimensions scoring below this (default 50)")
    p.add_argument("--blur-flag-below", type=float, default=None, help="override flag threshold for blur")
    p.add_argument("--illum-flag-below", type=float, default=None, help="override flag threshold for illumination")
    p.add_argument("--staining-flag-below", type=float, default=None, help="override flag threshold for staining")
    p.add_argument("--min-group-size", type=int, default=None,
                   help="groups smaller than this get illumination scores only (default 4)")
    p.add_argument("--flag-empty", action="store_true",
                   help="mark no_foreground (empty/blank) images as flagged=True")
    p.add_argument("--dark-offset", type=float, default=0.0,
                   help="camera dark offset (in raw pixel units) subtracted before illumination/flatfield")
    p.add_argument("--bit-depth", type=int, default=None,
                   help="effective sensor bit depth (e.g. 12 for 12-bit values in uint16 TIFFs)")
    p.add_argument("--save-flatfield", action="store_true",
                   help="also write one flat-field correction image per group (flatfield_<group>.tif)")
    p.add_argument("--save-reference", default=None,
                   help="save per-group median/MAD reference profile JSON for scoring future batches")
    p.add_argument("--reference", default=None,
                   help="score against a saved reference profile JSON instead of batch medians alone")
    p.add_argument("--fail-above", type=float, default=None,
                   help="exit with code 1 if fraction of flagged images exceeds this value (e.g. 0.2)")
    p.add_argument("--progress", action="store_true", help="print progress to stderr while processing")
    p.add_argument("--version", action="version", version=f"microqc {__version__}")
    return p


def _build_config(args: argparse.Namespace) -> ScoringConfig:
    cfg = ScoringConfig.from_file(args.config) if args.config else ScoringConfig()
    if args.flag_below is not None:
        cfg.flag_below = args.flag_below
    if args.blur_flag_below is not None:
        cfg.blur_flag_below = args.blur_flag_below
    if args.illum_flag_below is not None:
        cfg.illum_flag_below = args.illum_flag_below
    if args.staining_flag_below is not None:
        cfg.staining_flag_below = args.staining_flag_below
    if args.min_group_size is not None:
        cfg.min_group_size = args.min_group_size
    if args.sensitivity is not None:
        cfg.floor_mult = SENSITIVITY[args.sensitivity]
    if args.flag_empty:
        cfg.flag_empty = True
    return cfg


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("always", MicroQCWarning)
        show = warnings.showwarning

        def show_plain(message, category, *rest, **kw):
            if issubclass(category, MicroQCWarning):
                print(f"microqc: warning: {message}", file=sys.stderr)
            else:
                show(message, category, *rest, **kw)

        warnings.showwarning = show_plain
        return _run(args)


def _run(args: argparse.Namespace) -> int:
    try:
        cfg = _build_config(args)
        ref = load_reference(args.reference) if args.reference else None
        thumb_mode = "none" if args.no_thumbnails else args.thumbnails
        ch_for_ff: Optional[int] = args.channel if isinstance(args.channel, int) else None
        df = run_qc(
            args.inputs,
            modality=args.modality,
            group_by=args.group_by,
            workers=args.workers,
            thumbnails=thumb_mode,
            config=cfg,
            channel=args.channel,
            stack=args.stack,
            well_regex=args.well_regex,
            dark_offset=args.dark_offset,
            bit_depth=args.bit_depth,
            reference=ref,
            progress=args.progress,
        )
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"microqc: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ff_previews = {}
    if args.save_flatfield:
        written = save_flatfields(
            df,
            out / "flatfields",
            args.modality,
            ch_for_ff,
            args.stack,
            dark_offset=args.dark_offset,
            bit_depth=args.bit_depth,
            previews_out=ff_previews,
        )
        print(f"wrote {len(written)} flat-field image(s) to {out / 'flatfields'}")

    write_csv(df, out / "qc_scores.csv")
    write_html(
        df,
        out / "qc_report.html",
        flag_below=cfg.flag_below,
        flatfield_previews=ff_previews or None,
    )

    meta = {
        "version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "modality": args.modality,
        "group_by": args.group_by,
        "channel": args.channel,
        "stack": args.stack,
        "dark_offset": args.dark_offset,
        "bit_depth": args.bit_depth,
        "reference": args.reference,
        "n_images": int(len(df)),
        "n_flagged": int(df["flagged"].sum()),
        "n_errors": int(df["error"].notna().sum()),
        "config": cfg.to_dict(),
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.save_reference:
        save_reference(fit_reference(df, cfg), args.save_reference)
        print(f"wrote reference profile to {args.save_reference}")

    n_err = int(df["error"].notna().sum())
    n_flag = int(df["flagged"].sum())
    print(f"{len(df)} images, {n_flag} flagged, {n_err} unreadable")
    for _, r in df[df["flagged"]].sort_values("overall_score", na_position="first").head(10).iterrows():
        sc = "  n/a" if pd.isna(r["overall_score"]) else f"{r['overall_score']:5.1f}"
        series = f" (series {int(r['series'])})" if "series" in df.columns else ""
        print(f"  {sc}  {Path(r['path']).name}{series}  [{r['flags']}]")
    if n_err:
        first = df[df["error"].notna()].iloc[0]
        print(f"  first error: {Path(first['path']).name}: {first['error']}")
    print(f"wrote {out / 'qc_scores.csv'} and {out / 'qc_report.html'}")

    if args.fail_above is not None and len(df) > 0 and (n_flag / len(df)) > args.fail_above:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
