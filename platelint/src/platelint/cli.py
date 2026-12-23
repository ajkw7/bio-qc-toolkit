"""Command line interface: check | correct | simulate | suggest | demo | benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import pandas as pd

from . import __version__
from .checks import Thresholds
from .geometry import FORMATS
from .io import merge_layout, prepare, read_matrix, read_tidy, unreadable_wells
from .layout import export_worklist, optimise_layout, optimise_layouts, optimise_strips, parse_counts, parse_fixed, parse_wells, suggest_for_report
from .report import validate
from .simulate import LAYOUTS, SCENARIOS, Effects, design, simulate_plate

SIZE_CHOICES = sorted(FORMATS)

_THRESHOLD_HELP = {
    "alpha": "significance level of every check",
    "n_perm": "permutations per randomisation test",
    "min_wells": "usable wells needed for the spatial checks",
    "min_group": "wells a condition needs to contribute residuals",
    "edge_d_warn": "edge effect size, in noise SDs",
    "edge_d_fail": "edge effect size, in noise SDs",
    "drift_warn": "row or column drift across the plate, in noise SDs",
    "drift_fail": "row or column drift across the plate, in noise SDs",
    "eps2_warn": "Kruskal-Wallis epsilon^2 of the row/column and sub-grid checks",
    "eps2_fail": "Kruskal-Wallis epsilon^2 of the row/column and sub-grid checks",
    "moran_warn": "Moran's I of spatial clusters",
    "moran_fail": "Moran's I of spatial clusters",
    "hotspot_d_warn": "hot-spot offset, in noise SDs",
    "hotspot_d_fail": "hot-spot offset, in noise SDs",
    "hotspot_clip": "clip residuals at this many noise SDs before the hot-spot scan",
    "assoc_v_fail": "Cramer's V of condition vs position",
    "join_excess_warn": "extra fraction of same-condition neighbours vs chance",
    "join_excess_fail": "extra fraction of same-condition neighbours vs chance",
    "zprime_warn": "warn when control Z' is below this",
    "zprime_fail": "fail when control Z' is below this",
    "seed": "random seed of the permutation tests",
}


def _add_thresholds(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("check thresholds")
    for f in fields(Thresholds):
        g.add_argument(f"--{f.name.replace('_', '-')}", dest=f"th_{f.name}", type=type(f.default), default=f.default,
                       metavar="N", help=f"{_THRESHOLD_HELP[f.name]} (default: %(default)s)")


def _thresholds(args) -> Thresholds:
    th = Thresholds(**{f.name: getattr(args, f"th_{f.name}") for f in fields(Thresholds)})
    th.validate()
    return th



def _load(args) -> pd.DataFrame:
    path = Path(args.file)
    if args.matrix:
        df = read_matrix(path)
    else:
        df = read_tidy(path, value_col=args.value_col, well_col=args.well_col, plate_col=args.plate_col)
    if df.empty:
        raise ValueError(f"{path}: no wells found")
    if args.layout:
        df = merge_layout(df, args.layout, condition_cols=args.condition_cols.split(",") if args.condition_cols else None,
                          role_col=args.role_col, plate_col=args.layout_plate_col)
    if args.condition_col and args.condition_col in df.columns and args.condition_col != "condition":
        if "condition" in df.columns:
            df = df.drop(columns=["condition"])
        df = df.rename(columns={args.condition_col: "condition"})
    if args.role_col and args.role_col in df.columns and args.role_col != "role" and "role" not in df.columns:
        df = df.rename(columns={args.role_col: "role"})
    return df


def cmd_check(args) -> int:
    from .plots import compare_layouts, diagnostic_figure
    df = _load(args)
    rep = validate(df, size=args.size, thresholds=args.thresholds)
    print(rep.to_text())
    if args.out:
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(rep.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
        (out / "report.txt").write_text(rep.to_text(), encoding="utf-8")
        rep.summary_table().to_csv(out / "summary.csv", index=False)
        for p in rep.plates:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in p.plate_id)
            if p.n_measured:
                diagnostic_figure(p, str(out / f"{safe}_diagnostics.png"))
            if p.layout_request:
                new, _ = suggest_for_report(p)
                sug = new.drop(columns=["ring", "is_edge", "is_corner", "quadrant", "subgrid"]).copy()
                sug["row"], sug["col"] = sug["row"] + 1, sug["col"] + 1
                sug.to_csv(out / f"{safe}_suggested_layout.csv", index=False)
                compare_layouts(p.data, new, p.fmt, str(out / f"{safe}_layout_comparison.png"))
        print(f"\nWrote report, figures and suggested layouts to {out}/")
    return 0 if rep.verdict in ("pass", "skip") else 1


def cmd_correct(args) -> int:
    from .correct import correct_positional
    df = _load(args)
    fixed, infos = correct_positional(df, size=args.size, thresholds=args.thresholds, force=args.force)
    for i in infos:
        print(i.to_text())
    keep = [c for c in ("plate_id", "well", "row", "col", "condition", "role", "value_raw", "value", "correction") if c in fixed.columns]
    out = fixed[keep].copy()
    out["row"], out["col"] = out["row"] + 1, out["col"] + 1
    out.rename(columns={"value": "value_corrected"}).to_csv(args.out, index=False)
    print(f"wrote {len(out)} wells to {args.out} (value_raw kept; value_corrected is position-corrected)")
    unread = unreadable_wells(df)
    for pid, what in unread.items():
        print(f"warning: plate {pid!r}: wells left out because they hold text instead of a number: {what}", file=sys.stderr)
    no_data = [pid for pid, (d, _) in prepare(df, args.size).items() if d.empty]
    if no_data:
        print(f"error: no readable values on plate(s): {', '.join(no_data)}", file=sys.stderr)
    if no_data or any(i.refused for i in infos):
        return 2
    return 1 if unread else 0


def cmd_simulate(args) -> int:
    eff = SCENARIOS[args.scenario] if args.scenario else Effects()
    over = {k: getattr(args, k) for k in ("edge", "row_gradient", "col_gradient", "interleave", "hotspot", "cv")
            if getattr(args, k) is not None}
    eff = Effects(**{**eff.__dict__, **over})
    frames = [simulate_plate(args.size, args.layout_name, eff, seed=args.seed + i, plate_id=f"sim{i + 1}") for i in range(args.plates)]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} wells ({args.plates} plate(s)) to {args.out}")
    return 0


def cmd_suggest(args) -> int:
    from .geometry import PlateFormat
    from .plots import layout_figure
    counts = parse_counts(args.conditions) if args.conditions else design(args.size)
    if args.strip_steps is not None:
        layouts = [
            optimise_strips(counts, steps=args.strip_steps, size=args.size, axis=args.strip_axis,
                            buffer_edge=args.buffer_edge, seed=args.seed + k)
            for k in range(args.plates)
        ]
        cols = ["well", "row", "col", "condition", "role", "series", "step"]
    else:
        kw = dict(size=args.size, buffer_edge=args.buffer_edge,
                  fixed=parse_fixed(args.fixed) if args.fixed else None,
                  exclude=parse_wells(args.exclude) if args.exclude else None)
        layouts = optimise_layouts(counts, args.plates, seed=args.seed, **kw) if args.plates > 1 else \
            [optimise_layout(counts, seed=args.seed, **kw)]
        cols = ["well", "row", "col", "condition", "role"]
    out = Path(args.out)
    for k, lay in enumerate(layouts, start=1):
        path = out if len(layouts) == 1 else out.with_name(f"{out.stem}_plate{k}{out.suffix}")
        lay.assign(row=lay["row"] + 1, col=lay["col"] + 1)[cols].to_csv(path, index=False)
        print(f"wrote {args.size}-well layout to {path}")
        if args.worklist:
            wout = Path(args.worklist)
            wpath = wout if len(layouts) == 1 else wout.with_name(f"{wout.stem}_plate{k}{wout.suffix}")
            export_worklist(lay, path=wpath, fmt=args.worklist_format, plate_name=f"Plate{k}")
            print(f"wrote {args.worklist_format} worklist to {wpath}")
        if args.figure:
            fig = Path(args.figure)
            fpath = fig if len(layouts) == 1 else fig.with_name(f"{fig.stem}_plate{k}{fig.suffix}")
            layout_figure(lay, PlateFormat.from_size(args.size), str(fpath), title=f"Suggested layout (plate {k})" if len(layouts) > 1 else "Suggested layout")
    return 0


def cmd_demo(args) -> int:
    from .demo import run_demo
    run_demo(Path(args.out))
    return 0


def cmd_benchmark(args) -> int:
    from .benchmark import run_benchmark
    run_benchmark(Path(args.out), n=args.n, sizes=tuple(args.sizes), n_perm=args.n_perm)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="platelint", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="validate a plate-reader file")
    c.add_argument("file")
    c.add_argument("--matrix", action="store_true", help="file is a plate-reader matrix export (rows A.., columns 1..)")
    c.add_argument("--value-col", default="value")
    c.add_argument("--well-col")
    c.add_argument("--plate-col")
    c.add_argument("--layout", help="layout metadata csv/tsv/xlsx (row/col or well plus condition columns)")
    c.add_argument("--layout-plate-col", help="layout column with the plate id, for one layout per plate (default: plate_id or plate)")
    c.add_argument("--condition-cols", help="comma-separated layout columns joined into the condition label")
    c.add_argument("--condition-col", help="existing column holding the condition label")
    c.add_argument("--role-col", help="column holding sample/neg/pos/blank roles")
    c.add_argument("--size", type=int, choices=SIZE_CHOICES, help="plate size (default: inferred)")
    c.add_argument("--out", help="directory for report, figures, suggested layouts")
    _add_thresholds(c)
    c.set_defaults(func=cmd_check)

    r = sub.add_parser("correct", help="remove detected positional artefacts (refuses confounded layouts)")
    r.add_argument("file")
    r.add_argument("--matrix", action="store_true")
    r.add_argument("--value-col", default="value")
    r.add_argument("--well-col")
    r.add_argument("--plate-col")
    r.add_argument("--layout")
    r.add_argument("--layout-plate-col")
    r.add_argument("--condition-cols")
    r.add_argument("--condition-col")
    r.add_argument("--role-col")
    r.add_argument("--size", type=int, choices=SIZE_CHOICES)
    r.add_argument("--force", action="store_true", help="correct even if the layout is confounded (risky)")
    r.add_argument("--out", default="corrected.csv")
    _add_thresholds(r)
    r.set_defaults(func=cmd_correct)

    s = sub.add_parser("simulate", help="write simulated plate data to csv")
    s.add_argument("--size", type=int, default=96, choices=SIZE_CHOICES)
    s.add_argument("--layout-name", default="random", choices=LAYOUTS)
    s.add_argument("--scenario", choices=sorted(SCENARIOS))
    s.add_argument("--plates", type=int, default=1)
    s.add_argument("--seed", type=int, default=0)
    for k in ("edge", "row_gradient", "col_gradient", "interleave", "hotspot", "cv"):
        s.add_argument(f"--{k.replace('_', '-')}", dest=k, type=float)
    s.add_argument("--out", default="simulated.csv")
    s.set_defaults(func=cmd_simulate)

    g = sub.add_parser("suggest", help="generate a balanced randomised layout")
    g.add_argument("--size", type=int, default=96, choices=SIZE_CHOICES)
    g.add_argument("--conditions", help="e.g. 'DrugA:6,DrugB:6,NEG:8,POS:8' (default: demo design)")
    g.add_argument("--buffer-edge", action="store_true", help="leave the outer ring empty (BUFFER)")
    g.add_argument("--fixed", help="pin wells to conditions, e.g. 'A01:BLANK,H12:POS'")
    g.add_argument("--exclude", help="wells to leave empty, e.g. 'B03,H12'")
    g.add_argument("--strip-steps", type=int, help="generate contiguous dilution-series strips of this many wells")
    g.add_argument("--strip-axis", choices=["col", "row"], default="col", help="orientation for dilution-series strips")
    g.add_argument("--plates", type=int, default=1, help="write this many different layouts (one per plate)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="layout.csv")
    g.add_argument("--worklist", help="optional path to export a liquid-handler picklist CSV")
    g.add_argument("--worklist-format", choices=["generic", "opentrons", "echo"], default="generic")
    g.add_argument("--figure")
    g.set_defaults(func=cmd_suggest)

    d = sub.add_parser("demo", help="run all scenarios and the public datasets, write figures")
    d.add_argument("--out", default="examples/output")
    d.set_defaults(func=cmd_demo)

    b = sub.add_parser("benchmark", help="false-positive and detection rates on simulated plates")
    b.add_argument("--out", default="examples/output")
    b.add_argument("--n", type=int, default=40, help="plates per scenario/layout cell")
    b.add_argument("--sizes", type=int, nargs="+", default=[96, 384])
    b.add_argument("--n-perm", type=int, default=199)
    b.set_defaults(func=cmd_benchmark)

    args = p.parse_args(argv)
    if args.func in (cmd_check, cmd_correct):
        try:
            args.thresholds = _thresholds(args)
        except ValueError as exc:
            p.error(str(exc))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
