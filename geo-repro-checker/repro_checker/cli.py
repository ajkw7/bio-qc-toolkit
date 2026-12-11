"""Command line: repro-check run | inspect | demo."""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .errors import ReproError

EXIT = {"REPRODUCED": 0, "NO_CLAIMS": 0, "PARTIAL": 1, "NOT_REPRODUCED": 2}


def _run(args) -> int:
    from .pipeline import run_check
    from .report import VERDICT_TEXT, likely_explanation

    res = run_check(
        args.spec,
        out_dir=args.out,
        sensitivity=not args.no_sensitivity,
        grid=not args.no_grid,
        stability=not args.no_stability,
        llm=True if args.llm_extract else None,
        llm_model=getattr(args, "llm_model", None),
    )
    print(f"{res.dataset.accession}: {VERDICT_TEXT[res.verdict]}")
    print(f"  significant: {res.n_significant}   ambiguities: {len(res.log)}   report: {res.out_dir / 'report.md'}")
    for c in res.checks:
        print(f"  [{'ok' if c['passed'] else 'XX'}] {c['name']}: claimed {c['claimed']:g}, got {c['observed']:g} ({c['detail']})")
    for line in likely_explanation(res):
        print(f"  => {line}")
    top = res.log.ranked_frame().head(5)
    if len(top):
        print("  top ambiguities:")
        for _, r in top.iterrows():
            c = r["consequential"]
            flag = r["severity"] if pd.isna(c) else ("MATTERS" if c else "minor")
            print(f"    - [{flag}] {r['message']}")
    return EXIT[res.verdict]


def _inspect(args) -> int:
    from .ambiguity import NullLog
    from .geo_loader import load_geo
    from .groups import describe_samples
    from .spec import MethodsSpec

    ds = load_geo(MethodsSpec.load(args.spec), NullLog())
    print(f"{ds.accession}: {ds.title}\nplatform {ds.platform}; {ds.expr.shape[0]} probes x {ds.expr.shape[1]} samples\n")
    print(describe_samples(ds.meta).to_string(index=False))
    return 0


def _demo(args) -> int:
    from pathlib import Path

    from .synthetic import make_synthetic

    spec = make_synthetic(args.out)
    print(f"wrote synthetic GEO series and specs to {spec.parent}")
    worst = 0
    for name in ("spec.yaml", "spec_strict.yaml", "spec_paired.yaml"):
        print(f"\n=== {name}")
        sub = argparse.Namespace(**vars(args))
        sub.spec = str(Path(spec.parent) / name)
        sub.out = str(Path(spec.parent) / "report" / name.removesuffix(".yaml"))
        sub.no_sensitivity = sub.no_grid = sub.no_stability = False
        worst = max(worst, _run(sub))
    return worst


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="repro-check", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="recreate the headline figure and log ambiguities")
    r.add_argument("spec")
    r.add_argument("-o", "--out", default="repro_report")
    r.add_argument("--no-sensitivity", action="store_true")
    r.add_argument("--no-grid", action="store_true", help="skip the full-factorial search")
    r.add_argument("--no-stability", action="store_true", help="skip the leave-one-out analysis")
    r.add_argument("--llm-extract", action="store_true", help="also extract parameters from the methods text with an LLM (needs ANTHROPIC_API_KEY)")
    r.add_argument("--llm-model", default=None, help="Anthropic model ID for --llm-extract")
    r.set_defaults(fn=_run)
    i = sub.add_parser("inspect", help="list the sample metadata fields so you can write groups: in the spec")
    i.add_argument("spec")
    i.set_defaults(fn=_inspect)
    d = sub.add_parser("demo", help="generate a synthetic GEO series and check it")
    d.add_argument("-o", "--out", default="demo_out")
    d.add_argument("--llm-extract", action="store_true", default=False, help=argparse.SUPPRESS)
    d.set_defaults(fn=_demo)
    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except ReproError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
