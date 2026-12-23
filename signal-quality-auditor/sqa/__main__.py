"""CLI.

  python -m sqa audit FILE.csv --fs 250 --kind ecg [--config cfg.json] [--out report.json]
  python -m sqa physionet DB RECORD --kind ecg [--seconds 300]
  python -m sqa batch FOLDER --kind ppg --fs 125 [--jobs 4] [--out summary.csv]
  python -m sqa batch-physionet DB --kind ppg --records bidmc01,bidmc02 | --records all
  python -m sqa tune --synthetic --kind ecg --out tuned.json
  python -m sqa validate [--selftest]          (see sqa/validate.py)
  python -m sqa gui-bridge                     (JSON-lines server for the desktop app in gui/)
"""
import argparse
import json
import sys

from . import Config, audit_long, load_csv, load_physionet
from .batch import audit_folder, audit_physionet


def _cfg(path):
    return Config.load(path) if path else Config()


def _print_summary(name, s):
    print(f"{name} {s['duration_s']:.0f}s @ {s['fs']:g} Hz -> {s['verdict']}  "
          f"usable {s['usable_fraction']:.1%}, longest clean {s['longest_clean_s']:.0f}s")
    for k, v in s["artefact_fraction"].items():
        print(f"  {k:9s} {v:6.1%}  ({s['n_segments'][k]} segments)")
    if s["drift_trend"].get("flagged"):
        print("  slow drift:", ", ".join(s["drift_trend"]["reasons"]))
    if "accelerometer" in s:
        a = s["accelerometer"]
        print(f"  accelerometer active {a['active_fraction']:.1%}")
    for w in s.get("warnings", []):
        print(f"  WARNING: {w}")


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "validate":
        from .validate import main as vmain
        return vmain(argv[1:])
    if argv and argv[0] == "gui-bridge":
        from .gui_bridge import serve
        return serve()

    ap = argparse.ArgumentParser(prog="sqa")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="audit a CSV file")
    a.add_argument("file"); a.add_argument("--column"); a.add_argument("--fs", type=float)
    a.add_argument("--time-col"); a.add_argument("--time-unit", default="s", choices=["s", "ms", "us"])
    a.add_argument("--accel-cols", nargs="+", help="accelerometer column(s)")
    a.add_argument("--accel-fs", type=float)

    p = sub.add_parser("physionet", help="audit a PhysioNet record")
    p.add_argument("pn_dir"); p.add_argument("record"); p.add_argument("--channel")
    p.add_argument("--seconds", type=float, default=300)

    b = sub.add_parser("batch", help="audit every CSV in a folder")
    b.add_argument("folder"); b.add_argument("--pattern", default="*.csv"); b.add_argument("--fs", type=float)
    b.add_argument("--column"); b.add_argument("--time-col")
    b.add_argument("--time-unit", default="s", choices=["s", "ms", "us"])
    b.add_argument("--accel-cols", nargs="+", help="accelerometer column(s)")
    b.add_argument("--accel-fs", type=float)
    b.add_argument("--jobs", type=int, default=1)

    bp = sub.add_parser("batch-physionet", help="audit several PhysioNet records")
    bp.add_argument("pn_dir"); bp.add_argument("--records", required=True, help="comma list or 'all'")
    bp.add_argument("--channel"); bp.add_argument("--seconds", type=float, default=300)

    for q in (a, p, b, bp):
        q.add_argument("--chunk-s", type=float, default=1800.0, help="chunk size (s) for long recordings")

    t = sub.add_parser("tune", help="tune thresholds on labelled cases")
    t.add_argument("--synthetic", action="store_true", help="use synthetic cases with known artefacts")
    t.add_argument("--seeds", type=int, default=4)

    for q in (a, p, b, bp, t):
        q.add_argument("--kind", choices=["ecg", "ppg"], required=True)
        q.add_argument("--config", help="thresholds JSON (from Config.save / tune)")
        q.add_argument("--preset", action="store_true", help="use kind-specific default thresholds")
        q.add_argument("--out", help="write the report / summary / tuned config here")
    args = ap.parse_args(argv)
    cfg = _cfg(args.config) if args.config else (Config.for_kind(args.kind) if args.preset else Config())

    if args.cmd in ("audit", "physionet"):
        if args.cmd == "audit":
            rec = load_csv(args.file, args.column, args.fs, args.time_col, args.time_unit, args.accel_cols, args.accel_fs)
        else:
            rec = load_physionet(args.record, args.pn_dir, args.channel, 0.0, args.seconds)
        res = audit_long(rec.x, rec.fs, args.kind, cfg, chunk_s=args.chunk_s, accel=rec.accel, accel_fs=rec.accel_fs)
        _print_summary(f"{rec.name} [{rec.channel}]", res.summary)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(res.to_dict(), fh, indent=2, default=float)
        return 0 if res.summary["verdict"] != "FAIL" else 2

    if args.cmd in ("batch", "batch-physionet"):
        if args.cmd == "batch":
            df = audit_folder(args.folder, args.kind, args.fs, args.pattern, args.column, args.time_col,
                              args.time_unit, cfg, args.jobs, chunk_s=args.chunk_s,
                              accel_cols=args.accel_cols, accel_fs=args.accel_fs)
        else:
            recs = "all" if args.records == "all" else args.records.split(",")
            df = audit_physionet(args.pn_dir, recs, args.kind, args.channel, args.seconds, 0.0, cfg)
        print(df.round(3).to_string(index=False))
        print("\n" + "  ".join(f"{v}: {n}" for v, n in df["verdict"].value_counts().items()))
        if args.out:
            df.to_csv(args.out, index=False)
        return 2 if df["verdict"].isin(["FAIL", "ERROR"]).any() else 0

    if args.cmd == "tune":
        from .tune import synthetic_cases, tune
        if not args.synthetic:
            ap.error("only --synthetic is available from the CLI; use sqa.tune.tune() or "
                     "`python -m sqa validate --tune` for real recordings")
        best, table = tune(synthetic_cases(args.kind, seeds=range(1, args.seeds + 1)), base=cfg, kind=args.kind)
        print(table.round(3).to_string(index=False))
        if args.out:
            best.save(args.out)
            print("saved", args.out)
        return 0


if __name__ == "__main__":
    sys.exit(main())
