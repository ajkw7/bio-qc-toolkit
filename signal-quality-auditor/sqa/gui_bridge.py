"""JSON-lines bridge between the Rust/Iced desktop app (``gui/``) and ``sqa``.

The app starts ``python -m sqa gui-bridge`` once and keeps it running. The
loaded recording and the last audit result stay in this process, so only
what the UI draws crosses the pipe (decimated traces, tables, summaries).

Request (one JSON object per line on stdin)::

    {"id": 1, "op": "audit", "args": {"config": {...}}}

Response (one line on stdout)::

    {"id": 1, "ok": true, "result": {...}}  |  {"id": 1, "ok": false, "error": "..."}
"""
from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import (
    PHYSIONET_PRESETS,
    Config,
    audit_long,
    clean_signal,
    inject_artefacts,
    load_csv,
    load_physionet,
    synth_accel,
)
from .batch import audit_many, audit_physionet

KINDS = ("dropout", "clipping", "motion", "drift")
MAX_TRACE_POINTS = 4000
MAX_BIN_POINTS = 4000


@dataclass
class Session:
    x: np.ndarray | None = None
    fs: float = 0.0
    kind: str = "ecg"
    label: str = ""
    accel: np.ndarray | None = None
    accel_fs: float | None = None
    events: pd.DataFrame | None = None
    config: Config = field(default_factory=Config)
    result: Any = None
    batch: pd.DataFrame | None = None


SESSION = Session()


# --- helpers -----------------------------------------------------------------------


def _records(df: pd.DataFrame, drop=("start_idx", "end_idx")) -> list[dict[str, Any]]:
    return df.drop(columns=[c for c in drop if c in df.columns]).to_dict(orient="records")


def _config(args: dict[str, Any]) -> Config:
    raw = args.get("config")
    return Config.from_dict(raw) if raw else Config()


def _require_recording() -> None:
    if SESSION.x is None:
        raise ValueError("load a recording first")


def _require_result():
    if SESSION.result is None:
        raise ValueError("run the audit first")
    return SESSION.result


def _set_recording(x, fs, kind, label, accel=None, accel_fs=None, events=None) -> dict[str, Any]:
    SESSION.x = np.asarray(x, dtype=float)
    SESSION.fs = float(fs)
    SESSION.kind = kind
    SESSION.label = label
    SESSION.accel = accel
    SESSION.accel_fs = accel_fs
    SESSION.events = events
    SESSION.result = None
    return {
        "label": label,
        "fs": SESSION.fs,
        "kind": kind,
        "samples": int(SESSION.x.size),
        "duration_s": SESSION.x.size / SESSION.fs,
        "has_accel": accel is not None,
        "has_ground_truth": events is not None and len(events) > 0,
    }


def decimate(t: np.ndarray, x: np.ndarray, max_points: int = MAX_TRACE_POINTS) -> tuple[list[float], list[float]]:
    """Min/max decimation: keeps spikes and clipping visible when plotting
    more samples than pixels."""
    n = len(x)
    if n <= max_points:
        return t.tolist(), x.tolist()
    buckets = max_points // 2
    edges = np.linspace(0, n, buckets + 1).astype(int)
    out_t: list[float] = []
    out_x: list[float] = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        chunk = x[a:b]
        if np.all(np.isnan(chunk)):
            continue
        lo, hi = int(np.nanargmin(chunk)), int(np.nanargmax(chunk))
        for i in sorted((lo, hi)):
            out_t.append(float(t[a + i]))
            out_x.append(float(chunk[i]))
    return out_t, out_x


# --- handlers ------------------------------------------------------------------------


def op_init(_args):
    return {
        "presets": {
            name: {k: v for k, v in preset.items()} for name, preset in PHYSIONET_PRESETS.items()
        },
        "config": Config().to_dict(),
    }


def op_csv_columns(args):
    return {"columns": pd.read_csv(args["path"], nrows=5).columns.tolist()}


def op_load_synthetic(args):
    kind, fs, duration, seed = str(args["kind"]), float(args["fs"]), float(args["duration"]), int(args["seed"])
    _, x = clean_signal(kind, duration, fs, seed=seed, arrhythmia=bool(args["arrhythmia"]))
    xa, truth = inject_artefacts(
        x, fs, kind, int(args["n_drop"]), int(args["n_clip"]), int(args["n_motion"]), bool(args["drift"]), seed=seed + 1
    )
    accel = synth_accel(truth["motion"], fs, 50.0, seed=seed) if args["accel"] else None
    return _set_recording(
        xa, fs, kind, f"Synthetic {kind.upper()} ({fs:g} Hz, seed {seed})",
        accel=accel, accel_fs=50.0 if accel is not None else None, events=truth["events"],
    )


def op_load_physionet(args):
    accel_ch = [a.strip() for a in str(args.get("accel", "")).split(",") if a.strip()]
    r = load_physionet(
        str(args["record"]), str(args["pn_dir"]), args.get("channel") or None,
        float(args["start_s"]), float(args["duration_s"]), accel_ch or None,
    )
    return _set_recording(r.x, r.fs, str(args["kind"]), f"{r.name} [{r.channel}]", r.accel, r.accel_fs)


def op_load_csv(args):
    path = str(args["path"])
    accel_cols = list(args.get("accel_cols") or []) or None
    if args.get("time_col"):
        r = load_csv(path, args["column"], None, args["time_col"], args.get("unit", "s"), accel_cols=accel_cols)
    else:
        r = load_csv(path, args["column"], float(args["fs"]), accel_cols=accel_cols)
    return _set_recording(r.x, r.fs, str(args["kind"]), f"{Path(path).name} [{args['column']}]", r.accel, r.accel_fs)


def op_audit(args):
    _require_recording()
    cfg = _config(args)
    res = audit_long(SESSION.x, SESSION.fs, SESSION.kind, cfg, accel=SESSION.accel, accel_fs=SESSION.accel_fs)
    SESSION.config = cfg
    SESSION.result = res
    w = res.windows
    bins = res.bins.dropna(subset=["amp"]) if not res.bins.empty else res.bins
    if len(bins) > MAX_BIN_POINTS:
        bins = bins.iloc[:: int(np.ceil(len(bins) / MAX_BIN_POINTS))]
    eff_hf = cfg.max_hf_ratio if cfg.max_hf_ratio is not None else (0.25 if SESSION.kind == "ecg" else 0.15)
    ground_truth = []
    if SESSION.events is not None:
        for e in SESSION.events.itertuples():
            a, b = int(e.start_s * SESSION.fs), int(e.end_s * SESSION.fs)
            ground_truth.append({
                "injected": e.kind, "detail": e.detail, "start_s": round(e.start_s, 1), "end_s": round(e.end_s, 1),
                "flagged_as_same_kind": float(res.masks[e.kind][a:b].mean()) if b > a else 0.0,
                "excluded_from_usable": float((~res.usable_mask[a:b]).mean()) if b > a else 0.0,
            })
        ground_truth.sort(key=lambda r: r["start_s"])
    return {
        "label": SESSION.label,
        "summary": res.summary,
        "segments": _records(res.segments),
        "clean": _records(res.clean),
        "windows": {col: w[col].tolist() for col in ("t", "beat_corr", "periodicity", "amp_z", "hf_ratio")} if not w.empty else None,
        "thresholds": {
            "beat_corr": cfg.min_beat_corr, "periodicity": cfg.min_periodicity,
            "amp_z": cfg.amp_z_high, "amp_z_low": cfg.amp_z_low, "hf_ratio": eff_hf,
        },
        "bins": {col: bins[col].tolist() for col in ("t", "baseline", "amp")} if not bins.empty else None,
        "ground_truth": ground_truth,
        "masked_export": "ok" if res.n <= 3_000_000 else "too_long",
    }


def op_trace(args):
    _require_recording()
    res = _require_result()
    start, win = float(args["start"]), float(args["window"])
    i0, i1 = max(0, int(start * SESSION.fs)), min(res.n, int((start + win) * SESSION.fs))
    t = np.arange(i0, i1) / SESSION.fs
    tt, xx = decimate(t, SESSION.x[i0:i1], int(args.get("max_points", MAX_TRACE_POINTS)))
    baseline = None
    if args.get("baseline") and not res.bins.empty:
        b = res.bins[(res.bins.t >= start) & (res.bins.t <= start + win)]
        baseline = {"t": b.t.tolist(), "y": b.baseline.tolist()}
    return {"t": tt, "x": xx, "baseline": baseline}


def op_epochs(args):
    res = _require_result()
    epochs = res.usable_windows(float(args["window_s"]), min_usable=float(args["min_usable"]))
    return {"ok": int(epochs["ok"].sum()), "total": len(epochs)}


def _masked_frame(res) -> pd.DataFrame:
    t = np.arange(res.n) / SESSION.fs
    return pd.DataFrame(dict(time_s=t, signal=SESSION.x, signal_masked=res.apply_mask(SESSION.x), usable=res.usable_mask))


def op_export(args):
    what, path = str(args["what"]), Path(str(args["path"]))
    if what == "thresholds":
        path.write_text(json.dumps(_config(args).to_dict(), indent=2), encoding="utf-8")
        return {"path": str(path.resolve())}
    if what == "batch":
        if SESSION.batch is None:
            raise ValueError("run a batch first")
        SESSION.batch.to_csv(path, index=False)
        return {"path": str(path.resolve())}
    res = _require_result()
    if what == "segments":
        res.segments.to_csv(path, index=False)
    elif what == "clean":
        res.clean.to_csv(path, index=False)
    elif what == "epochs":
        res.usable_windows(float(args["window_s"]), min_usable=float(args["min_usable"])).to_csv(path, index=False)
    elif what == "report":
        path.write_text(json.dumps(res.to_dict(), indent=2, default=float), encoding="utf-8")
    elif what == "masked":
        if res.n > 3_000_000:
            raise ValueError("record too long for a masked-signal CSV; use AuditResult.apply_mask in Python")
        _masked_frame(res).to_csv(path, index=False)
    else:
        raise ValueError(f"unknown export {what!r}")
    return {"path": str(path.resolve())}


def op_config_load(args):
    cfg = Config.from_dict(json.loads(Path(str(args["path"])).read_text(encoding="utf-8")))
    return {"config": cfg.to_dict()}


def _batch_result(df: pd.DataFrame) -> dict[str, Any]:
    SESSION.batch = df
    rows = json.loads(df.to_json(orient="records"))
    return {"rows": rows}


def op_batch_csv(args):
    cfg = _config(args)
    items, errors = [], []
    tcol = args.get("time_col") or None
    fs = None if tcol else float(args["fs"])
    for p in args["paths"]:
        name = Path(p).name
        try:
            r = load_csv(p, args.get("column") or None, fs, tcol, args.get("unit", "s"))
            items.append((name, r.x, r.fs))
        except Exception as exc:
            errors.append(dict(name=name, verdict="ERROR", error=str(exc)[:200]))
    df = audit_many(items, str(args["kind"]), cfg) if items else pd.DataFrame()
    if errors:
        df = pd.concat([df, pd.DataFrame(errors)], ignore_index=True)
    return _batch_result(df)


def op_batch_physionet(args):
    preset = PHYSIONET_PRESETS[str(args["preset"])]
    df = audit_physionet(
        preset["pn_dir"], list(args["records"]), preset["kind"], preset["channel"],
        float(args["duration_s"]), 0.0, _config(args),
    )
    return _batch_result(df)


HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "init": op_init,
    "csv_columns": op_csv_columns,
    "load_synthetic": op_load_synthetic,
    "load_physionet": op_load_physionet,
    "load_csv": op_load_csv,
    "audit": op_audit,
    "trace": op_trace,
    "epochs": op_epochs,
    "export": op_export,
    "config_load": op_config_load,
    "batch_csv": op_batch_csv,
    "batch_physionet": op_batch_physionet,
}


def handle(request: dict[str, Any]) -> dict[str, Any]:
    request_id = request.get("id")
    handler = HANDLERS.get(str(request.get("op")))
    if handler is None:
        return {"id": request_id, "ok": False, "error": f"unknown op {request.get('op')!r}"}
    try:
        return {"id": request_id, "ok": True, "result": handler(dict(request.get("args") or {}))}
    except Exception as exc:  # surfaced in the UI rather than killing the bridge
        return {"id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _plain(value: Any) -> Any:
    """numpy scalars -> Python, NaN/inf -> null (not valid JSON)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def respond(response: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(_plain(response), default=str, allow_nan=False) + "\n")
    sys.stdout.flush()


def serve() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            respond({"id": None, "ok": False, "error": f"invalid JSON request: {exc}"})
            continue
        if not isinstance(request, dict):
            respond({"id": None, "ok": False, "error": "request must be a JSON object"})
            continue
        respond(handle(request))
    return 0
