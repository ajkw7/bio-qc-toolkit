"""Audit many recordings at once and return one summary table."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .audit import ARTEFACT_KINDS, audit_long
from .detectors import Config
from .io import load_csv, load_physionet

SUMMARY_COLS = ["name", "verdict", "duration_s", "fs", "usable_fraction", "analysable_fraction",
                "longest_clean_s", "dropout", "clipping", "motion", "drift", "slow_drift", "error", "warnings"]


def summarise(name: str, res) -> dict:
    s = res.summary
    row = dict(name=name, verdict=s["verdict"], duration_s=s["duration_s"], fs=s["fs"],
               usable_fraction=s["usable_fraction"], analysable_fraction=s["analysable_fraction"],
               longest_clean_s=s["longest_clean_s"], slow_drift=bool(s["drift_trend"].get("flagged")), error="",
               warnings="; ".join(s.get("warnings", [])))
    row.update({k: s["artefact_fraction"][k] for k in ARTEFACT_KINDS})
    return row


def _error_row(name, exc) -> dict:
    row = {c: None for c in SUMMARY_COLS}
    row.update(name=name, verdict="ERROR", error=f"{type(exc).__name__}: {exc}"[:200], warnings="")
    return row


def _one(args):
    name, x, fs, kind, cfg, chunk_s = args
    try:
        return summarise(name, audit_long(x, fs, kind, cfg, chunk_s=chunk_s))
    except Exception as exc:  # one bad file must not stop the batch
        return _error_row(name, exc)


def _finish(rows) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=SUMMARY_COLS)
    df = pd.DataFrame(rows, columns=SUMMARY_COLS)
    order = {"FAIL": 0, "REVIEW": 1, "ERROR": 2, "PASS": 3}
    return df.sort_values(["verdict", "usable_fraction"], key=lambda s: s.map(order) if s.name == "verdict" else s,
                          ignore_index=True)


def audit_many(items, kind: str, cfg: Config | None = None, n_jobs: int = 1, chunk_s: float = 1800.0) -> pd.DataFrame:
    """``items`` is an iterable of ``(name, x, fs)``. Returns one row per recording."""
    cfg = cfg or Config()
    tasks = [(n, x, fs, kind, cfg, chunk_s) for n, x, fs in items]
    if n_jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            rows = list(ex.map(_one, tasks))
    else:
        rows = [_one(t) for t in tasks]
    return _finish(rows)


def _file_task(args):
    path, kind, cfg, fs, column, time_col, time_unit, chunk_s, accel_cols, accel_fs = args
    name = Path(path).name
    try:
        rec = load_csv(path, column, fs, time_col, time_unit, accel_cols, accel_fs)
        return summarise(name, audit_long(rec.x, rec.fs, kind, cfg, chunk_s=chunk_s,
                                          accel=rec.accel, accel_fs=rec.accel_fs))
    except Exception as exc:
        return _error_row(name, exc)


def audit_folder(folder, kind: str, fs: float | None = None, pattern: str = "*.csv", column: str | None = None,
                 time_col: str | None = None, time_unit: str = "s", cfg: Config | None = None,
                 n_jobs: int = 1, chunk_s: float = 1800.0, accel_cols: list[str] | None = None,
                 accel_fs: float | None = None) -> pd.DataFrame:
    """Audit every CSV in ``folder`` matching ``pattern``."""
    cfg = cfg or Config()
    files = sorted(Path(folder).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} in {folder}")
    tasks = [(f, kind, cfg, fs, column, time_col, time_unit, chunk_s, accel_cols, accel_fs) for f in files]
    if n_jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            rows = list(ex.map(_file_task, tasks))
    else:
        rows = [_file_task(t) for t in tasks]
    return _finish(rows)


def audit_physionet(pn_dir: str, records, kind: str, channel: str | None = None, duration_s: float | None = 300,
                    start_s: float = 0.0, cfg: Config | None = None, progress=None, n_jobs: int = 1) -> pd.DataFrame:
    """Audit several records of a PhysioNet database (``records='all'`` lists the whole database)."""
    cfg = cfg or Config()
    if records == "all":
        import wfdb
        records = wfdb.get_record_list(pn_dir)
    records = list(records)

    def _run_one(rec_name):
        name = f"{pn_dir}/{rec_name}"
        try:
            rec = load_physionet(rec_name, pn_dir, channel, start_s, duration_s)
            return name, summarise(name, audit_long(rec.x, rec.fs, kind, cfg))
        except Exception as exc:
            return name, _error_row(name, exc)

    rows = []
    if n_jobs > 1 and len(records) > 1:
        with ThreadPoolExecutor(max_workers=n_jobs) as ex:
            futs = [ex.submit(_run_one, rec_name) for rec_name in records]
            for i, fut in enumerate(as_completed(futs)):
                name, row = fut.result()
                rows.append(row)
                if progress:
                    progress((i + 1) / len(records), name)
    else:
        for i, rec_name in enumerate(records):
            name, row = _run_one(rec_name)
            rows.append(row)
            if progress:
                progress((i + 1) / len(records), name)
    return _finish(rows)
