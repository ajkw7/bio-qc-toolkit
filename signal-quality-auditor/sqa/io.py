"""Loaders: PhysioNet (via wfdb), generic CSV, and timestamp regularisation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Curated open PhysioNet databases that contain ECG / PPG. Record names follow the PhysioNet
# listings; availability depends on network access to physionet.org (not tested end-to-end).
PHYSIONET_PRESETS = {
    "MIT-BIH Noise Stress Test (ECG, 360 Hz)": dict(
        pn_dir="nstdb", kind="ecg",
        records=["118e24", "118e18", "118e12", "118e06", "118e00", "118e_6",
                 "119e24", "119e18", "119e12", "119e06", "119e00", "119e_6", "em", "ma", "bw"],
        channel=None,
        note="Clean ECG (118/119) mixed with real electrode-motion / muscle / baseline noise at "
             "set SNRs; 'em', 'ma', 'bw' are the pure noise records. Good for checking detectors.",
    ),
    "BIDMC PPG and Respiration (PPG, 125 Hz)": dict(
        pn_dir="bidmc", kind="ppg",
        records=[f"bidmc{i:02d}" for i in range(1, 54)],
        channel="PLETH",
        note="8-minute ICU recordings, fingertip PPG with some real artefacts.",
    ),
    "MIT-BIH Arrhythmia (ECG, 360 Hz)": dict(
        pn_dir="mitdb", kind="ecg",
        records=["100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "111", "112"],
        channel="MLII",
        note="Standard ambulatory ECG; mostly clean with occasional noise and many arrhythmias.",
    ),
}


@dataclass
class Recording:
    x: np.ndarray
    fs: float
    name: str
    channel: str
    units: str = ""
    t: np.ndarray | None = None
    accel: np.ndarray | None = None        # (n, k) accelerometer, if loaded
    accel_fs: float | None = None


def load_physionet(record: str, pn_dir: str, channel: str | None = None,
                   start_s: float = 0.0, duration_s: float | None = None,
                   accel_channels: list[str] | None = None) -> Recording:
    """Download one channel of a PhysioNet record (needs network access to physionet.org).

    ``channel`` and ``accel_channels`` are matched as case-insensitive substrings of the signal
    names (e.g. ``accel_channels=["acc"]`` for a database that stores accelerometer axes).
    """
    import wfdb

    if start_s < 0:
        raise ValueError(f"start_s must be non-negative, got {start_s}")
    hdr = wfdb.rdheader(record, pn_dir=pn_dir)
    fs = float(hdr.fs)
    sampfrom = int(round(start_s * fs))
    sig_len = getattr(hdr, "sig_len", None)
    if sig_len is not None and sampfrom >= sig_len:
        raise ValueError(f"start_s={start_s} ({sampfrom} samples) exceeds record length ({sig_len} samples)")
    sampto = None if duration_s is None else sampfrom + int(round(duration_s * fs))
    if sig_len is not None and sampto is not None:
        sampto = min(sampto, int(sig_len))
    rec = wfdb.rdrecord(record, pn_dir=pn_dir, sampfrom=sampfrom, sampto=sampto)
    names = list(rec.sig_name)
    if channel:
        hits = [i for i, nm in enumerate(names) if channel.lower() in nm.lower()]
        if not hits:
            raise ValueError(f"channel {channel!r} not found; available: {names}")
        idx = hits[0]
    else:
        idx = 0
    acc = None
    if accel_channels:
        cols = [i for i, nm in enumerate(names) if i != idx and any(a.lower() in nm.lower() for a in accel_channels)]
        if cols:
            acc = np.asarray(rec.p_signal[:, cols], float)
    units = rec.units[idx] if rec.units else ""
    return Recording(np.asarray(rec.p_signal[:, idx], float), fs, f"{pn_dir}/{record}", names[idx], units,
                     accel=acc, accel_fs=fs if acc is not None else None)


def regularise(t: np.ndarray, x: np.ndarray, fs: float | None = None, max_samples: int = 50_000_000):
    """Place irregular samples on a uniform grid; missing slots become NaN.

    Timestamp gaps therefore show up as dropouts instead of silently compressing time.
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    if len(t) != len(x):
        raise ValueError(f"t and x must have the same length ({len(t)} != {len(x)})")
    if len(t) == 0:
        raise ValueError("cannot regularise an empty recording")
    if not np.all(np.isfinite(t)):
        raise ValueError("timestamps must be finite")
    if len(t) == 1:
        if fs is None or fs <= 0:
            raise ValueError("need at least 2 timestamps or a positive fs")
        return x.copy(), float(fs)
    order = np.argsort(t, kind="mergesort")
    t, x = t[order], x[order]
    if fs is None:
        dt = np.diff(t)
        pos_dt = dt[dt > 0]
        if pos_dt.size == 0:
            raise ValueError("timestamps must contain positive intervals")
        fs = 1.0 / np.median(pos_dt)
    if fs <= 0:
        raise ValueError(f"sampling rate fs must be positive, got {fs}")
    idx = np.rint((t - t[0]) * fs).astype(np.int64)
    n_out = int(idx[-1]) + 1
    if n_out <= 0 or n_out > max_samples:
        raise ValueError(f"regularised grid length {n_out} exceeds limit ({max_samples}); check timestamps/units")
    out = np.full(n_out, np.nan)
    fin = np.isfinite(x)
    if fin.any():
        fi = idx[fin]
        fx = x[fin]
        if len(np.unique(fi)) == len(fi):
            out[fi] = fx
        else:
            counts = np.bincount(fi, minlength=n_out)
            sums = np.bincount(fi, weights=fx, minlength=n_out)
            hit = counts > 0
            out[hit] = sums[hit] / counts[hit]
    return out, float(fs)


def load_csv(src, column: str | None = None, fs: float | None = None, time_col: str | None = None,
             time_unit: str = "s", accel_cols: list[str] | None = None,
             accel_fs: float | None = None) -> Recording:
    """Load one channel (and optional accelerometer columns) from a CSV.

    Give ``fs`` for evenly sampled data or ``time_col`` for timestamps (gaps become NaN).
    Accelerometer columns share the signal's timing unless ``accel_fs`` says otherwise.
    """
    df = pd.read_csv(src)
    skip = {time_col, *(accel_cols or [])}
    if column is None:
        cands = [c for c in df.select_dtypes("number").columns if c not in skip]
        if not cands:
            raise ValueError("no numeric column found")
        column = cands[0]
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float)  # noqa: E731
    x = num(column)
    acc = None
    if time_col:
        raw_t = df[time_col]
        num_t = pd.to_numeric(raw_t, errors="coerce")
        non_null = int(raw_t.notna().sum())
        if non_null > 0 and num_t.notna().sum() >= 0.5 * non_null:
            if time_unit not in ("s", "ms", "us"):
                raise ValueError(f"time_unit must be 's', 'ms', or 'us', got {time_unit!r}")
            scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6}[time_unit]
            t = num_t.to_numpy(float) * scale
        else:
            dt = pd.to_datetime(raw_t, errors="coerce", format="ISO8601")
            if dt.notna().sum() < 0.5 * non_null:
                dt = pd.to_datetime(raw_t, errors="coerce", format="mixed")
            valid = dt.dropna()
            if valid.empty:
                raise ValueError(f"could not parse timestamp column {time_col!r}")
            t = (dt - valid.iloc[0]).dt.total_seconds().to_numpy(float)
        keep = np.isfinite(t)
        x, fs = regularise(t[keep], x[keep], fs)
        if accel_cols:
            cols = [regularise(t[keep], num(c)[keep], fs)[0] for c in accel_cols]
            m = min(len(c) for c in cols)
            acc = np.column_stack([c[:m] for c in cols])
            accel_fs = fs
    elif fs is None:
        raise ValueError("provide fs (Hz) or a time column")
    else:
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"sampling rate fs must be positive, got {fs}")
        if accel_cols:
            acc = np.column_stack([num(c) for c in accel_cols])
            accel_fs = accel_fs or fs
    return Recording(x, float(fs), str(src), column, accel=acc, accel_fs=accel_fs if acc is not None else None)
