"""Loaders: PhysioNet (via wfdb), generic CSV, and timestamp regularisation."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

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
                   accel_channels: list[str] | None = None, local_dir: str | None = None) -> Recording:
    """Load one channel of a PhysioNet record, from physionet.org or from ``local_dir`` if given.

    ``channel`` and ``accel_channels`` are matched as case-insensitive substrings of the signal
    names (e.g. ``accel_channels=["acc"]`` for a database that stores accelerometer axes).
    """
    import wfdb

    if start_s < 0:
        raise ValueError(f"start_s must be non-negative, got {start_s}")
    src = dict(record_name=str(Path(local_dir) / record)) if local_dir else dict(record_name=record, pn_dir=pn_dir)
    hdr = wfdb.rdheader(**src)
    fs = float(hdr.fs)
    sampfrom = int(round(start_s * fs))
    sig_len = getattr(hdr, "sig_len", None)
    if sig_len is not None and sampfrom >= sig_len:
        raise ValueError(f"start_s={start_s} ({sampfrom} samples) exceeds record length ({sig_len} samples)")
    sampto = None if duration_s is None else sampfrom + int(round(duration_s * fs))
    if sig_len is not None and sampto is not None:
        sampto = min(sampto, int(sig_len))
    rec = wfdb.rdrecord(**src, sampfrom=sampfrom, sampto=sampto)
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


def _resolution(t: np.ndarray) -> float:
    """Coarsest decimal step (1 s ... 1 us) that every timestamp is a multiple of; 0 if there is none."""
    for q in (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        if np.abs(t / q - np.rint(t / q)).max() < 1e-2:
            return q
    return 0.0


def _slots(t: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    """Nearest grid slot of each sorted timestamp, and its distance from that slot in periods.

    The grid phase is set again after every long gap.
    """
    starts = np.concatenate([[0], np.flatnonzero(np.diff(t) > 5 * period) + 1, [len(t)]])
    idx = np.empty(len(t), np.int64)
    off = np.empty(len(t))
    origin, last = None, -1
    for a, b in zip(starts[:-1], starts[1:]):
        rel = (t[a:b] - t[a]) / period
        # Centre the rounding on the block's mean phase, so a rounded first timestamp shifts nothing.
        phase = np.angle(np.mean(np.exp(2j * np.pi * rel))) / (2 * np.pi)
        origin = t[a] + phase * period if origin is None else origin
        first = max(int(np.rint((t[a] + phase * period - origin) / period)), last + 1)
        near = np.rint(rel - phase)
        idx[a:b] = first + near.astype(np.int64)
        off[a:b] = rel - phase - near
        last = int(idx[b - 1])
    return idx, off


def _separate(idx: np.ndarray, off: np.ndarray, max_off: float = 0.9) -> np.ndarray:
    """Undo timestamp jitter that put a sample into its neighbour's slot (``idx``, ``off`` from ``_slots``).

    Such a sample leaves one slot empty and another with two samples. Shifting the samples between the two by one
    slot restores both, as long as none ends up more than ``max_off`` periods from its timestamp. A lost sample
    leaves an empty slot without a doubled one, so real gaps stay: every slot filled here had a sample to spare.
    """
    if np.mean(np.diff(idx) == 0) > 0.25:  # not jitter: the grid is coarser than the data
        return idx
    idx, off, n = idx.copy(), off.copy(), len(idx)
    for _ in range(3):  # a slot with three samples needs more than one pass
        moved = False
        for i in np.flatnonzero(np.diff(idx) == 0):
            if idx[i] != idx[i + 1]:
                continue
            best = None
            for step, j in ((1, i + 1), (-1, i)):  # move the later sample up, or the earlier one down
                start, cost = j, 0.0
                while True:
                    cost = max(cost, abs(off[j] - step))
                    if cost > max_off or (step < 0 and idx[j] == 0):
                        break
                    ahead = step * (idx[j + step] - idx[j]) if 0 <= j + step < n else 2
                    if ahead > 1:  # the next slot is empty
                        if best is None or cost < best[0]:
                            best = (cost, step, min(start, j), max(start, j) + 1)
                        break
                    if ahead == 0:
                        break
                    j += step
            if best is not None:
                _, step, a, b = best
                idx[a:b] += step
                off[a:b] -= step
                moved = True
        if not moved:
            break
    return idx


def _fit_period(block: np.ndarray, period: float) -> float:
    """Refine a rough sampling period on the timestamps of an unbroken block."""
    # Fit time against slot number on a growing prefix, so the slots are counted right before they are extrapolated.
    m = 32
    while True:
        part = block[:m]
        for _ in range(3):
            period = float(np.polyfit(_slots(part, period)[0], part - part[0], 1)[0])
        if m >= len(block):
            return period
        m *= 2


def _estimate_period(t: np.ndarray) -> float:
    """Sampling period of sorted timestamps that may be rounded and may have gaps.

    The median interval alone is wrong for rounded stamps: 700 Hz in whole milliseconds has intervals of 1 and
    2 ms, median 1 ms. The mean over the longest unbroken block is not, once missing slots are counted.
    """
    dt = np.diff(t)
    pos = dt[dt > 0]
    if pos.size == 0:
        raise ValueError("timestamps must contain positive intervals")
    if len(t) >= 100 and np.mean(dt == 0) > 0.05:
        raise ValueError("many timestamps repeat, so they are too coarse to give the sampling rate; provide fs")
    med = float(np.median(pos))
    q = _resolution(t)
    period = float(pos[pos <= 1.5 * med + 1.01 * q].mean())
    if period >= 2 * q:  # rounding moves an interval by less than half a slot, so each one can be counted alone
        for _ in range(10):
            short = pos[pos < 10 * period]
            period = float(short.sum() / np.maximum(np.rint(short / period), 1).sum())

    cuts = np.concatenate([[0], np.flatnonzero(dt > 5 * period) + 1, [len(t)]])
    k = int(np.argmax(np.diff(cuts)))
    block = np.unique(t[cuts[k]:cuts[k + 1]])
    if len(block) < 3:
        return med
    # Jitter also makes stamps repeat. Those intervals count towards the mean then, so fit from both starting points
    # and keep the grid that lies closer to the timestamps.
    starts = {period, float(dt[dt <= 1.5 * med + 1.01 * q].mean())}
    period = min((_fit_period(block, p) for p in starts), key=lambda p: float(np.std(_slots(block, p)[1])))
    # Two different timestamps in one slot, with no empty slot beside it that jitter would leave, mean the period is
    # too long (dropped samples were read as a lower rate).
    slots = _separate(*_slots(block, period))
    return med if np.mean(np.diff(slots) == 0) > 0.01 else period


def regularise(t: np.ndarray, x: np.ndarray, fs: float | None = None, max_samples: int = 50_000_000):
    """Place irregular samples on a uniform grid; missing slots become NaN.

    Timestamp gaps therefore show up as dropouts instead of silently compressing time. Jitter that moves a sample
    less than one slot does not.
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
        fs = 1.0 / _estimate_period(t)
    if fs <= 0:
        raise ValueError(f"sampling rate fs must be positive, got {fs}")
    idx = _separate(*_slots(t, 1.0 / fs))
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


_TIME_NAME = re.compile(r"(?:t|time|timestamps?|datetime|elapsed|seconds|millis|micros|sample|index|unnamed: 0)"
                        r"(?:[ _]?(?:s|ms|us|sec|seconds|time|index|no|number))?\s*(?:[(\[].*[)\]])?", re.I)


def _is_time_column(df: pd.DataFrame, c) -> bool:
    """A time or sample-number column: named like one, or rising at every row, which no ECG or PPG does."""
    if _TIME_NAME.fullmatch(str(c).strip()):
        return True
    v = df[c].dropna().to_numpy(float)
    return len(v) > 100 and bool(np.all(np.diff(v) > 0))


def load_csv(src, column: str | None = None, fs: float | None = None, time_col: str | None = None,
             time_unit: str = "s", accel_cols: list[str] | None = None,
             accel_fs: float | None = None) -> Recording:
    """Load one channel (and optional accelerometer columns) from a CSV.

    ``column`` defaults to the first numeric column that is not a time or sample-number column.
    Give ``fs`` for evenly sampled data or ``time_col`` for timestamps (gaps become NaN).
    Accelerometer columns share the signal's timing unless ``accel_fs`` says otherwise.
    """
    df = pd.read_csv(src)
    skip = {time_col, *(accel_cols or [])}
    if column is None:
        cands = [c for c in df.select_dtypes("number").columns if c not in skip and not _is_time_column(df, c)]
        if not cands:
            raise ValueError("no numeric signal column found (time and sample-number columns are skipped); name one with column")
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


@dataclass
class MultiChannelRecording:
    channels: dict[str, np.ndarray]
    fs: float
    name: str
    units: dict[str, str] | None = None
    accel: np.ndarray | None = None
    accel_fs: float | None = None


def load_csv_multichannel(src, columns: list[str] | None = None, fs: float | None = None,
                          time_col: str | None = None, time_unit: str = "s",
                          accel_cols: list[str] | None = None,
                          accel_fs: float | None = None) -> MultiChannelRecording:
    """Load multiple numeric signal channels from a CSV into a ``MultiChannelRecording``."""
    df = pd.read_csv(src)
    skip = {time_col, *(accel_cols or [])}
    if columns is None:
        columns = [c for c in df.select_dtypes("number").columns if c not in skip and not _is_time_column(df, c)]
    if not columns:
        raise ValueError("no numeric channel columns found")
    channels = {}
    out_fs = fs
    out_acc = None
    out_afs = accel_fs
    for col in columns:
        rec = load_csv(src, column=col, fs=fs, time_col=time_col, time_unit=time_unit,
                       accel_cols=accel_cols if out_acc is None else None, accel_fs=accel_fs)
        channels[col] = rec.x
        out_fs = rec.fs
        if out_acc is None and rec.accel is not None:
            out_acc, out_afs = rec.accel, rec.accel_fs
    return MultiChannelRecording(channels=channels, fs=float(out_fs), name=str(src), accel=out_acc, accel_fs=out_afs)


def load_physionet_multichannel(record: str, pn_dir: str, channels: list[str] | None = None,
                                start_s: float = 0.0, duration_s: float | None = None,
                                accel_channels: list[str] | None = None) -> MultiChannelRecording:
    """Load multiple channels from a PhysioNet record via wfdb."""
    import wfdb

    hdr = wfdb.rdheader(record, pn_dir=pn_dir)
    fs = float(hdr.fs)
    sampfrom = int(round(start_s * fs))
    sampto = None if duration_s is None else sampfrom + int(round(duration_s * fs))
    rec = wfdb.rdrecord(record, pn_dir=pn_dir, sampfrom=sampfrom, sampto=sampto)
    names = list(rec.sig_name)
    acc_set = {nm for nm in names if accel_channels and any(a.lower() in nm.lower() for a in accel_channels)}
    if channels is None:
        selected = [i for i, nm in enumerate(names) if nm not in acc_set]
    else:
        selected = [i for i, nm in enumerate(names) if any(c.lower() in nm.lower() for c in channels)]
    if not selected:
        raise ValueError(f"no matching channels in {names}")
    ch_map = {names[i]: np.asarray(rec.p_signal[:, i], float) for i in selected}
    units = {names[i]: (rec.units[i] if rec.units else "") for i in selected}
    acc_idx = [i for i, nm in enumerate(names) if nm in acc_set]
    acc = np.asarray(rec.p_signal[:, acc_idx], float) if acc_idx else None
    return MultiChannelRecording(ch_map, fs, f"{pn_dir}/{record}", units=units, accel=acc, accel_fs=fs if acc is not None else None)
