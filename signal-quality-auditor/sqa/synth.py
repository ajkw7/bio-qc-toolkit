"""Synthetic ECG / PPG with injected artefacts and exact ground truth.

Used for the test-suite and as an offline demo. The waveforms are crude on purpose; they
exist to exercise the detectors, not to model physiology.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

_ECG_WAVES = [(-0.20, 0.15, 0.025), (-0.04, -0.15, 0.010), (0.0, 1.0, 0.012), (0.04, -0.25, 0.012), (0.28, 0.30, 0.050)]
_PVC_WAVES = [(0.0, -0.9, 0.035), (0.25, 0.5, 0.070)]          # wide, inverted ectopic beat
_PPG_WAVES = [(0.15, 1.0, 0.070), (0.40, 0.4, 0.090)]


def _beats(duration_s, hr, hrv, rng, pvc_rate=0.0):
    """Beat times plus an 'is ectopic' flag. A PVC arrives early and is followed by a pause."""
    rr, t = [], 0.4
    times = []
    while t < duration_s + 1:
        times.append(t)
        step = float(np.clip(60 / hr * (1 + hrv * rng.standard_normal()), 0.3, 2.0))
        rr.append(step)
        t += step
    times = np.array(times)
    pvc = np.zeros(len(times), bool)
    if pvc_rate > 0:
        for k in range(2, len(times) - 1):
            if rng.random() < pvc_rate and not pvc[k - 1]:
                times[k] -= 0.35 * rr[k - 1]
                pvc[k] = True
    return times, pvc


def clean_signal(kind="ecg", duration_s=300, fs=250, hr=70, noise=0.02, seed=0, arrhythmia=False):
    """Clean synthetic recording. ``arrhythmia`` adds irregular RR intervals and (ECG) ectopic beats."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * fs)) / fs
    waves = _ECG_WAVES if kind == "ecg" else _PPG_WAVES
    hrv, pvc_rate = (0.22, 0.08) if arrhythmia else (0.03, 0.0)
    times, pvc = _beats(duration_s, hr, hrv, rng, pvc_rate if kind == "ecg" else 0.0)
    x = np.zeros_like(t)
    for bt, is_pvc in zip(times, pvc):
        lo, hi = np.searchsorted(t, bt - 0.5), np.searchsorted(t, bt + 0.7)
        tt = t[lo:hi] - bt
        for mu, a, s in (_PVC_WAVES if is_pvc else waves):
            x[lo:hi] += a * np.exp(-0.5 * ((tt - mu) / s) ** 2)
    x += 0.05 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6.28))   # respiration
    x += noise * rng.standard_normal(len(t))
    if kind == "ppg":
        x += 1.0                                                      # DC offset
    return t, x


def synth_accel(motion_mask, fs, accel_fs=50.0, seed=0, motion_g=0.3):
    """(n, 3) accelerometer in g: gravity on z, light sensor noise, strong 0.5-6 Hz motion where
    ``motion_mask`` (at the signal rate ``fs``) is True."""
    rng = np.random.default_rng(seed)
    n_acc = int(len(motion_mask) / fs * accel_fs)
    acc = 0.01 * rng.standard_normal((n_acc, 3))
    acc[:, 2] += 1.0
    sos = signal.butter(3, [0.5 / (accel_fs / 2), 6.0 / (accel_fs / 2)], btype="band", output="sos")
    idx = np.minimum((np.arange(n_acc) / accel_fs * fs).astype(int), len(motion_mask) - 1)
    on = motion_mask[idx]
    for ax in range(3):
        w = signal.sosfiltfilt(sos, rng.standard_normal(n_acc))
        acc[:, ax] += w / w.std() * motion_g * on
    return acc


def _place(rng, n_events, dur_range, total_s, taken, margin=6.0):
    spans = []
    for _ in range(n_events):
        for _try in range(200):
            d = rng.uniform(*dur_range)
            s = rng.uniform(10, total_s - 10 - d)
            if all(s > b + margin or s + d < a - margin for a, b in taken):
                taken.append((s, s + d))
                spans.append((s, s + d))
                break
    return spans


def inject_artefacts(x, fs, kind="ecg", n_dropout=3, n_clip=2, n_motion=4, drift=True, seed=1):
    """Return (x_with_artefacts, truth) where truth has boolean masks + an events table."""
    rng = np.random.default_rng(seed)
    x = x.copy()
    n = len(x)
    total = n / fs
    rngv = np.percentile(x, 99) - np.percentile(x, 1)
    taken: list = []
    truth = {k: np.zeros(n, bool) for k in ("dropout", "clipping", "motion")}
    events = []

    if drift:   # slow baseline ramp + gain decay across the whole record
        ramp = np.linspace(0, 1.2 * rngv, n)
        gain = np.linspace(1.0, 0.65, n)
        mid = np.median(x)
        x = (x - mid) * gain + mid + ramp

    for s, e in _place(rng, n_motion, (3, 8), total, taken):
        a, b = int(s * fs), int(e * fs)
        w = rng.standard_normal(b - a + 400)
        sos = signal.butter(3, [0.5 / (fs / 2), 6.0 / (fs / 2)], btype="band", output="sos")
        w = signal.sosfiltfilt(sos, w)[200:-200]
        x[a:b] += w / w.std() * 0.8 * rngv
        truth["motion"][a:b] = True
        events.append(("motion", s, e, "band-limited 0.5-6 Hz noise"))

    for s, e in _place(rng, n_dropout, (1, 4), total, taken):
        a, b = int(s * fs), int(e * fs)
        mode = rng.choice(["hold", "zero", "nan"])
        x[a:b] = {"hold": x[a - 1], "zero": 0.0, "nan": np.nan}[mode]
        truth["dropout"][a:b] = True
        events.append(("dropout", s, e, mode))

    # clipping: the front-end saturates inside these spans (gain x2.2, then a hard rail set just
    # above the span's own unamplified peaks, so every injected span really is clipped)
    for s, e in _place(rng, n_clip, (3, 6), total, taken):
        a, b = int(s * fs), int(e * fs)
        seg = x[a:b]
        mid = np.median(seg)
        p1, p99 = np.percentile(seg, [1, 99])
        hi, lo = mid + 1.3 * (p99 - mid), mid - 1.3 * (mid - p1)
        x[a:b] = np.clip((seg - mid) * 2.2 + mid, lo, hi)
        truth["clipping"][a:b] = True
        events.append(("clipping", s, e, "gain x2.2 then rail clip"))

    truth["drift_trend"] = bool(drift)
    truth["events"] = pd.DataFrame(events, columns=["kind", "start_s", "end_s", "detail"])
    return x, truth
