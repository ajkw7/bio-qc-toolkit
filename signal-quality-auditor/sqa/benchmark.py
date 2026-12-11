"""Realistic benchmark helpers: mix recorded noise into clean signals, score detections.

The mixing follows the MIT-BIH Noise Stress Test recipe: take a clean recording, add a *recorded*
noise segment (electrode motion, muscle artefact, baseline wander) scaled to a chosen SNR inside
randomly placed spans, and remember exactly where the noise went.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

from .synth import _place


def mix_noise(clean, noise, fs, n_events=6, dur_range=(8.0, 25.0), snr_db=0.0, seed=0):
    """Return ``(noisy, truth_mask)`` with noise added at ``snr_db`` inside random spans.

    ``noise`` must be at the same sampling rate as ``clean``; it is tiled if too short.
    """
    rng = np.random.default_rng(seed)
    clean = np.asarray(clean, float)
    noise = np.asarray(noise, float)
    noise = noise - np.nanmean(noise)
    x = clean.copy()
    truth = np.zeros(len(x), bool)
    total = len(x) / fs
    for s, e in _place(rng, n_events, dur_range, total, []):
        a, b = int(s * fs), int(e * fs)
        L = b - a
        reps = int(np.ceil((L + 1) / len(noise))) + 1
        ntile = np.tile(noise, reps)
        off = int(rng.integers(0, max(1, len(ntile) - L)))
        nseg = ntile[off : off + L]
        seg = clean[a:b]
        rms_c = np.sqrt(np.nanmean((seg - np.nanmean(seg)) ** 2))
        rms_n = np.sqrt(np.mean((nseg - nseg.mean()) ** 2)) or 1.0
        x[a:b] += (nseg - nseg.mean()) * rms_c / (rms_n * 10 ** (snr_db / 20))
        truth[a:b] = True
    return x, truth


def score(flagged, truth, fs, tolerance_s=1.5, min_overlap=0.3):
    """Sample- and event-level scores of a flagged mask against a truth mask.

    precision counts a flagged sample as correct if it lies within ``tolerance_s`` of a true
    artefact (filters smear artefacts slightly in time).
    """
    flagged, truth = np.asarray(flagged, bool), np.asarray(truth, bool)
    near = binary_dilation(truth, iterations=max(1, int(tolerance_s * fs)))
    recall = float((flagged & truth).sum() / max(truth.sum(), 1))
    precision = float((flagged & near).sum() / max(flagged.sum(), 1)) if flagged.any() else 1.0
    f1 = 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)
    s = np.flatnonzero(np.diff(np.concatenate(([0], truth.astype(np.int8), [0]))) == 1)
    e = np.flatnonzero(np.diff(np.concatenate(([0], truth.astype(np.int8), [0]))) == -1)
    hits = [flagged[a:b].mean() >= min_overlap for a, b in zip(s, e)]
    return dict(recall=recall, precision=precision, f1=float(f1),
                event_recall=float(np.mean(hits)) if hits else float("nan"), n_events=len(hits))
