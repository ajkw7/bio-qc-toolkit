"""Low-level artefact detectors for 1-D ECG / PPG signals.

Every detector works on plain NumPy arrays plus a sampling rate and returns boolean
sample masks (True = artefact). Nothing here needs a dataset or a GUI.

Thresholds in :class:`Config` were calibrated on synthetic signals with known injected
artefacts and are NOT validated on real recordings. Treat them as starting points, and
use ``sqa.tune`` / ``python -m sqa.validate`` to tune them for your device.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.ndimage import binary_dilation, maximum_filter1d, median_filter, minimum_filter1d, uniform_filter1d

KINDS = ("ecg", "ppg")
MAX_TREND_POINTS = 1500


@dataclass
class Config:
    # --- dropout -----------------------------------------------------------
    flat_min_s: float = 0.25       # a constant run at least this long is a dropout / saturation
    flat_eps_rel: float = 1e-4     # "constant" = |diff| <= eps_rel * (p99 - p1)
    sentinel_values: tuple = (0.0,)  # constant levels that mean "no data" for your device;
                                     # a run at one of these is always dropout, never clipping
    auto_detect_disconnect: bool = True  # classify abrupt isolated constant plateaus as dropout
    # --- clipping ----------------------------------------------------------
    clip_min_samples: int = 4      # identical consecutive samples counted as a rail contact
    clip_min_s: float = 0.015      # minimum rail duration in seconds
    clip_min_runs: int = 2         # a rail level must be hit by at least this many separate runs
    clip_tol_rel: float = 1e-3     # same level = within tol_rel * (p99 - p1)
    clip_merge_s: float = 1.5      # flat-topped peaks closer than this form one clipped stretch
    clip_context_s: float = 3.0    # a rail must be the max/min of this much surrounding signal
    # --- analysis windows --------------------------------------------------
    win_s: float = 4.0
    hop_s: float = 1.0
    max_invalid_frac: float = 0.10  # clean-window threshold for reference baseline estimation
    score_max_invalid_frac: float = 0.60  # windows up to this invalid frac are still scored on valid samples
    # --- motion / noise ----------------------------------------------------
    use_beat_sqi: bool = True      # beat-template correlation (robust to arrhythmia)
    min_beat_corr: float = 0.80    # median beat-to-template correlation in a window
    min_beats: int = 2             # fewer detected beats than this in a window = no usable rhythm
    min_periodicity: float = 0.35  # autocorrelation peak at the heart-beat lag
    periodicity_veto_corr: float = 0.85  # low periodicity is ignored when beats are this clean
    amp_z_high: float = 3.5        # robust z of log window range (large = motion)
    amp_z_low: float = -4.0        # ... (very small = lost contact)
    amp_mad_floor: float = 0.15    # floor on the MAD of log-range
    max_hf_ratio: float | None = None  # None -> 0.25 (ECG, >40 Hz) / 0.15 (PPG, >10 Hz)
    # --- accelerometer (optional input) --------------------------------------
    accel_mode: str = "flag"       # "flag" = accel activity counts as motion, "annotate" = report only
    accel_z: float = 4.0           # robust z of log accel RMS (gravity removed)
    accel_abs: float | None = None  # optional absolute RMS threshold (accelerometer units)
    # --- drift -------------------------------------------------------------
    drift_bin_s: float = 2.0
    wander_rel: float = 0.5        # fast baseline excursion, in units of typical amplitude
    wander_rel_min: float = 0.25   # lower amplitude floor when adaptive z-score confirms slow wander
    wander_z: float = 7.5          # robust z-score threshold for sub-0.5x slow baseline wander
    wander_ref_s: float = 30.0     # rolling-median window that defines "normal" baseline
    trend_baseline_rel: float = 0.5  # slow baseline shift over the record, in amplitudes
    trend_amp_rel: float = 0.3     # slow gain change over the record (fraction)
    trend_p: float = 0.01          # Kendall tau p-value required to call a trend
    # --- reporting ---------------------------------------------------------
    merge_gap_s: float = 0.5       # artefacts closer than this are merged into one segment
    min_clean_s: float = 10.0      # shortest clean stretch reported as analysable
    pass_usable: float = 0.90
    fail_usable: float = 0.60

    # ---- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["sentinel_values"] = list(self.sentinel_values)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        if "sentinel_values" in kw:
            kw["sentinel_values"] = tuple(float(v) for v in kw["sentinel_values"])
        return cls(**kw)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path) -> Config:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def replace(self, **kw) -> Config:
        return replace(self, **kw)

    @classmethod
    def for_kind(cls, kind: str) -> Config:
        """Return a Config preset tailored to ``'ecg'`` or ``'ppg'``."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if kind == "ecg":
            return cls(max_hf_ratio=0.25)
        return cls(max_hf_ratio=0.15)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) and end (exclusive) indices of True runs."""
    m = np.concatenate(([False], np.asarray(mask, bool), [False]))
    d = np.diff(m.astype(np.int8))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def merge_close(mask: np.ndarray, max_gap: int, blocked: np.ndarray | None = None) -> np.ndarray:
    """Fill False gaps of at most ``max_gap`` samples between True runs (unless ``blocked`` overlaps the gap)."""
    out = mask.copy()
    s, e = runs(mask)
    for a, b in zip(e[:-1], s[1:]):
        if b - a <= max_gap and (blocked is None or not blocked[a:b].any()):
            out[a:b] = True
    return out


def fill_invalid(x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Linear interpolation across invalid samples (keeps filters from ringing on steps)."""
    xf = x.astype(float).copy()
    bad = bad | ~np.isfinite(xf)
    if bad.all():
        return np.zeros_like(xf)
    if bad.any():
        idx = np.arange(len(xf))
        xf[bad] = np.interp(idx[bad], idx[~bad], xf[~bad])
    return xf


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 3) -> np.ndarray:
    if fs <= 0:
        raise ValueError(f"sampling rate fs must be positive, got {fs}")
    nyq = fs / 2.0
    hi = min(hi, 0.9 * nyq)
    if lo <= 0 or lo >= hi:
        raise ValueError(f"invalid bandpass [{lo}, {hi}] Hz for fs={fs} Hz (Nyquist={nyq} Hz)")
    if len(x) <= 3 * (2 * order + 1):
        return np.asarray(x, float).copy()
    sos = signal.butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    return signal.sosfiltfilt(sos, x)


def periodicity(x: np.ndarray, fs: float, lo_s: float = 0.3, hi_s: float = 2.0) -> float:
    """Peak of the (unbiased, normalised) autocorrelation for lags 0.3-2 s (30-200 bpm)."""
    return float(periodicity_batch(x[None, :], fs, lo_s, hi_s)[0])


def periodicity_batch(M: np.ndarray, fs: float, lo_s: float = 0.3, hi_s: float = 2.0) -> np.ndarray:
    """Row-wise :func:`periodicity` for a (windows x samples) matrix."""
    n = M.shape[1]
    M = M - M.mean(axis=1, keepdims=True)
    denom = (M * M).sum(axis=1)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(M, nfft, axis=1)
    r = np.fft.irfft(F * np.conj(F), nfft, axis=1)[:, :n]
    r = r / (n - np.arange(n))[None, :] * n
    lo = max(1, int(lo_s * fs))
    hi = min(int(hi_s * fs), n // 2)
    out = np.zeros(M.shape[0])
    if hi > lo:
        good = denom > 0
        out[good] = r[good, lo : hi + 1].max(axis=1) / denom[good]
    return out


def hf_ratio_batch(M: np.ndarray, fs: float, cut_hz: float) -> np.ndarray:
    """Fraction of 0.5 Hz-Nyquist power above ``cut_hz`` for each row."""
    n = M.shape[1]
    P = np.abs(np.fft.rfft((M - M.mean(axis=1, keepdims=True)) * np.hanning(n), axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    tot = P[:, f >= 0.5].sum(axis=1)
    hf = P[:, f >= cut_hz].sum(axis=1)
    return np.divide(hf, tot, out=np.zeros_like(hf), where=tot > 0)


def detect_modality(x: np.ndarray, bad: np.ndarray, fs: float) -> dict:
    """Infer whether a signal looks like ECG or PPG from clean spectral and kurtosis features."""
    xf = fill_invalid(np.asarray(x, float), np.asarray(bad, bool))
    valid = ~np.asarray(bad, bool)
    if valid.sum() < max(16, int(2 * fs)) or fs <= 12.0:
        return dict(inferred="unknown", confidence=0.0, hf_lf_ratio=0.0, kurtosis=0.0)
    bp = bandpass(xf, fs, 0.5, min(40.0, 0.45 * fs))
    v = bp[valid]
    if v.size < 16 or float(np.std(v)) <= 1e-12:
        return dict(inferred="unknown", confidence=0.0, hf_lf_ratio=0.0, kurtosis=0.0)
    P = np.abs(np.fft.rfft((v - np.mean(v)) * np.hanning(v.size))) ** 2
    freqs = np.fft.rfftfreq(v.size, 1.0 / fs)
    lf = float(P[(freqs >= 0.5) & (freqs < 5.0)].sum())
    hf = float(P[(freqs >= 5.0) & (freqs <= min(25.0, 0.45 * fs))].sum())
    ratio = hf / lf if lf > 1e-12 else 0.0
    kurt = float(stats.kurtosis(v, fisher=True))
    # ECG has sharp QRS complexes (high 5-25 Hz energy & high excess kurtosis); PPG is smooth.
    ecg_score = (1.0 if ratio > 0.15 else 0.0) + (1.0 if kurt > 4.5 else 0.0)
    if ratio > 0.25 or kurt > 6.5:
        inferred, conf = "ecg", min(1.0, 0.6 + 0.2 * ecg_score)
    elif ratio < 0.08 and kurt < 3.5:
        inferred, conf = "ppg", min(1.0, 0.7 + 0.15 * (1.0 - ratio / 0.08))
    else:
        inferred = "ecg" if ecg_score >= 1.0 else "ppg"
        conf = 0.55
    return dict(inferred=inferred, confidence=float(conf), hf_lf_ratio=float(ratio), kurtosis=kurt)


def hf_ratio(x: np.ndarray, fs: float, cut_hz: float) -> float:
    return float(hf_ratio_batch(x[None, :], fs, cut_hz)[0])


# ---------------------------------------------------------------------------
# dropout and clipping (sample level)
# ---------------------------------------------------------------------------
def detect_dropout_clipping(x: np.ndarray, fs: float, cfg: Config):
    """Return (nan_mask, flat_mask, clip_mask).

    * nan_mask  - NaN / inf samples (and gaps that were regularised to NaN)
    * clip_mask - constant runs (short *or* long) at a rail level: a plateau that is the local
                  maximum / minimum of its surroundings, whose level is hit by >=
                  ``clip_min_runs`` separate runs, and is not one of ``cfg.sentinel_values``
    * flat_mask - every other constant run >= ``flat_min_s`` (hold-last-value, zeros, ...)
    """
    n = len(x)
    nan = ~np.isfinite(x)
    flat = np.zeros(n, bool)
    clip = np.zeros(n, bool)
    finite = x[~nan]
    if finite.size == 0:
        return nan, flat, clip

    p1, p99 = np.percentile(finite, [1, 99])
    rng = float(p99 - p1)
    if rng <= 0:                                  # constant record
        flat[~nan] = True
        return nan, flat, clip

    min_flat = max(2, int(round(cfg.flat_min_s * fs)))
    min_clip = max(cfg.clip_min_samples, int(round(cfg.clip_min_s * fs)))
    with np.errstate(invalid="ignore"):
        const = np.abs(np.diff(x)) <= cfg.flat_eps_rel * rng
    s, e = runs(const)
    found = []                                    # (start, end_exclusive, level, is_long)
    for a, b in zip(s, e):
        length = (b - a) + 1
        if length >= min_clip or length >= min_flat:
            found.append((a, b + 1, float(np.median(x[a : b + 1])), length >= min_flat))

    tol = cfg.clip_tol_rel * rng
    sent = np.asarray(cfg.sentinel_values, float)

    def is_sentinel(level):
        return sent.size > 0 and bool(np.any(np.abs(level - sent) <= max(tol, 1e-12)))

    cand = [r for r in found if (r[1] - r[0]) >= min_clip and not is_sentinel(r[2])]
    rails = []
    if cand:
        xf = fill_invalid(x, nan)
        size = max(3, int(round(cfg.clip_context_s * fs)) | 1)
        lmax, lmin = maximum_filter1d(xf, size), minimum_filter1d(xf, size)
        for r in cand:
            c = (r[0] + r[1]) // 2
            if r[2] >= lmax[c] - tol or r[2] <= lmin[c] + tol:     # local top or bottom plateau
                rails.append(r)
    rails.sort(key=lambda r: r[2])
    clusters, cur = [], []
    for r in rails:
        if cur and r[2] - cur[0][2] > 2 * tol:
            clusters.append(cur)
            cur = []
        cur.append(r)
    if cur:
        clusters.append(cur)
    non_const = finite.copy()
    if cfg.auto_detect_disconnect and clusters:
        diffs = np.abs(np.diff(non_const))
        mad_diff = float(1.4826 * np.median(np.abs(diffs - np.median(diffs)))) if diffs.size else 0.0
        step_thr = max(0.20 * rng, 8.0 * mad_diff)
        # Compute envelope on samples not inside any candidate long plateau.
        in_long = np.zeros(n, bool)
        for a, b, _, is_long in found:
            if is_long:
                in_long[a:b] = True
        env_vals = x[~nan & ~in_long]
        env_lo, env_hi = (np.percentile(env_vals, [0.5, 99.5]) if env_vals.size >= 10 else (p1, p99))
    for cl in clusters:
        if len(cl) < cfg.clip_min_runs:
            continue
        is_disconnect = False
        if cfg.auto_detect_disconnect and all(is_long for _, _, _, is_long in cl):
            abrupt = 0
            for a, b, lvl, _ in cl:
                left_jump = abs(float(x[a - 1]) - lvl) if (a > 0 and np.isfinite(x[a - 1])) else 0.0
                right_jump = abs(float(x[b]) - lvl) if (b < n and np.isfinite(x[b])) else 0.0
                isolated = (lvl < env_lo - 0.25 * rng) or (lvl > env_hi + 0.25 * rng)
                if max(left_jump, right_jump) > step_thr or isolated:
                    abrupt += 1
            if abrupt == len(cl):
                is_disconnect = True
        if is_disconnect:
            for a, b, _, _ in cl:
                flat[a:b] = True
        else:
            for a, b, _, _ in cl:
                clip[a:b] = True

    for a, b, _, is_long in found:
        if is_long and not clip[a:b].any():
            flat[a:b] = True
    flat &= ~nan & ~clip
    clip = merge_close(clip, int(round(cfg.clip_merge_s * fs)), blocked=nan | flat) & ~nan & ~flat
    return nan, flat, clip


# ---------------------------------------------------------------------------
# beats
# ---------------------------------------------------------------------------
def _local_scale(sig: np.ndarray, fs: float) -> np.ndarray:
    """Robust running estimate of the typical peak height (immune to short bursts)."""
    B = max(1, int(round(0.2 * fs)))
    nb = len(sig) // B
    if nb < 3:
        return np.full(len(sig), float(np.max(sig)) if len(sig) else 0.0)
    blk = sig[: nb * B].reshape(nb, B).max(axis=1)
    pk = maximum_filter1d(blk, size=11)                       # ~2 s
    sc = median_filter(pk, size=min(51, nb | 1), mode="nearest")  # ~10 s
    tb = (np.arange(nb) + 0.5) * B
    return np.interp(np.arange(len(sig)), tb, sc)


def detect_beats(kind: str, bp: np.ndarray, env: np.ndarray, fs: float) -> np.ndarray:
    """Sample indices of detected heart beats (QRS peaks for ECG, systolic peaks for PPG)."""
    if kind == "ecg":
        pk, _ = signal.find_peaks(env, height=0.4 * _local_scale(env, fs), distance=max(1, int(0.25 * fs)))
        h = max(1, int(0.06 * fs))
        if len(pk):
            pos_dom = float(np.percentile(bp, 99)) >= abs(float(np.percentile(bp, 1)))
            idx = np.clip(pk[:, None] + np.arange(-h, h + 1)[None, :], 0, len(bp) - 1)
            pick = np.argmax(bp[idx], axis=1) if pos_dom else np.argmin(bp[idx], axis=1)
            pk = idx[np.arange(len(pk)), pick]
        return np.unique(pk)
    pos = np.clip(bp, 0, None)
    sc = _local_scale(pos, fs)
    pk, _ = signal.find_peaks(bp, height=0.25 * sc, prominence=0.2 * sc, distance=max(1, int(0.3 * fs)))
    return pk


def beat_correlations(bp: np.ndarray, beats: np.ndarray, fs: float, kind: str):
    """Correlation of every beat with its local 7-beat median and a global-anchor template.

    A distorted beat (motion, EMG, electrode pop) correlates poorly with its neighbours; an
    isolated ectopic beat barely moves the local median, while the global anchor catches
    sustained cadence-locked motion that would otherwise corrupt the local template.
    """
    h = int((0.25 if kind == "ecg" else 0.35) * fs)
    b = beats[(beats >= h) & (beats < len(bp) - h)]
    if len(b) < 3:
        return b, np.full(len(b), np.nan)
    M_raw = bp[b[:, None] + np.arange(-h, h + 1)[None, :]]
    ptp = np.ptp(M_raw, axis=1)
    M = M_raw - M_raw.mean(axis=1, keepdims=True)
    sd = M.std(axis=1, keepdims=True)
    M = M / np.where(sd > 0, sd, 1.0)
    T = median_filter(M, size=(7, 1), mode="nearest")
    T = T - T.mean(axis=1, keepdims=True)
    tsd = T.std(axis=1, keepdims=True)
    T = T / np.where(tsd > 0, tsd, 1.0)
    corr_local = (M * T).mean(axis=1)
    if len(b) >= 15:
        # Anchor global template on the most mutually coherent beats (resistant to >50% corruption).
        top_n = max(5, int(np.ceil(0.30 * len(b))))
        coh_order = np.argsort(corr_local)[::-1][:top_n]
        keep = np.zeros(len(b), dtype=bool)
        keep[coh_order] = True
        if float(np.median(corr_local[keep])) < 0.5:
            q_lo = np.percentile(ptp, 40)
            keep = ptp <= max(q_lo, np.min(ptp) * 1.1)
        if keep.sum() < 5:
            keep = np.ones(len(b), dtype=bool)
        Tg = np.median(M[keep], axis=0)
        Tg = Tg - Tg.mean()
        gsd = Tg.std()
        if gsd > 0:
            Tg = Tg / gsd
            corr_global = (M @ Tg) / M.shape[1]
            return b, np.minimum(corr_local, corr_global + 0.10)
    return b, corr_local


# ---------------------------------------------------------------------------
# motion / noise (window level)
# ---------------------------------------------------------------------------
def _window_starts(n: int, W: int, H: int) -> np.ndarray:
    starts = np.arange(0, n - W + 1, H)
    if starts[-1] != n - W:
        starts = np.append(starts, n - W)
    return starts


def detect_motion(xf: np.ndarray, bad: np.ndarray, fs: float, kind: str, cfg: Config):
    """Windowed motion / noise detector.

    Returns (motion_mask, low_amp_mask, reasons, features) where ``reasons`` holds per-sample
    boolean masks (shape / periodicity / amplitude / hf_noise) and ``features`` is a
    per-window DataFrame (for plots and tuning).
    """
    motion, low_amp, reasons, feats, _ = _detect_motion(xf, bad, fs, kind, cfg)
    return motion, low_amp, reasons, feats


def _detect_motion(xf: np.ndarray, bad: np.ndarray, fs: float, kind: str, cfg: Config):
    n = len(xf)
    W = int(round(cfg.win_s * fs))
    H = max(1, int(round(cfg.hop_s * fs)))
    keys = ("shape", "periodicity", "amplitude", "hf_noise")
    reasons = {k: np.zeros(n, bool) for k in keys}
    motion = np.zeros(n, bool)
    low_amp = np.zeros(n, bool)
    if n < W or n < 5 * fs:
        return motion, low_amp, reasons, pd.DataFrame(), None

    if kind == "ecg":
        bp = bandpass(xf, fs, 0.5, 40.0)
        qrs = bandpass(xf, fs, 5.0, 15.0)
        env = uniform_filter1d(np.abs(qrs), max(1, int(0.08 * fs)))
        sig_for_periodicity = env
        hf_cut, hf_thr = 40.0, 0.25
    else:
        bp = bandpass(xf, fs, 0.5, 8.0)
        env = bp
        sig_for_periodicity = bp
        hf_cut, hf_thr = 10.0, 0.15
    if cfg.max_hf_ratio is not None:
        hf_thr = cfg.max_hf_ratio
    use_hf = hf_cut < 0.9 * fs / 2

    starts = _window_starts(n, W, H)
    cs = np.concatenate(([0], np.cumsum(bad)))
    invalid = (cs[starts + W] - cs[starts]) / W
    elig = np.flatnonzero(invalid <= cfg.score_max_invalid_frac)
    if elig.size == 0:
        return motion, low_amp, reasons, pd.DataFrame(), bp

    # Precompute high-pass / total-band signals for gap-safe RMS ratio on partially invalid windows.
    hp_sig = signal.sosfiltfilt(signal.butter(2, hf_cut / (fs / 2), btype="high", output="sos"), xf) if use_hf else None
    tot_sig = signal.sosfiltfilt(signal.butter(2, 0.5 / (fs / 2), btype="high", output="sos"), xf) if (use_hf and fs > 2.0) else None

    # ---- batched per-window features (chunked to bound memory) ----------------------
    rng_ = np.zeros(len(elig))
    per = np.zeros(len(elig))
    hfr = np.zeros(len(elig))
    chunk = max(1, int(2_000_000 // W))
    offs = np.arange(W)[None, :]
    for k in range(0, len(elig), chunk):
        st = starts[elig[k : k + chunk]]
        inv_k = invalid[elig[k : k + chunk]]
        idx = st[:, None] + offs
        Mb = bp[idx]
        lo_, hi_ = np.percentile(Mb, [1, 99], axis=1)
        rng_[k : k + chunk] = np.maximum(hi_ - lo_, 1e-12)
        per[k : k + chunk] = periodicity_batch(sig_for_periodicity[idx], fs)
        if use_hf:
            hfr[k : k + chunk] = hf_ratio_batch(xf[idx], fs, hf_cut)
        # Recompute features strictly on valid samples for windows with > max_invalid_frac bad samples.
        for j_local in np.flatnonzero(inv_k > cfg.max_invalid_frac):
            gj = k + j_local
            s0 = int(st[j_local])
            vm = ~bad[s0 : s0 + W]
            if vm.sum() >= 8:
                vb = bp[s0 : s0 + W][vm]
                lo_v, hi_v = np.percentile(vb, [1, 99])
                rng_[gj] = max(float(hi_v - lo_v), 1e-12)
                if use_hf and hp_sig is not None and tot_sig is not None:
                    hp_e = float(np.mean(hp_sig[s0 : s0 + W][vm] ** 2))
                    tot_e = float(np.mean(tot_sig[s0 : s0 + W][vm] ** 2))
                    hfr[gj] = hp_e / tot_e if tot_e > 1e-12 else 0.0
                # Evaluate periodicity on the longest contiguous valid run if >= 2 s.
                vs, ve = runs(vm)
                if len(vs):
                    best_r = int(np.argmax(ve - vs))
                    if (ve[best_r] - vs[best_r]) >= int(2.0 * fs):
                        seg_p = sig_for_periodicity[s0 + vs[best_r] : s0 + ve[best_r]]
                        per[gj] = float(periodicity_batch(seg_p[None, :], fs)[0])

    # ---- beat-shape features -----------------------------------------------------
    beats = detect_beats(kind, bp, env, fs)
    b_idx, b_corr = beat_correlations(bp, beats, fs, kind)
    st_e = starts[elig]
    n_beats = np.searchsorted(beats, st_e + W) - np.searchsorted(beats, st_e)
    lo_b, hi_b = np.searchsorted(b_idx, st_e), np.searchsorted(b_idx, st_e + W)
    bcorr = np.full(len(elig), np.nan)
    for j in np.flatnonzero(hi_b > lo_b):
        v = b_corr[lo_b[j] : hi_b[j]]
        v = v[np.isfinite(v)]
        if v.size:
            bcorr[j] = np.median(v)

    feats = pd.DataFrame(dict(
        i=elig, start=st_e, t=(st_e + W / 2) / fs, range=rng_, periodicity=per,
        hf_ratio=hfr, n_beats=n_beats, beat_corr=bcorr))
    max_beats = cfg.win_s * 220 / 60.0
    clean_beats = feats["beat_corr"] >= cfg.periodicity_veto_corr

    if cfg.use_beat_sqi:
        shape_bad = ~(feats["beat_corr"] >= cfg.min_beat_corr)          # NaN counts as bad
        shape_bad |= (feats["n_beats"] < cfg.min_beats) | (feats["n_beats"] > max_beats)
        per_bad = (feats["periodicity"] < cfg.min_periodicity) & ~clean_beats
    else:
        shape_bad = pd.Series(False, index=feats.index)
        per_bad = feats["periodicity"] < cfg.min_periodicity
    f_hf = feats["hf_ratio"] > hf_thr

    lr = np.log(feats["range"].to_numpy())
    inv_elig = invalid[elig]
    ref = ((~(shape_bad | per_bad | f_hf)).to_numpy()) & (inv_elig <= cfg.max_invalid_frac)
    if ref.sum() >= max(3, int(0.05 * len(lr))):
        lr_ref = lr[ref]
    else:
        # Fallback for >50% corrupted records: use the lower quartile of clean-ish ranges.
        q25 = np.percentile(lr, 25)
        lr_ref = lr[lr <= q25] if (lr <= q25).sum() >= 3 else lr
    med = np.median(lr_ref)
    mad = max(1.4826 * np.median(np.abs(lr_ref - med)), cfg.amp_mad_floor)
    feats["amp_z"] = (lr - med) / mad

    feats["f_shape"] = shape_bad
    feats["f_periodicity"] = per_bad
    feats["f_amplitude"] = feats["amp_z"] > cfg.amp_z_high
    feats["f_hf"] = f_hf
    feats["f_low"] = feats["amp_z"] < cfg.amp_z_low
    feats["motion"] = feats["f_shape"] | feats["f_periodicity"] | feats["f_amplitude"] | feats["f_hf"]

    last = len(starts) - 1
    for r in feats.itertuples():
        lo = 0 if r.i == 0 else int(starts[r.i]) + (W - H) // 2
        hi = n if r.i == last else int(starts[r.i]) + (W + H) // 2
        if r.f_low:
            low_amp[lo:hi] = True
            continue
        if r.motion:
            motion[lo:hi] = True
        for flag, key in ((r.f_shape, "shape"), (r.f_periodicity, "periodicity"),
                          (r.f_amplitude, "amplitude"), (r.f_hf, "hf_noise")):
            if flag:
                reasons[key][lo:hi] = True
    return motion, low_amp, reasons, feats, bp


# ---------------------------------------------------------------------------
# accelerometer
# ---------------------------------------------------------------------------
def detect_accel_motion(accel, accel_fs: float, n: int, fs: float, cfg: Config):
    """Motion mask from an accelerometer (1-D magnitude or (n, 3) axes), on the signal's grid."""
    a = np.asarray(accel, float)
    sos = signal.butter(2, 0.3 / (accel_fs / 2), btype="high", output="sos") if (accel_fs > 2 and len(a) > 15) else None
    if a.ndim == 2:
        all_nan = ~np.any(np.isfinite(a), axis=1)
        cols = []
        for col in range(a.shape[1]):
            c = fill_invalid(a[:, col], ~np.isfinite(a[:, col]))
            if sos is not None:
                c = signal.sosfiltfilt(sos, c)                  # removes gravity / static orientation per axis
            cols.append(c)
        mag = np.sqrt(np.sum(np.column_stack(cols) ** 2, axis=1))
        mag[all_nan] = np.nan
    else:
        bad_a = ~np.isfinite(a)
        mag = fill_invalid(a, bad_a)
        if sos is not None:
            mag = signal.sosfiltfilt(sos, mag)
        mag = np.abs(mag)
        mag[bad_a] = np.nan

    B = max(1, int(round(accel_fs * cfg.hop_s)))
    nb = len(mag) // B
    mask = np.zeros(n, bool)
    info = dict(active_fraction=0.0, evaluated=False, n_eval_bins=0)
    if nb < 5:
        return mask, info
    blk = mag[: nb * B].reshape(nb, B)
    valid_frac = np.isfinite(blk).mean(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rms = np.sqrt(np.nanmean(blk ** 2, axis=1))
    good_bin = (valid_frac > 0.5) & np.isfinite(rms)
    if not good_bin.any():
        return mask, info
    lr = np.log(rms[good_bin] + 1e-9)
    # Use lower-quantile baseline only when the recording shows high activity (>50% active),
    # avoiding false triggers on zero-noise filter ringing.
    q20, q50, _q75 = np.percentile(lr, [20, 50, 75])
    lower_half = lr[lr <= q50]
    mad_low = float(1.4826 * np.median(np.abs(lower_half - np.median(lower_half))))
    # Only engage lower-quantile baseline when >50% of the record is genuinely active
    # (median RMS well above numerical zero-noise filter ringing).
    if float(np.median(rms[good_bin])) > 0.05 and (q50 - q20) > 1.5 and mad_low < 1.0:
        med = float(q20)
        mad = max(mad_low, 2 * cfg.amp_mad_floor)
    else:
        med = float(q50)
        mad = max(1.4826 * float(np.median(np.abs(lr - med))), 2 * cfg.amp_mad_floor)
    act = np.zeros(nb, bool)
    act[good_bin] = (lr - med) / mad > cfg.accel_z
    if cfg.accel_abs is not None:
        act[good_bin] |= rms[good_bin] > cfg.accel_abs
    act = binary_dilation(act, structure=np.ones(3, bool)) & good_bin     # window context
    bin_of = np.minimum((np.arange(n) / fs / (B / accel_fs)).astype(int), nb)   # B samples need not last hop_s
    ext = np.append(act, False)
    mask = ext[bin_of]
    info.update(active_fraction=float(act[good_bin].mean()), n_eval_bins=int(good_bin.sum()), evaluated=True)
    return mask, info


# ---------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------
def bin_stats(x: np.ndarray, bp: np.ndarray, excluded: np.ndarray, fs: float, cfg: Config) -> pd.DataFrame:
    """Per-bin baseline (median of raw x) and amplitude (1-99 percentile of band-passed signal)."""
    n = len(x)
    B = max(1, int(round(cfg.drift_bin_s * fs)))
    nb = n // B
    if nb == 0:
        return pd.DataFrame(columns=["t", "baseline", "amp", "base_p05", "base_p95"])
    invalid = excluded | ~np.isfinite(x)
    xv = np.where(invalid, np.nan, x)[: nb * B].reshape(nb, B)
    av = np.where(excluded, np.nan, bp)[: nb * B].reshape(nb, B)
    if fs > 2.0 and n > 15:
        sos = signal.butter(2, 0.5 / (fs / 2), btype="low", output="sos")
        base_lp = signal.sosfiltfilt(sos, fill_invalid(x, invalid))
    else:
        base_lp = x.astype(float)
    bv = np.where(invalid, np.nan, base_lp)[: nb * B].reshape(nb, B)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = np.nanmedian(xv, axis=1)
        lo_, hi_ = np.nanpercentile(av, [1, 99], axis=1)
        base_p05, base_p95 = np.nanpercentile(bv, [5, 95], axis=1)
    amp = hi_ - lo_
    cover = np.isfinite(xv).mean(axis=1)
    good = np.isfinite(base) & np.isfinite(amp) & (amp > 0) & (cover > 0.5)
    return pd.DataFrame(dict(
        t=(np.arange(nb) + 0.5) * B / fs, baseline=base, amp=np.where(good, amp, np.nan),
        base_p05=base_p05, base_p95=base_p95))


def mark_wander(bins: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Bins whose baseline deviates from dual-scale rolling medians.

    Catches both large fast excursions (`> wander_rel * ref_amp`) and moderate
    slow `<0.5 Hz` wander (`0.20..0.50 * ref_amp`) when statistically elevated
    above the quiescent baseline floor.
    """
    good = bins["amp"].notna().to_numpy()
    if good.sum() < 10:
        return np.zeros(len(bins), bool)
    base = bins["baseline"].to_numpy()
    amp_good = bins["amp"].to_numpy()[good]
    ref_amp = float(np.nanpercentile(amp_good, 50))
    s_good = pd.Series(np.where(good, base, np.nan))
    k_short = max(3, int(cfg.wander_ref_s / cfg.drift_bin_s) | 1)
    k_long = max(k_short, int(max(120.0, 4.0 * cfg.wander_ref_s) / cfg.drift_bin_s) | 1)
    rm_short = s_good.rolling(k_short, center=True, min_periods=3).median().to_numpy()
    rm_long = s_good.rolling(k_long, center=True, min_periods=3).median().to_numpy()

    def _dev(rm_arr):
        d = np.abs(base - rm_arr)
        if "base_p05" in bins and "base_p95" in bins:
            p05 = bins["base_p05"].to_numpy()
            p95 = bins["base_p95"].to_numpy()
            d = np.fmax(d, np.fmax(np.abs(p95 - rm_arr), np.abs(p05 - rm_arr)))
        return d

    dev = np.fmax(_dev(rm_short), _dev(rm_long))
    # Only engage long-scale & two-pass anchor when excursions last long enough to move rm_short.
    prelim = good & (dev > cfg.wander_rel * ref_amp)
    if prelim.any() and (good & ~prelim).sum() >= 5:
        s_clean = pd.Series(np.where(good & ~prelim, base, np.nan))
        rm_clean = s_clean.rolling(k_long, center=True, min_periods=3).median().interpolate(limit_direction="both").to_numpy()
        dev = np.fmax(dev, _dev(rm_clean))

    valid_dev = dev[good & np.isfinite(dev)]
    if valid_dev.size >= 6:
        low_dev = valid_dev[valid_dev <= np.median(valid_dev)]
        b_med = float(np.median(low_dev))
        b_mad = max(1.4826 * float(np.median(np.abs(low_dev - b_med))), 1e-6 * max(ref_amp, 1.0))
        adaptive = (dev > cfg.wander_rel_min * ref_amp) & (dev > b_med + cfg.wander_z * b_mad)
    else:
        adaptive = np.zeros(len(bins), bool)
    return good & ((dev > cfg.wander_rel * ref_amp) | adaptive)


def fit_trend(bins: pd.DataFrame, wander: np.ndarray, cfg: Config) -> dict:
    """Theil-Sen trend of baseline and log-amplitude over the clean bins."""
    trend = dict(flagged=False, evaluated=False)
    good = bins["amp"].notna().to_numpy() & ~np.asarray(wander, bool)
    if good.sum() < 15:
        return trend
    t_bin = bins["t"].to_numpy()[good]
    base = bins["baseline"].to_numpy()[good]
    amp = bins["amp"].to_numpy()[good]
    ref_amp = float(np.median(amp))
    if len(t_bin) > MAX_TREND_POINTS:
        # Theil-Sen is O(n^2) in memory, and neighbouring bins are strongly autocorrelated anyway:
        # aggregate consecutive bins so long recordings stay cheap (and p-values stay honest).
        grp = np.arange(len(t_bin)) // int(np.ceil(len(t_bin) / MAX_TREND_POINTS))
        agg = pd.DataFrame(dict(t=t_bin, b=base, a=amp)).groupby(grp).median()
        t_bin, base, amp = agg["t"].to_numpy(), agg["b"].to_numpy(), agg["a"].to_numpy()
    span = float(t_bin[-1] - t_bin[0])
    sl_b = stats.theilslopes(base, t_bin)[0]
    sl_a = stats.theilslopes(np.log(amp), t_bin)[0]
    p_b = float(stats.kendalltau(t_bin, base)[1])
    p_a = float(stats.kendalltau(t_bin, np.log(amp))[1])
    base_shift = float(sl_b * span / ref_amp)
    gain_change = float(np.expm1(sl_a * span))
    flag_b = abs(base_shift) >= cfg.trend_baseline_rel and p_b < cfg.trend_p
    flag_a = abs(gain_change) >= cfg.trend_amp_rel and p_a < cfg.trend_p
    trend.update(
        evaluated=True, baseline_shift_amplitudes=base_shift, baseline_slope_per_min=float(sl_b * 60),
        gain_change_frac=gain_change, p_baseline=p_b, p_gain=p_a, reference_amplitude=ref_amp,
        flagged=bool(flag_b or flag_a),
        reasons=[r for r, f in (("baseline shift", flag_b), ("gain change", flag_a)) if f])
    return trend


def detect_drift(x: np.ndarray, bp: np.ndarray, excluded: np.ndarray, fs: float, cfg: Config):
    """Baseline wander (segment level) and slow sensor drift (record level).

    Returns (wander_mask, trend_dict, bins_df).
    """
    n = len(x)
    B = max(1, int(round(cfg.drift_bin_s * fs)))
    wander = np.zeros(n, bool)
    bins = bin_stats(x, bp, excluded, fs, cfg)
    if len(bins) < 15:
        bins["wander"] = False
        return wander, dict(flagged=False, evaluated=False), bins
    wb = mark_wander(bins, cfg)
    bins["wander"] = wb
    for j in np.flatnonzero(wb):
        wander[j * B : (j + 1) * B] = True
    wander &= ~excluded
    return wander, fit_trend(bins, wb, cfg), bins
