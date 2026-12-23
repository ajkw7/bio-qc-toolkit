"""Orchestration: run every detector, merge results, grade the recording."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .detectors import (
    KINDS,
    Config,
    _detect_motion,
    bandpass,
    detect_accel_motion,
    detect_drift,
    detect_dropout_clipping,
    detect_modality,
    fill_invalid,
    fit_trend,
    merge_close,
    runs,
)

ARTEFACT_KINDS = ("dropout", "clipping", "motion", "drift")
SEG_COLS = ["kind", "detail", "start_s", "end_s", "duration_s", "start_idx", "end_idx"]
MOTION_LABELS = (("shape", "distorted beat shape"), ("periodicity", "irregular rhythm"),
                 ("amplitude", "large amplitude"), ("hf_noise", "high-frequency noise"),
                 ("accelerometer", "accelerometer activity"))


@dataclass
class AuditResult:
    kind: str
    fs: float
    n: int
    masks: dict                      # kind -> bool array (dropout, clipping, motion, drift)
    segments: pd.DataFrame           # one row per artefact segment (+ record-level trend row)
    clean: pd.DataFrame              # clean stretches long enough to analyse
    windows: pd.DataFrame            # per-window motion features
    bins: pd.DataFrame               # per-bin baseline / amplitude
    summary: dict
    config: Config = field(repr=False, default_factory=Config)

    @property
    def duration_s(self) -> float:
        return self.n / self.fs

    @property
    def usable_mask(self) -> np.ndarray:
        return ~np.any([self.masks[k] for k in ARTEFACT_KINDS], axis=0)

    # ---- gating helpers ---------------------------------------------------------
    def apply_mask(self, x, kinds=ARTEFACT_KINDS, fill=np.nan) -> np.ndarray:
        """Copy of ``x`` with samples flagged as any of ``kinds`` replaced by ``fill`` (NaN)."""
        x = np.asarray(x, float)
        if len(x) != self.n:
            raise ValueError("x must be the same signal that was audited")
        bad = np.any([self.masks[k] for k in kinds], axis=0)
        out = x.copy()
        out[bad] = fill
        return out

    def clean_chunks(self, x, min_s: float | None = None):
        """Yield ``(start_s, samples)`` for every clean stretch of at least ``min_s`` seconds."""
        x = np.asarray(x, float)
        min_s = self.config.min_clean_s if min_s is None else min_s
        for r in self.clean.itertuples():
            if r.duration_s >= min_s:
                yield r.start_s, x[r.start_idx : r.end_idx]

    def usable_windows(self, window_s: float = 30.0, step_s: float | None = None, min_usable: float = 0.9) -> pd.DataFrame:
        """Fixed-length analysis windows with their usable fraction, e.g. for 30 s HRV epochs."""
        step = window_s if step_s is None else step_s
        if not np.isfinite(window_s) or window_s <= 0:
            raise ValueError(f"window_s must be positive, got {window_s}")
        if not np.isfinite(step) or step <= 0:
            raise ValueError(f"step_s must be positive, got {step}")
        W, S = int(round(window_s * self.fs)), int(round(step * self.fs))
        if W <= 0 or S <= 0:
            raise ValueError(f"window_s ({window_s}) and step_s ({step}) must be at least 1 sample at fs={self.fs}")
        if self.n < W:
            return pd.DataFrame(columns=["start_s", "end_s", "usable_fraction", "ok"])
        cs = np.concatenate(([0], np.cumsum(self.usable_mask)))
        st = np.arange(0, self.n - W + 1, S)
        frac = (cs[st + W] - cs[st]) / W
        return pd.DataFrame(dict(start_s=st / self.fs, end_s=(st + W) / self.fs, usable_fraction=frac,
                                 ok=frac >= min_usable))

    def to_dict(self) -> dict:
        return dict(summary=self.summary, segments=self.segments.to_dict("records"),
                    clean_segments=self.clean.to_dict("records"), config=self.config.to_dict())


# ---------------------------------------------------------------------------
def _segments(mask, fs, kind, detail, merge_gap=0, blocked=None):
    m = merge_close(mask, merge_gap, blocked=blocked) if merge_gap else mask
    s, e = runs(m)
    return [dict(kind=kind, detail=detail(a, b) if callable(detail) else detail,
                 start_s=a / fs, end_s=b / fs, duration_s=(b - a) / fs, start_idx=int(a), end_idx=int(b))
            for a, b in zip(s, e)]


def _trend_row(trend, n, fs):
    return dict(kind="drift", detail="slow trend: " + " + ".join(trend["reasons"]), start_s=0.0, end_s=n / fs,
                duration_s=n / fs, start_idx=0, end_idx=n)


def _finalise(kind, fs, n, masks, seg, windows, bins, trend, cfg, accel_info=None) -> AuditResult:
    seg = seg.sort_values(["start_s", "kind"]).reset_index(drop=True)
    usable = ~np.any([masks[k] for k in ARTEFACT_KINDS], axis=0)
    s, e = runs(usable)
    keep = [(a, b) for a, b in zip(s, e) if (b - a) / fs >= cfg.min_clean_s]
    clean = pd.DataFrame(
        [dict(start_s=a / fs, end_s=b / fs, duration_s=(b - a) / fs, start_idx=int(a), end_idx=int(b)) for a, b in keep],
        columns=["start_s", "end_s", "duration_s", "start_idx", "end_idx"])
    usable_frac = float(usable.mean())
    analysable = float(clean["duration_s"].sum() / (n / fs)) if len(clean) else 0.0
    if usable_frac >= cfg.pass_usable and not trend.get("flagged"):
        verdict = "PASS"
    elif usable_frac < cfg.fail_usable or analysable < 0.3:
        verdict = "FAIL"
    else:
        verdict = "REVIEW"
    summary = dict(
        verdict=verdict, kind=kind, fs=fs, duration_s=n / fs, usable_fraction=usable_frac,
        analysable_fraction=analysable,
        longest_clean_s=float(clean["duration_s"].max()) if len(clean) else 0.0,
        artefact_fraction={k: float(masks[k].mean()) for k in ARTEFACT_KINDS},
        n_segments={k: int((seg["kind"] == k).sum()) for k in ARTEFACT_KINDS},
        drift_trend=trend, motion_windows_scored=int(len(windows)))
    if accel_info is not None:
        summary["accelerometer"] = accel_info
    return AuditResult(kind, fs, n, masks, seg, clean, windows, bins, summary, cfg)


def _audit(x, fs: float, kind: str = "ecg", cfg: Config | None = None, accel=None, accel_fs: float | None = None):
    if kind != "auto" and kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS} or 'auto'")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"sampling rate fs must be positive, got {fs}")
    cfg = cfg or Config()
    x = np.asarray(x, float)
    n = len(x)
    if n < int(5 * fs):
        raise ValueError("Need at least 5 s of signal to audit.")

    nan, flat, clip = detect_dropout_clipping(x, fs, cfg)
    bad = nan | flat | clip
    mod = detect_modality(x, bad, fs)
    declared_kind = kind
    if kind == "auto":
        kind = mod["inferred"] if mod["inferred"] in KINDS else "ecg"
    kind_check = dict(
        declared=declared_kind,
        inferred=mod["inferred"],
        confidence=mod["confidence"],
        mismatch=(declared_kind != "auto" and mod["inferred"] in KINDS and mod["inferred"] != declared_kind and mod["confidence"] >= 0.7),
    )
    xf = fill_invalid(x, bad)
    motion, low_amp, reasons, windows, amp_src = _detect_motion(xf, bad, fs, kind, cfg)
    low_amp &= ~bad
    motion &= ~bad

    accel_info = None
    am = None
    sig_motion = motion.copy()
    if accel is not None:
        am, accel_info = detect_accel_motion(accel, accel_fs or fs, n, fs, cfg)
        am &= ~bad & ~low_amp
        if accel_info.get("evaluated"):
            accel_info["signal_motion_given_accel"] = float((sig_motion & am).sum() / max(am.sum(), 1))
            accel_info["accel_given_signal_motion"] = float((sig_motion & am).sum() / max(sig_motion.sum(), 1))
        reasons["accelerometer"] = am
        if cfg.accel_mode == "flag":
            motion |= am
    reasons.setdefault("accelerometer", np.zeros(n, bool))

    if amp_src is None:
        amp_src = bandpass(xf, fs, 0.5, 40.0 if kind == "ecg" else 8.0)
    wander, trend, bins = detect_drift(x, amp_src, bad | motion | low_amp, fs, cfg)

    masks = dict(dropout=nan | flat | low_amp, clipping=clip, motion=motion, drift=wander)
    taken = np.zeros(n, bool)
    for k in ARTEFACT_KINDS:                      # mutually exclusive, in priority order
        masks[k] = masks[k] & ~taken
        taken |= masks[k]

    g = int(round(cfg.merge_gap_s * fs))
    other = lambda k: np.any([masks[m] for m in ARTEFACT_KINDS if m != k], axis=0)
    drop_nan = nan & masks["dropout"]
    drop_flat = flat & ~nan & masks["dropout"]
    drop_low = low_amp & ~nan & ~flat & masks["dropout"]
    blk_drop = other("dropout")
    rows = []
    rows += _segments(drop_nan, fs, "dropout", "NaN / timestamp gap", g, blk_drop | drop_flat | drop_low)
    rows += _segments(drop_flat, fs, "dropout", "flatline (constant value)", g, blk_drop | drop_nan | drop_low)
    rows += _segments(drop_low, fs, "dropout", "very low amplitude (lost contact?)", g, blk_drop | drop_nan | drop_flat)
    rows += _segments(masks["clipping"], fs, "clipping", "samples pinned at a rail level",
                      int(round(cfg.clip_merge_s * fs)), other("clipping"))

    def motion_detail(a, b):
        why = [lab for key, lab in MOTION_LABELS if reasons[key][a:b].any()]
        return ", ".join(why) or "motion"

    rows += _segments(masks["motion"], fs, "motion", motion_detail, g, other("motion"))
    rows += _segments(masks["drift"], fs, "drift", "fast baseline wander", g, other("drift"))
    if trend.get("flagged"):
        rows.append(_trend_row(trend, n, fs))
    seg = pd.DataFrame(rows, columns=SEG_COLS)
    res = _finalise(kind, fs, n, masks, seg, windows, bins, trend, cfg, accel_info)
    res.summary["kind_check"] = kind_check
    if kind_check["mismatch"]:
        res.summary.setdefault("warnings", []).append(
            f"declared kind={declared_kind!r} but signal resembles {mod['inferred']!r} (confidence={mod['confidence']:.2f})"
        )
    return res, am, sig_motion


def audit(x, fs: float, kind: str = "ecg", cfg: Config | None = None, accel=None, accel_fs: float | None = None) -> AuditResult:
    """Audit one channel. ``x`` may contain NaN (treated as dropout).

    ``accel`` is an optional accelerometer (1-D magnitude or (n, 3)) sampled at ``accel_fs``
    (default: same as ``fs``). With ``cfg.accel_mode == "flag"`` its activity counts as motion.
    """
    return _audit(x, fs, kind, cfg, accel, accel_fs)[0]


def audit_long(x, fs: float, kind: str = "ecg", cfg: Config | None = None, chunk_s: float = 1800.0,
               accel=None, accel_fs: float | None = None) -> AuditResult:
    """Audit multi-hour recordings in overlapped chunks to bound memory; results are stitched together.

    Each chunk is padded on both sides so filter edge transients and chunk-boundary events are
    avoided; segments that touch a chunk boundary are merged and the slow-drift trend is fitted
    once over the bins of the whole record.
    """
    cfg = cfg or Config()
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"sampling rate fs must be positive, got {fs}")
    if chunk_s < max(10.0, 2 * cfg.win_s):
        raise ValueError(f"chunk_s must be at least {max(10.0, 2 * cfg.win_s):g} s, got {chunk_s}")
    x = np.asarray(x, float)
    n = len(x)
    k = max(1, int(np.ceil(n / (chunk_s * fs))))
    if k == 1:
        return audit(x, fs, kind, cfg, accel, accel_fs)
    edges = np.linspace(0, n, k + 1).astype(int)
    pad = int(round(min(max(cfg.wander_ref_s, 30.0), chunk_s / 4.0) * fs))
    afs = accel_fs or fs
    masks = {m: np.zeros(n, bool) for m in ARTEFACT_KINDS}
    am_all = np.zeros(n, bool) if accel is not None else None
    sig_mot_all = np.zeros(n, bool) if accel is not None else None
    segs, wins, bins_l = [], [], []
    acc_stats = []
    checks = []
    for a, b in zip(edges[:-1], edges[1:]):
        pa, pb = max(0, a - pad), min(n, b + pad)
        acc = None
        if accel is not None:
            acc = np.asarray(accel)[int(round(pa / fs * afs)) : int(round(pb / fs * afs))]
        r, am, sig_mot = _audit(x[pa:pb], fs, kind, cfg, acc, afs)
        checks.append(r.summary["kind_check"])
        ca, cb = a - pa, b - pa
        for m in ARTEFACT_KINDS:
            masks[m][a:b] = r.masks[m][ca:cb]
        if am_all is not None and am is not None:
            am_all[a:b] = am[ca:cb]
            sig_mot_all[a:b] = (sig_mot & ~r.masks["dropout"] & ~r.masks["clipping"])[ca:cb]

        sg = r.segments[~r.segments["detail"].str.startswith("slow trend")].copy()
        if len(sg):
            sg["start_idx"] = sg["start_idx"].clip(lower=ca)
            sg["end_idx"] = sg["end_idx"].clip(upper=cb)
            sg = sg[sg["end_idx"] > sg["start_idx"]].copy()
            if len(sg):
                sg["start_idx"] += pa
                sg["end_idx"] += pa
                sg["start_s"] = sg["start_idx"] / fs
                sg["end_s"] = sg["end_idx"] / fs
                sg["duration_s"] = sg["end_s"] - sg["start_s"]
                segs.append(sg)
        if len(r.windows):
            w = r.windows.copy()
            w["start"] += pa
            w["t"] += pa / fs
            w = w[(w["start"] >= a) & (w["start"] < b)]
            if len(w):
                wins.append(w)
        if len(r.bins):
            bn = r.bins.copy()
            bn["t"] += pa / fs
            bn = bn[(bn["t"] >= a / fs) & (bn["t"] < b / fs)]
            if len(bn):
                bins_l.append(bn)
        if "accelerometer" in r.summary:
            acc_stats.append(r.summary["accelerometer"])

    seg = pd.concat(segs, ignore_index=True).sort_values(["kind", "start_s", "end_s"]) if segs else pd.DataFrame(columns=SEG_COLS)
    merged = []
    for row in seg.to_dict("records"):
        gap = cfg.clip_merge_s if row["kind"] == "clipping" else cfg.merge_gap_s
        if (merged and merged[-1]["kind"] == row["kind"]
                and row["start_s"] - merged[-1]["end_s"] <= gap + 1e-9
                and (row["kind"] != "dropout" or merged[-1]["detail"] == row["detail"])):
            merged[-1]["end_s"] = max(merged[-1]["end_s"], row["end_s"])
            merged[-1]["end_idx"] = max(merged[-1]["end_idx"], row["end_idx"])
            merged[-1]["duration_s"] = merged[-1]["end_s"] - merged[-1]["start_s"]
            if row["kind"] == "motion" and merged[-1]["detail"] != row["detail"]:
                parts = {p.strip() for p in merged[-1]["detail"].split(",") + row["detail"].split(",") if p.strip()}
                ordered = [lab for _, lab in MOTION_LABELS if lab in parts]
                merged[-1]["detail"] = ", ".join(ordered) or merged[-1]["detail"]
        else:
            merged.append(row)
    bins = pd.concat(bins_l, ignore_index=True) if bins_l else pd.DataFrame(columns=["t", "baseline", "amp"])
    wb = bins["wander"].fillna(False).to_numpy(bool) if "wander" in bins else np.zeros(len(bins), bool)
    trend = fit_trend(bins, wb, cfg)
    if trend.get("flagged"):
        merged.append(_trend_row(trend, n, fs))
    seg = pd.DataFrame(merged, columns=SEG_COLS)
    windows = pd.concat(wins, ignore_index=True) if wins else pd.DataFrame()
    info = None
    if acc_stats:
        eval_stats = [s for s in acc_stats if s.get("evaluated")]
        if eval_stats:
            weights = np.array([max(1, s.get("n_eval_bins", 1)) for s in eval_stats], float)
            active_frac = float(np.average([s["active_fraction"] for s in eval_stats], weights=weights))
            info = dict(
                active_fraction=active_frac,
                evaluated=True,
                signal_motion_given_accel=float((sig_mot_all & am_all).sum() / max(am_all.sum(), 1)),
                accel_given_signal_motion=float((sig_mot_all & am_all).sum() / max(sig_mot_all.sum(), 1)),
            )
        else:
            info = dict(active_fraction=0.0, evaluated=False)
    res = _finalise(kind, fs, n, masks, seg, windows, bins, trend, cfg, info)
    odd = [c for c in checks if c["mismatch"]]
    best = max(odd or checks, key=lambda c: c["confidence"])
    res.summary["kind_check"] = dict(best, mismatch=len(odd) > len(checks) / 2)
    if res.summary["kind_check"]["mismatch"]:
        res.summary.setdefault("warnings", []).append(
            f"declared kind={best['declared']!r} but signal resembles {best['inferred']!r} in {len(odd)} of {len(checks)} chunks"
        )
    return res


@dataclass
class MultiChannelAuditResult:
    channels: dict[str, AuditResult]
    any_usable_mask: np.ndarray
    all_usable_mask: np.ndarray
    shared_artefact_mask: np.ndarray
    best_channel: str
    summary: dict

    def to_dict(self) -> dict:
        return dict(
            summary=self.summary,
            channels={name: r.summary for name, r in self.channels.items()},
        )


def audit_multichannel(signals: dict[str, np.ndarray] | np.ndarray, fs: float,
                       kind: str | dict[str, str] = "ecg", cfg: Config | None = None,
                       chunk_s: float = 1800.0, accel=None, accel_fs: float | None = None) -> MultiChannelAuditResult:
    """Audit multiple synchronous channels and compute cross-channel usability/consensus."""
    if isinstance(signals, np.ndarray):
        arr = np.asarray(signals, float)
        if arr.ndim != 2:
            raise ValueError("2-D array expected for multi-channel signals")
        ch_map = {f"ch{i}": arr[:, i] for i in range(arr.shape[1])}
    else:
        ch_map = {k: np.asarray(v, float) for k, v in signals.items()}
    if not ch_map:
        raise ValueError("at least one channel is required")

    results: dict[str, AuditResult] = {}
    usable_stack = []
    for name, sig in ch_map.items():
        ch_kind = kind[name] if isinstance(kind, dict) else kind
        r = audit_long(sig, fs, ch_kind, cfg, chunk_s, accel, accel_fs)
        results[name] = r
        usable_stack.append(r.usable_mask)

    stack = np.vstack(usable_stack)
    any_usable = stack.any(axis=0)
    all_usable = stack.all(axis=0)
    artefact_count = (~stack).sum(axis=0)
    shared_artefact = artefact_count >= min(2, stack.shape[0])
    best_channel = max(results, key=lambda name: results[name].summary["usable_fraction"])
    any_frac = float(any_usable.mean())
    verdict = "PASS" if any_frac >= (cfg.pass_usable if cfg else 0.90) else ("FAIL" if any_frac < (cfg.fail_usable if cfg else 0.60) else "REVIEW")
    summary = dict(
        verdict=verdict,
        n_channels=len(results),
        best_channel=best_channel,
        any_usable_fraction=any_frac,
        all_usable_fraction=float(all_usable.mean()),
        shared_artefact_fraction=float(shared_artefact.mean()),
    )
    return MultiChannelAuditResult(results, any_usable, all_usable, shared_artefact, best_channel, summary)
