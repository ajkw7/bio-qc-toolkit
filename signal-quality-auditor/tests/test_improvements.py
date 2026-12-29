"""Regression and feature tests for signal-processing, IO, chunking, CLI, and app improvements."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sqa import (
    Config,
    audit,
    audit_folder,
    audit_long,
    clean_signal,
    load_csv,
    regularise,
    synth_accel,
)
from sqa.__main__ import main as cli_main
from sqa.detectors import detect_accel_motion
from sqa.tune import synthetic_cases, tune


def test_hf_noise_detected_on_raw_signal_ecg_and_ppg():
    # ECG (>40 Hz EMG / mains hum)
    fs = 250
    t, x = clean_signal("ecg", 60, fs, seed=1)
    rng = np.random.default_rng(10)
    span = (t >= 20) & (t < 30)
    x[span] += 1.5 * rng.standard_normal(span.sum())
    r = audit(x, fs, "ecg")
    assert r.masks["motion"][span].mean() > 0.8
    assert "high-frequency noise" in " ".join(r.segments.query("kind == 'motion'")["detail"])

    # PPG (>10 Hz noise)
    fs_p = 125
    tp, xp = clean_signal("ppg", 60, fs_p, seed=2)
    span_p = (tp >= 25) & (tp < 35)
    xp[span_p] += 0.8 * np.sin(2 * np.pi * 22.0 * tp[span_p])
    rp = audit(xp, fs_p, "ppg")
    assert rp.masks["motion"][span_p].mean() > 0.8
    assert "high-frequency noise" in " ".join(rp.segments.query("kind == 'motion'")["detail"])


def test_accel_nan_gaps_do_not_trigger_false_motion():
    fs = 100
    n = 60 * fs
    acc = np.column_stack([np.zeros(n), np.zeros(n), np.ones(n)])
    acc[20 * fs : 23 * fs, :] = np.nan
    mask, info = detect_accel_motion(acc, fs, n, fs, Config())
    assert info["evaluated"]
    assert mask[20 * fs : 23 * fs].sum() == 0
    assert mask.sum() == 0


@pytest.mark.parametrize("accel_fs", [50.0, 62.5, 31.25, 100 / 3])
def test_accel_motion_stays_aligned_when_hop_is_not_a_whole_number_of_samples(accel_fs):
    fs, dur = 100, 1200
    ta = np.arange(int(dur * accel_fs)) / accel_fs
    acc = np.random.default_rng(0).normal(0, 0.01, (len(ta), 3))
    moving = (ta >= 1100) & (ta < 1110)
    acc[moving] += np.random.default_rng(1).normal(0, 0.5, (moving.sum(), 3))
    mask, _ = detect_accel_motion(acc, accel_fs, dur * fs, fs, Config())
    t = np.arange(dur * fs) / fs
    assert mask[(t >= 1100) & (t < 1110)].mean() > 0.95
    assert not mask[(t < 1097) | (t > 1113)].any()


def test_accel_pure_rotation_is_detected():
    fs = 50
    n = 60 * fs
    t = np.arange(n) / fs
    acc = np.column_stack([np.zeros(n), np.zeros(n), np.ones(n)])
    rot = (t >= 25) & (t < 30)
    angle = 1.2 * np.sin(2 * np.pi * 1.5 * t[rot])
    acc[rot, 0] = np.sin(angle)
    acc[rot, 2] = np.cos(angle)
    # Verify Euclidean norm is still 1g everywhere
    assert np.allclose(np.linalg.norm(acc, axis=1), 1.0)
    mask, info = detect_accel_motion(acc, fs, n, fs, Config())
    assert info["evaluated"]
    assert mask[rot].mean() > 0.8
    assert mask[(t < 22) | (t > 33)].sum() == 0


def test_cadence_locked_periodic_motion_is_flagged():
    fs = 125
    t, x = clean_signal("ppg", 120, fs, seed=3)
    span = (t >= 45) & (t < 65)
    # 1.8 Hz sinusoidal motion (~108 bpm) overriding PPG
    x[span] = 1.0 + 1.2 * np.sin(2 * np.pi * 1.8 * t[span])
    r = audit(x, fs, "ppg")
    assert r.masks["motion"][span].mean() > 0.75


def test_heavy_artefact_record_still_flags_amplitude_outliers():
    fs = 125
    t, x = clean_signal("ppg", 120, fs, seed=4)
    rng = np.random.default_rng(4)
    # Corrupt >55% of the recording with motion & large amplitude
    x[: 70 * fs] += 2.5 * rng.standard_normal(70 * fs)
    r = audit(x, fs, "ppg")
    assert r.masks["motion"][: 70 * fs].mean() > 0.85
    assert r.masks["motion"][75 * fs :].mean() < 0.15


def test_fast_baseline_wander_between_025_and_05_hz():
    fs = 125
    t, x = clean_signal("ppg", 120, fs, seed=5)
    # Clean signal has 0.25 Hz respiration of 0.05 amplitude -> should pass
    r_clean = audit(x, fs, "ppg")
    assert r_clean.masks["drift"].sum() == 0

    # Inject 0.35 Hz baseline wander (1.0x amplitude) that averages out in 2 s medians
    span = (t >= 40) & (t < 60)
    x[span] += 1.0 * np.sin(2 * np.pi * 0.35 * t[span])
    r = audit(x, fs, "ppg")
    assert r.masks["drift"][span].mean() > 0.5


def test_audit_long_preserves_accel_stats_and_boundary_events():
    fs = 100
    t, x = clean_signal("ecg", 120, fs, seed=6)
    # Place dropout across the 60 s chunk boundary
    x[59 * fs : 62 * fs] = np.nan
    motion_truth = (t >= 20) & (t < 28)
    x[motion_truth] += 1.5 * np.random.default_rng(6).standard_normal(motion_truth.sum())
    acc = synth_accel(motion_truth, fs, 50.0, seed=6)

    res = audit_long(x, fs, "ecg", chunk_s=60.0, accel=acc, accel_fs=50.0)
    assert res.masks["dropout"][59 * fs : 62 * fs].all()
    drop_segs = res.segments.query("kind == 'dropout'")
    assert len(drop_segs) == 1 and abs(drop_segs.iloc[0]["duration_s"] - 3.0) < 0.2
    assert "accelerometer" in res.summary
    assert res.summary["accelerometer"]["evaluated"]
    assert res.summary["accelerometer"]["signal_motion_given_accel"] > 0.5
    assert res.summary["accelerometer"]["accel_given_signal_motion"] > 0.5


def test_regularise_edge_cases_and_iso8601_csv(tmp_path):
    # Duplicate timestamps should not divide by zero
    t_dup = np.array([0.0, 0.0, 0.01, 0.02, 0.03])
    x_dup = np.array([1.0, 3.0, 2.0, 4.0, 5.0])
    xg, fs = regularise(t_dup, x_dup)
    assert fs == pytest.approx(100.0) and xg[0] == pytest.approx(2.0)

    # Collided NaN must not overwrite finite value
    t_col = np.array([0.0, 0.0, 0.01, 0.02])
    x_col = np.array([1.5, np.nan, 2.0, 3.0])
    xg2, _ = regularise(t_col, x_col, fs=100.0)
    assert xg2[0] == pytest.approx(1.5)

    # Huge outlier timestamp raises ValueError instead of OOM
    with pytest.raises(ValueError, match="exceeds limit"):
        regularise(np.array([0.0, 0.01, 1e8]), np.array([1.0, 2.0, 3.0]), fs=100.0)

    # ISO-8601 timestamps in CSV
    fs_iso = 100
    t, x = clean_signal("ppg", 30, fs_iso, seed=7)
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=len(t), freq="10ms")
    mask = ~((t >= 10) & (t < 12))
    df = pd.DataFrame({"timestamp": ts[mask].astype(str), "ppg": x[mask]})
    p = tmp_path / "iso.csv"
    df.to_csv(p, index=False)
    rec = load_csv(p, column="ppg", time_col="timestamp")
    assert rec.fs == pytest.approx(100.0)
    assert np.isnan(rec.x).sum() >= 190


def test_config_for_kind_batch_accel_and_tune_val(tmp_path):
    assert Config.for_kind("ecg").max_hf_ratio == 0.25
    assert Config.for_kind("ppg").max_hf_ratio == 0.15
    with pytest.raises(ValueError):
        Config.for_kind("eeg")

    fs = 100
    _, x = clean_signal("ecg", 40, fs, seed=8)
    df = pd.DataFrame({"ecg": x, "ax": 0.0, "ay": 0.0, "az": 1.0})
    df.to_csv(tmp_path / "rec1.csv", index=False)
    res_df = audit_folder(tmp_path, "ecg", fs=fs, accel_cols=["ax", "ay", "az"])
    assert res_df["verdict"].tolist() == ["PASS"]

    out_csv = tmp_path / "batch.csv"
    code = cli_main([
        "batch", str(tmp_path), "--kind", "ecg", "--fs", str(fs),
        "--accel-cols", "ax", "ay", "az", "--preset", "--out", str(out_csv),
    ])
    assert code == 0 and out_csv.exists()

    train_c = synthetic_cases("ecg", seeds=[1, 2], duration_s=90)
    val_c = synthetic_cases("ecg", seeds=[3], duration_s=90)
    poor = Config(min_beat_corr=0.0, amp_z_high=8.0, min_periodicity=0.05)
    best, table = tune(train_c, base=poor, grid={"min_beat_corr": [0.6, 0.8]},
                       passes=1, val_cases=val_c)
    assert "val_fbeta" in table.columns and np.isfinite(table.loc[0, "val_fbeta"])
    assert best.min_beat_corr >= 0.6


def test_app_short_recording_does_not_crash():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    at = AppTest.from_file(app_path, default_timeout=120).run()
    assert not at.exception
    # Verify max_hf_ratio slider is exposed in sidebar
    assert any("high-frequency" in s.label.lower() for s in at.sidebar.slider)
