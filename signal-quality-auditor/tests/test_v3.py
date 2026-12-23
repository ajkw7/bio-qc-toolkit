"""Tests for modality inference, >50% corruption, slow wander, partial-window motion,
auto-disconnect detection, and multi-channel auditing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sqa.__main__ import main
from sqa.audit import audit, audit_long, audit_multichannel
from sqa.detectors import Config, detect_accel_motion, detect_dropout_clipping, detect_modality, mark_wander
from sqa.io import load_csv, load_csv_multichannel, regularise
from sqa.synth import clean_signal


def test_detect_modality_and_mismatch_warning():
    fs = 250.0
    _, ecg = clean_signal("ecg", 30, fs, seed=1)
    _, ppg = clean_signal("ppg", 30, fs, seed=2)

    m_ecg = detect_modality(ecg, np.zeros(len(ecg), bool), fs)
    m_ppg = detect_modality(ppg, np.zeros(len(ppg), bool), fs)
    assert m_ecg["inferred"] == "ecg"
    assert m_ppg["inferred"] == "ppg"

    r_mis = audit(ecg, fs, kind="ppg")
    assert r_mis.summary["kind_check"]["mismatch"] is True
    assert r_mis.summary.get("warnings")

    r_auto = audit(ppg, fs, kind="auto")
    assert r_auto.kind == "ppg"
    assert r_auto.summary["kind_check"]["mismatch"] is False


def test_auto_detect_disconnect_classifies_unlisted_sentinel_as_dropout():
    fs = 125.0
    _, x = clean_signal("ppg", 120, fs, seed=3)
    for a, b in ((20, 22), (60, 62)):
        x[int(a * fs) : int(b * fs)] = -9999.0
    nan, flat, clip = detect_dropout_clipping(x, fs, Config(sentinel_values=()))
    assert not nan.any()
    assert flat[int(20 * fs) : int(22 * fs)].mean() > 0.9
    assert clip.sum() == 0


def test_slow_wander_below_half_amplitude_is_detected_without_clean_fp():
    import pandas as pd

    n_bins = 120
    t = np.arange(n_bins) * 2.0
    # Quiescent respiration ~0.04x amplitude, plus a 0.30x slow wander burst.
    base = 0.03 * np.sin(2 * np.pi * t / 20.0)
    base_wander = base.copy()
    base_wander[40:55] += 0.32
    bins_clean = pd.DataFrame(dict(t=t, baseline=base, amp=np.ones(n_bins), base_p05=base - 0.01, base_p95=base + 0.01))
    bins_w = pd.DataFrame(dict(t=t, baseline=base_wander, amp=np.ones(n_bins), base_p05=base_wander - 0.01, base_p95=base_wander + 0.01))
    cfg = Config()
    assert mark_wander(bins_clean, cfg).sum() == 0
    flagged = mark_wander(bins_w, cfg)
    assert flagged[40:55].mean() > 0.7


def test_partial_invalid_window_is_still_scored_for_motion():
    fs = 250.0
    _, x = clean_signal("ecg", 60, fs, seed=4)
    rng = np.random.default_rng(4)
    # Put 25% NaN + heavy motion inside 20-32s.
    x[int(20 * fs) : int(32 * fs)] += 3.0 * rng.normal(size=int(12 * fs))
    x[int(20 * fs) : int(21.2 * fs)] = np.nan
    x[int(24 * fs) : int(25.2 * fs)] = np.nan
    x[int(28 * fs) : int(29.2 * fs)] = np.nan
    r = audit(x, fs, "ecg")
    assert r.masks["motion"][int(21.5 * fs) : int(23.8 * fs)].mean() > 0.5


def test_accel_motion_handles_over_half_active_recording():
    fs = 50.0
    rng = np.random.default_rng(5)
    t = np.arange(int(100 * fs)) / fs
    acc = rng.normal(0, 0.02, size=(len(t), 3))
    # 65% of the recording is active.
    acc[int(15 * fs) : int(80 * fs)] += rng.normal(0, 0.8, size=(int(65 * fs), 3))
    mask, info = detect_accel_motion(acc, fs, len(t), fs, Config())
    assert info["evaluated"] is True
    assert mask[int(20 * fs) : int(75 * fs)].mean() > 0.8
    assert mask[: int(10 * fs)].mean() < 0.2


def test_audit_multichannel_recovers_usable_and_shared_artefact():
    fs = 250.0
    _, ch0 = clean_signal("ecg", 60, fs, seed=6)
    ch1 = ch0.copy()
    # Channel 0 drops out in 10-20s; channel 1 is clean there.
    ch0[int(10 * fs) : int(20 * fs)] = np.nan
    # Both channels drop out in 35-45s -> shared artefact.
    ch0[int(35 * fs) : int(45 * fs)] = np.nan
    ch1[int(35 * fs) : int(45 * fs)] = np.nan
    mc = audit_multichannel({"leadI": ch0, "leadII": ch1}, fs, kind="ecg")
    assert mc.best_channel == "leadII"
    assert mc.summary["any_usable_fraction"] > mc.channels["leadI"].summary["usable_fraction"]
    assert mc.shared_artefact_mask[int(36 * fs) : int(44 * fs)].mean() > 0.9
    assert mc.shared_artefact_mask[int(11 * fs) : int(19 * fs)].mean() < 0.1
    assert "summary" in mc.to_dict()


@pytest.mark.parametrize("fs", [300, 360, 512, 700, 800])
@pytest.mark.parametrize("dropout", [False, True])
def test_rate_and_gaps_survive_millisecond_rounding(fs, dropout):
    n = fs * 120
    t = np.round((np.arange(n) / fs + 0.4321) * 1000) / 1000
    keep = np.ones(n, bool)
    if dropout:
        keep[40 * fs:40 * fs + 2 * fs] = False           # 2 s lost
        keep[[10 * fs, 70 * fs, 70 * fs + 1]] = False    # and a few single samples
    x, est = regularise(t[keep], np.arange(n, dtype=float)[keep])
    assert est == pytest.approx(fs, rel=1e-4)
    # Every sample is back in its own slot and exactly the lost ones are NaN.
    want = np.where(keep, np.arange(n), np.nan)
    np.testing.assert_array_equal(x, want)
    np.testing.assert_array_equal(regularise(t[keep], np.arange(n, dtype=float)[keep], fs)[0], want)


@pytest.mark.parametrize("fs", [500, 600, 700, 800, 900])
@pytest.mark.parametrize("give_fs", [False, True])
def test_jittered_millisecond_timestamps_leave_only_the_real_gaps(fs, give_fs):
    n = fs * 60
    rng = np.random.default_rng(fs)
    t = np.round((np.arange(n) / fs + 0.4321 + rng.normal(0, 1e-4, n)) * 1000) / 1000
    y = np.arange(n, dtype=float)
    x, est = regularise(t, y, fs if give_fs else None)
    assert est == pytest.approx(fs, rel=1e-4) and len(x) == n and not np.isnan(x).any()

    keep = np.ones(n, bool)
    keep[20 * fs:22 * fs] = False                            # 2 s lost
    keep[[10 * fs, 30 * fs, 30 * fs + 1, 40 * fs]] = False   # and a few single samples
    x, est = regularise(t[keep], y[keep], fs if give_fs else None)
    assert est == pytest.approx(fs, rel=1e-4) and len(x) == n
    # As many slots are empty as samples were lost, each within a slot of where it was lost.
    missing = np.flatnonzero(np.isnan(x))
    assert len(missing) == (~keep).sum()
    assert np.abs(missing - np.flatnonzero(~keep)).max() <= 1


def test_repeated_row_does_not_hide_a_lost_sample():
    t = np.delete(np.arange(1000) / 500, 501)
    t = np.insert(t, 500, t[500])    # sample 500 logged twice, sample 501 lost
    x, _ = regularise(t, np.ones(len(t)), 500)
    assert np.flatnonzero(np.isnan(x)).tolist() == [501]


def test_dropped_samples_are_not_read_as_a_lower_rate():
    keep = np.random.default_rng(0).random(60_000) > 0.05    # 1000 Hz, 5% of samples lost at random
    x, fs = regularise(np.flatnonzero(keep) / 1000, np.ones(keep.sum()))
    assert fs == pytest.approx(1000) and np.isnan(x).sum() == (~keep)[: len(x)].sum()


def test_timestamps_too_coarse_for_the_rate_are_rejected():
    t = np.floor(np.arange(5000) / 250)    # 250 Hz logged in whole seconds
    with pytest.raises(ValueError, match="provide fs"):
        regularise(t, np.ones(5000))


def test_time_column_is_not_audited_as_the_signal(tmp_path):
    t, x = clean_signal("ecg", 30, 250, seed=1)
    p = tmp_path / "a.csv"
    for name, stamp in (("time_ms", t * 1000), ("clock", t), ("Time (s)", np.r_[t[:100], t[:-100]])):
        pd.DataFrame({name: stamp, "lead": x, "lead2": x}).to_csv(p, index=False)
        assert load_csv(p, fs=250).channel == "lead"
        assert list(load_csv_multichannel(p, fs=250).channels) == ["lead", "lead2"]
    pd.DataFrame({"time": t}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="no numeric signal column"):
        load_csv(p, fs=250)


def test_cli_shows_kind_mismatch_and_batch_exit_code(tmp_path, capsys):
    _, x = clean_signal("ppg", 60, 125, seed=1)
    p = tmp_path / "a.csv"
    pd.DataFrame({"v": x}).to_csv(p, index=False)
    main(["audit", str(p), "--fs", "125", "--kind", "ecg"])
    assert "WARNING: declared kind='ecg' but signal resembles 'ppg'" in capsys.readouterr().out
    long = audit_long(np.tile(x, 4), 125, "ecg", chunk_s=60.0)
    assert long.summary["kind_check"]["mismatch"] and "'ppg'" in long.summary["warnings"][0]

    batch = ["batch", str(tmp_path), "--fs", "125", "--kind"]
    assert main([*batch, "ppg"]) == 0
    main([*batch, "ecg"])
    assert "resembles 'ppg'" in capsys.readouterr().out
    pd.DataFrame({"v": np.ones(2000)}).to_csv(tmp_path / "flat.csv", index=False)
    assert main([*batch, "ppg"]) == 2
