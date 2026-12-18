import json

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import binary_dilation

from sqa import Config, audit, clean_signal, inject_artefacts, load_csv, regularise
from sqa.__main__ import main as cli_main

CASES = [("ecg", 250), ("ecg", 360), ("ppg", 125), ("ppg", 64)]


@pytest.mark.parametrize("kind,fs", CASES)
def test_clean_signal_passes(kind, fs):
    _, x = clean_signal(kind, 240, fs, seed=11)
    r = audit(x, fs, kind)
    assert r.summary["verdict"] == "PASS"
    assert r.summary["usable_fraction"] > 0.98
    assert not r.summary["drift_trend"]["flagged"]


@pytest.mark.parametrize("kind,fs", CASES)
@pytest.mark.parametrize("seed", [1, 2])
def test_injected_artefacts_are_found(kind, fs, seed):
    _, x = clean_signal(kind, 300, fs, seed=seed)
    xa, truth = inject_artefacts(x, fs, kind, seed=seed)
    r = audit(xa, fs, kind)
    ev = truth["events"]

    for _, e in ev.iterrows():
        a, b = int(e.start_s * fs), int(e.end_s * fs)
        if e.kind in ("dropout", "motion"):
            assert r.masks[e.kind][a:b].mean() > 0.85, f"{e.kind} at {e.start_s:.0f}s missed"
    # clipping is only visible where samples sit on the rail: require most events to be excluded
    clip_ev = ev[ev.kind == "clipping"]
    hit = [(~r.usable_mask[int(e.start_s * fs):int(e.end_s * fs)]).any() for _, e in clip_ev.iterrows()]
    assert np.mean(hit) >= 0.5

    anyT = truth["dropout"] | truth["clipping"] | truth["motion"]
    flagged = ~r.usable_mask
    near = binary_dilation(anyT, iterations=int(2 * fs))
    assert (flagged & near).sum() / flagged.sum() > 0.85, "too many flags away from real artefacts"
    assert r.summary["drift_trend"]["flagged"], "slow drift was injected"


def test_nan_and_timestamp_gaps_are_dropouts():
    fs = 100
    t, x = clean_signal("ecg", 60, fs, seed=5)
    keep = ~((t > 20) & (t < 23))                      # 3 s missing from the log
    xg, fs2 = regularise(t[keep], x[keep], fs)
    assert fs2 == fs
    r = audit(xg, fs, "ecg")
    gap = r.segments.query("kind == 'dropout' and detail.str.contains('gap')", engine="python")
    assert len(gap) == 1 and abs(gap.iloc[0].duration_s - 3.0) < 0.2


def test_constant_signal_fails_without_crashing():
    r = audit(np.ones(5000), 100, "ppg")
    assert r.summary["verdict"] == "FAIL"
    assert r.summary["usable_fraction"] == 0


def test_too_short_raises():
    with pytest.raises(ValueError):
        audit(np.random.randn(100), 100, "ecg")


def test_all_nan_does_not_crash():
    r = audit(np.full(3000, np.nan), 100, "ecg")
    assert r.summary["verdict"] == "FAIL"


def test_csv_with_timestamps(tmp_path):
    fs = 100
    t, x = clean_signal("ppg", 40, fs, seed=2)
    keep = ~((t > 10) & (t < 12))
    df = pd.DataFrame({"time_ms": t[keep] * 1000, "pleth": x[keep]})
    p = tmp_path / "rec.csv"
    df.to_csv(p, index=False)
    rec = load_csv(p, column="pleth", time_col="time_ms", time_unit="ms", fs=fs)
    assert rec.fs == fs and np.isnan(rec.x).sum() >= 190


def test_csv_needs_fs_or_time(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame({"v": np.arange(10.0)}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_csv(p)


def test_cli_and_json_report(tmp_path, capsys):
    fs = 125
    _, x = clean_signal("ppg", 60, fs, seed=4)
    csv = tmp_path / "ppg.csv"
    pd.DataFrame({"ppg": x}).to_csv(csv, index=False)
    out = tmp_path / "report.json"
    code = cli_main(["audit", str(csv), "--fs", "125", "--kind", "ppg", "--out", str(out)])
    assert code == 0 and "PASS" in capsys.readouterr().out
    rep = json.loads(out.read_text())
    assert rep["summary"]["verdict"] == "PASS" and "config" in rep


def test_threshold_is_configurable():
    _, x = clean_signal("ecg", 120, 250, seed=3)
    xa, _ = inject_artefacts(x, 250, "ecg", n_dropout=0, n_clip=0, n_motion=3, drift=False, seed=3)
    strict = audit(xa, 250, "ecg", Config(min_periodicity=0.9)).summary["artefact_fraction"]["motion"]
    lax = audit(xa, 250, "ecg", Config(min_periodicity=0.05, amp_z_high=50, max_hf_ratio=0.99)).summary["artefact_fraction"]["motion"]
    assert strict > lax


def test_invalid_fs_and_window_params_raise(tmp_path):
    _, x = clean_signal("ecg", 20, 100, seed=1)
    with pytest.raises(ValueError):
        audit(x, 0.0, "ecg")
    with pytest.raises(ValueError):
        audit(x, float("nan"), "ecg")
    res = audit(x, 100.0, "ecg")
    with pytest.raises(ValueError):
        res.usable_windows(window_s=0.0)
    with pytest.raises(ValueError):
        res.usable_windows(window_s=10.0, step_s=-1.0)
    with pytest.raises(ValueError):
        regularise(np.array([0.0, np.nan, 2.0]), np.array([1.0, 2.0, 3.0]), 100.0)
    p = tmp_path / "bad_fs.csv"
    pd.DataFrame({"v": x}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_csv(p, fs=0.0)
