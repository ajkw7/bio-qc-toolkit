import numpy as np
import pandas as pd
import pytest
from scipy import signal

from sqa import (
    Config,
    audit,
    audit_folder,
    audit_long,
    audit_many,
    clean_signal,
    inject_artefacts,
    load_csv,
    synth_accel,
)
from sqa.__main__ import main as cli_main
from sqa.benchmark import mix_noise, score
from sqa.tune import evaluate, synthetic_cases, tune
from sqa.validate import main as validate_main

CASES = [("ecg", 250), ("ecg", 360), ("ppg", 125), ("ppg", 64)]


# ---- beat-shape SQI ---------------------------------------------------------------
@pytest.mark.parametrize("kind,fs", [("ecg", 250), ("ecg", 360), ("ppg", 125)])
def test_arrhythmia_is_not_flagged_as_motion(kind, fs):
    _, x = clean_signal(kind, 240, fs, seed=2, arrhythmia=True)
    on = audit(x, fs, kind).summary["usable_fraction"]
    off = audit(x, fs, kind, Config(use_beat_sqi=False)).summary["usable_fraction"]
    assert on >= 0.95
    assert on > off + 0.05, "beat-shape scoring should remove autocorrelation false alarms"


def test_artefacts_still_found_under_arrhythmia():
    fs = 250
    _, x = clean_signal("ecg", 300, fs, seed=4, arrhythmia=True)
    xa, truth = inject_artefacts(x, fs, "ecg", n_dropout=2, n_clip=0, n_motion=4, seed=4)
    r = audit(xa, fs, "ecg")
    for _, e in truth["events"].iterrows():
        a, b = int(e.start_s * fs), int(e.end_s * fs)
        assert r.masks[e.kind][a:b].mean() > 0.85


# ---- clipping vs dropout --------------------------------------------------------
@pytest.mark.parametrize("kind,fs", CASES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_clipping_events_are_labelled_clipping(kind, fs, seed):
    _, x = clean_signal(kind, 300, fs, seed=seed)
    xa, truth = inject_artefacts(x, fs, kind, seed=seed)
    r = audit(xa, fs, kind)
    for _, e in truth["events"].query("kind == 'clipping'").iterrows():
        assert r.masks["clipping"][int(e.start_s * fs):int(e.end_s * fs)].mean() > 0.05


def test_sentinel_zero_is_dropout_not_clipping():
    fs = 125
    _, x = clean_signal("ppg", 120, fs, seed=1)
    for a, b in ((20, 22), (60, 62)):                       # device reports 0 on lost contact
        x[a * fs : b * fs] = 0.0
    r = audit(x, fs, "ppg")                                 # default sentinel: 0.0
    assert r.masks["dropout"][20 * fs : 22 * fs].mean() > 0.9 and r.masks["clipping"].sum() == 0
    r2 = audit(x, fs, "ppg", Config(sentinel_values=(), auto_detect_disconnect=False))  # disabled sentinel + disconnect detection
    assert r2.masks["clipping"][20 * fs : 22 * fs].mean() > 0.9


# ---- accelerometer -------------------------------------------------------------
def _accel_case():
    fs = 250
    _, x = clean_signal("ecg", 300, fs, seed=2)
    xa, truth = inject_artefacts(x, fs, "ecg", 0, 0, 4, False, seed=2)
    return fs, xa, truth["motion"], synth_accel(truth["motion"], fs, 50, seed=2)


LAX = dict(use_beat_sqi=False, min_periodicity=0.0, amp_z_high=1e9, max_hf_ratio=1.0)


def test_accelerometer_finds_motion_when_signal_features_cannot():
    fs, xa, motion, acc = _accel_case()
    assert audit(xa, fs, "ecg", Config(**LAX)).masks["motion"].sum() == 0
    r = audit(xa, fs, "ecg", Config(**LAX), accel=acc, accel_fs=50)
    assert (r.masks["motion"] & motion).sum() / motion.sum() > 0.9
    assert "accelerometer activity" in " ".join(r.segments["detail"])


def test_accelerometer_annotate_mode_does_not_flag():
    fs, xa, motion, acc = _accel_case()
    r = audit(xa, fs, "ecg", Config(accel_mode="annotate", **LAX), accel=acc, accel_fs=50)
    assert r.masks["motion"].sum() == 0
    assert r.summary["accelerometer"]["active_fraction"] > 0.05


def test_csv_accel_columns(tmp_path):
    fs = 100
    _, x = clean_signal("ppg", 40, fs, seed=2)
    df = pd.DataFrame({"ppg": x, "ax": 0.0, "ay": 0.0, "az": 1.0})
    p = tmp_path / "a.csv"
    df.to_csv(p, index=False)
    rec = load_csv(p, "ppg", fs, accel_cols=["ax", "ay", "az"])
    assert rec.accel.shape == (len(x), 3) and rec.accel_fs == fs


# ---- gating helpers -------------------------------------------------------------
def test_apply_mask_clean_chunks_and_windows():
    fs = 125
    _, x = clean_signal("ppg", 200, fs, seed=3)
    xa, _ = inject_artefacts(x, fs, "ppg", 2, 0, 2, False, seed=3)
    r = audit(xa, fs, "ppg")
    masked = r.apply_mask(xa)
    assert np.isnan(masked).sum() >= (~r.usable_mask).sum() - np.isnan(xa).sum()
    assert np.isfinite(masked[r.usable_mask]).all()
    for _start, chunk in r.clean_chunks(xa):
        assert len(chunk) / fs >= r.config.min_clean_s and np.isfinite(chunk).all()
    w = r.usable_windows(30, min_usable=0.95)
    assert w["ok"].any() and (~w["ok"]).any()
    assert (w.loc[w.ok, "usable_fraction"] >= 0.95).all()
    with pytest.raises(ValueError):
        r.apply_mask(xa[:-5])


# ---- long records ----------------------------------------------------------------
def test_audit_long_matches_audit():
    fs = 64
    _, x = clean_signal("ppg", 1800, fs, seed=5)
    xa, _ = inject_artefacts(x, fs, "ppg", 6, 3, 8, True, seed=5)
    full = audit(xa, fs, "ppg")
    chunked = audit_long(xa, fs, "ppg", chunk_s=600)
    assert abs(full.summary["usable_fraction"] - chunked.summary["usable_fraction"]) < 0.03
    assert full.summary["verdict"] == chunked.summary["verdict"]
    assert full.summary["drift_trend"]["flagged"] == chunked.summary["drift_trend"]["flagged"]
    assert abs(full.summary["n_segments"]["dropout"] - chunked.summary["n_segments"]["dropout"]) <= 1


# ---- config ------------------------------------------------------------------------
def test_config_roundtrip(tmp_path):
    c = Config(min_beat_corr=0.7, sentinel_values=(0.0, -1.0), max_hf_ratio=0.3)
    c.save(tmp_path / "c.json")
    assert Config.load(tmp_path / "c.json") == c
    assert Config.from_dict({"min_beat_corr": 0.5, "not_a_field": 1}).min_beat_corr == 0.5


# ---- batch -----------------------------------------------------------------------
def _write_batch(tmp_path):
    fs = 125
    _, good = clean_signal("ppg", 60, fs, seed=1)
    noisy, _ = inject_artefacts(clean_signal("ppg", 60, fs, seed=2)[1], fs, "ppg", 3, 1, 5, False, seed=2)
    pd.DataFrame({"v": good}).to_csv(tmp_path / "a_good.csv", index=False)
    pd.DataFrame({"v": noisy}).to_csv(tmp_path / "b_noisy.csv", index=False)
    pd.DataFrame({"v": np.ones(2000)}).to_csv(tmp_path / "c_flat.csv", index=False)
    (tmp_path / "d_broken.csv").write_text("v\nhello\nworld\n")
    return fs


def test_audit_folder_reports_every_file_and_survives_bad_ones(tmp_path):
    fs = _write_batch(tmp_path)
    df = audit_folder(tmp_path, "ppg", fs=fs)
    assert set(df["name"]) == {"a_good.csv", "b_noisy.csv", "c_flat.csv", "d_broken.csv"}
    by = df.set_index("name")["verdict"]
    assert by["a_good.csv"] == "PASS" and by["c_flat.csv"] == "FAIL" and by["d_broken.csv"] == "ERROR"
    assert df["verdict"].iloc[-1] == "PASS", "worst files first"
    par = audit_folder(tmp_path, "ppg", fs=fs, n_jobs=2)
    assert par.set_index("name")["verdict"].to_dict() == by.to_dict()


def test_audit_many_and_cli_batch(tmp_path, capsys):
    fs = _write_batch(tmp_path)
    _, x = clean_signal("ecg", 60, 250, seed=1)
    assert audit_many([("one", x, 250)], "ecg")["verdict"].tolist() == ["PASS"]
    out = tmp_path / "summary.csv"
    assert cli_main(["batch", str(tmp_path), "--kind", "ppg", "--fs", str(fs), "--out", str(out)]) == 2, "FAIL and ERROR files"
    assert "ERROR" in capsys.readouterr().out and len(pd.read_csv(out)) == 4


# ---- benchmark / tuning / validation ---------------------------------------------
def test_mix_noise_and_score():
    fs = 250
    _, clean = clean_signal("ecg", 240, fs, seed=1)
    rng = np.random.default_rng(0)
    sos = signal.butter(3, [0.5 / (fs / 2), 8 / (fs / 2)], "band", output="sos")
    noise = signal.sosfiltfilt(sos, rng.standard_normal(60 * fs))        # electrode-motion-like
    x, truth = mix_noise(clean, noise, fs, n_events=4, snr_db=-6, seed=1)
    assert 0.05 < truth.mean() < 0.5 and not np.array_equal(x, clean)
    assert np.allclose(x[~truth], clean[~truth])
    perfect = score(truth, truth, fs)
    assert perfect["recall"] == 1.0 and perfect["event_recall"] == 1.0
    assert score(np.zeros_like(truth), truth, fs)["recall"] == 0.0
    r = audit(x, fs, "ecg")
    sc = score(~r.usable_mask, truth, fs)
    assert sc["event_recall"] >= 0.75 and sc["precision"] > 0.9


def test_tuning_improves_a_poor_config():
    cases = synthetic_cases("ecg", seeds=range(1, 4), duration_s=120)
    poor = Config(min_beat_corr=0.0, amp_z_high=8.0, min_periodicity=0.05)
    best, table = tune(cases, base=poor, grid={"min_beat_corr": [0.5, 0.7, 0.8]}, passes=1)
    assert evaluate(best, cases)["fbeta"] > evaluate(poor, cases)["fbeta"] + 0.05
    assert best.min_beat_corr > 0.0 and table["chosen"].any()


def test_validate_selftest_runs_end_to_end(tmp_path, capsys):
    code = validate_main(["--selftest", "--duration", "150", "--bidmc-records", "3", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "SELFTEST" in out and "Spearman" in out
    assert (tmp_path / "nstdb_ladder.csv").exists() and (tmp_path / "noise_mixing.csv").exists()
    assert code == 0


# ---- regression: trend fit must not blow up on multi-hour records -----------------------
def test_trend_fit_is_cheap_for_very_long_records():
    import time

    from sqa.detectors import fit_trend
    n = 60_000                                   # ~33 h of 2 s bins; unaggregated Theil-Sen needs ~29 GB
    t = (np.arange(n) + 0.5) * 2.0
    bins = pd.DataFrame(dict(t=t, baseline=0.00002 * t + np.random.default_rng(0).normal(0, 0.05, n),
                             amp=np.full(n, 1.0)))
    t0 = time.time()
    trend = fit_trend(bins, np.zeros(n, bool), Config())
    assert time.time() - t0 < 10
    assert trend["evaluated"] and trend["flagged"] and "baseline shift" in trend["reasons"]
