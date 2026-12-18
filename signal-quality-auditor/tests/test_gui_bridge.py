"""The JSON-lines bridge used by the desktop app (gui/) works for each offline workflow."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from sqa import gui_bridge as gb

SYNTH = dict(kind="ecg", fs=250, duration=120, seed=7, n_drop=3, n_clip=2, n_motion=4, drift=True,
             arrhythmia=False, accel=False)


def call(op, **args):
    resp = gb.handle({"id": 1, "op": op, "args": args})
    assert resp["ok"], resp.get("error")
    # everything must survive the strict JSON encoding used on the pipe
    return json.loads(json.dumps(gb._plain(resp), allow_nan=False))["result"]


@pytest.fixture(autouse=True)
def fresh_session():
    gb.SESSION = gb.Session()


def test_init_lists_presets_and_default_config():
    r = call("init")
    assert r["presets"] and "min_beat_corr" in r["config"]


def test_synthetic_audit_trace_and_epochs():
    info = call("load_synthetic", **SYNTH)
    assert info["duration_s"] == pytest.approx(120) and info["has_ground_truth"]
    r = call("audit", config=None)
    assert r["summary"]["verdict"] in {"PASS", "REVIEW", "FAIL"}
    assert r["segments"] and "start_idx" not in r["segments"][0]
    assert r["windows"] and len(r["windows"]["t"]) == len(r["windows"]["beat_corr"])
    assert r["ground_truth"] and {g["injected"] for g in r["ground_truth"]} <= set(gb.KINDS)
    tr = call("trace", start=0, window=30, baseline=True)
    assert 0 < len(tr["t"]) <= gb.MAX_TRACE_POINTS and tr["baseline"] is not None
    ep = call("epochs", window_s=30, min_usable=0.9)
    assert ep["total"] == 4 and 0 <= ep["ok"] <= 4


def test_audit_before_load_is_an_error_not_a_crash():
    resp = gb.handle({"id": 3, "op": "audit", "args": {}})
    assert not resp["ok"] and "load a recording" in resp["error"]
    assert not gb.handle({"id": 4, "op": "nope"})["ok"]


def test_config_round_trip_and_exports(tmp_path):
    call("load_synthetic", **{**SYNTH, "accel": True})
    cfg = call("init")["config"] | {"min_beat_corr": 0.55}
    call("audit", config=cfg)
    p = tmp_path / "t.json"
    call("export", what="thresholds", path=str(p), config=cfg)
    assert call("config_load", path=str(p))["config"]["min_beat_corr"] == 0.55
    for what in ("segments", "clean", "report", "masked"):
        out = tmp_path / f"{what}.out"
        call("export", what=what, path=str(out), window_s=30, min_usable=0.9)
        assert out.stat().st_size > 0
    call("export", what="epochs", path=str(tmp_path / "e.csv"), window_s=30, min_usable=0.9)
    assert "ok" in pd.read_csv(tmp_path / "e.csv").columns


def test_csv_load_and_batch(tmp_path):
    fs = 125
    x = np.sin(np.arange(60 * fs) / fs * 2 * np.pi * 1.2)
    paths = []
    for i in range(2):
        p = tmp_path / f"r{i}.csv"
        pd.DataFrame({"t": np.arange(x.size) / fs, "ppg": x}).to_csv(p, index=False)
        paths.append(str(p))
    bad = tmp_path / "bad.csv"
    bad.write_text("nothing,here\n", encoding="utf-8")
    assert call("csv_columns", path=paths[0])["columns"] == ["t", "ppg"]
    info = call("load_csv", path=paths[0], column="ppg", fs=fs, kind="ppg")
    assert info["samples"] == x.size
    info = call("load_csv", path=paths[0], column="ppg", time_col="t", unit="s", kind="ppg")
    assert info["fs"] == pytest.approx(fs)
    rows = call("batch_csv", paths=paths + [str(bad)], kind="ppg", fs=fs, column="ppg")["rows"]
    assert [r["verdict"] for r in rows].count("ERROR") == 1 and len(rows) == 3
    rows_ts = call("batch_csv", paths=paths, kind="ppg", fs=None, time_col="t", unit="s", column="ppg")["rows"]
    assert len(rows_ts) == 2 and all(r["verdict"] != "ERROR" for r in rows_ts)
    call("export", what="batch", path=str(tmp_path / "b.csv"))


def test_decimate_keeps_extremes():
    t = np.arange(100_000, dtype=float)
    x = np.zeros_like(t)
    x[54_321] = 9.0
    tt, xx = gb.decimate(t, x, 1000)
    assert len(tt) <= 1000 and max(xx) == 9.0


def test_bridge_process_speaks_json_lines():
    req = "123\n" + json.dumps({"id": 5, "op": "init"}) + "\n" + json.dumps({"id": 6, "op": "audit"}) + "\n"
    out = subprocess.run([sys.executable, "-m", "sqa", "gui-bridge"], input=req, capture_output=True,
                         text=True, timeout=120, check=True).stdout.splitlines()
    bad_req, first, second = (json.loads(line) for line in out)
    assert not bad_req["ok"] and first["id"] == 5 and first["ok"] and second["id"] == 6 and not second["ok"]
