# Signal Quality Auditor

Pre-analysis quality checker for single-channel ECG and PPG recordings (Python, NumPy/SciPy, pandas, `wfdb`) with a native Rust [iced](https://iced.rs) desktop GUI. Flags **dropouts, clipping, motion noise, and sensor drift**, and extracts clean segments.

## Quick Start

```sh
pip install -e ".[all]"                 # or: pip install -r requirements.txt
cargo run --release --manifest-path gui/Cargo.toml   # iced desktop GUI (single recording + batch)
python -m sqa audit rec.csv --fs 125 --kind ppg --out report.json
python -m sqa batch recordings/ --kind ecg --fs 250 --jobs 4 --out summary.csv
python -m sqa validate --selftest       # offline synthetic pipeline check
pytest                                  # 61 tests
```

```python
from sqa import audit, audit_long, load_csv, Config

rec = load_csv("rec.csv", "ppg", fs=125, accel_cols=["ax", "ay", "az"])  # accel optional
res = audit_long(rec.x, rec.fs, "ppg", Config(), accel=rec.accel, accel_fs=rec.accel_fs)

res.summary["verdict"]                  # PASS / REVIEW / FAIL
res.segments                            # artefact intervals: kind, detail, start_s, end_s
clean = res.apply_mask(rec.x)           # replace artefacts with NaN
for start_s, chunk in res.clean_chunks(rec.x): ...  # clean stretches >= 10 s
res.usable_windows(30, min_usable=0.9)  # 30 s windows safe for HRV / rate estimation
```

## Detectors and Verdicts

| Artefact | Detection Method | Label |
| --- | --- | --- |
| **Dropout** | `NaN` / resampled timestamp gaps; constant runs `>= 0.25` s or `sentinel_values` (default `0`); very low amplitude windows | `dropout` |
| **Clipping** | Short or long constant runs recurring at local max/min levels (excluding `sentinel_values`) | `clipping` |
| **Motion / noise** | 4 s windows (1 s hop): distorted beats (median beat-to-template correlation `< 0.8` or no plausible beats), robust-z amplitude outlier, or high-frequency power (`> 40` Hz ECG, `> 10` Hz PPG). Clean arrhythmias are preserved | `motion` |
| **Accelerometer** | Optional gravity-removed RMS/s robust z-score (`flag` marks motion; `annotate` reports correlation with distortion) | `motion` |
| **Fast baseline wander** | 2 s bin baselines `> 0.5×` typical amplitude from 30 s rolling median | `drift` |
| **Slow sensor drift** | Record-level Theil–Sen trend of baseline and log-amplitude over clean bins (Kendall-tau significance; does not mask samples) | `drift` |

Verdicts: **PASS** (`>= 90%` usable, no slow drift), **FAIL** (`< 60%` usable, or `< 30%` in `>= 10` s stretches), else **REVIEW**. Settings serialize via `sqa.Config` (`save`/`load` JSON; `Config.for_kind("ecg" | "ppg")` for modality presets). `load_csv` supports numeric and ISO-8601 timestamps, and `batch` accepts `--accel-cols` / `--chunk-s`.

## Validation and Limits

Tested on synthetic ECG (250/360 Hz) and PPG (125/64 Hz), 8 seeds each:

- Clean records: 32/32 at 100% usable, `PASS`, 0 false drifts.
- Injected events detected: 128/128 motion, 96/96 dropout, 64/64 clipping (99.5% of flagged samples within 2 s of true artefact; min 98.3%).
- Arrhythmic signals: 99.4% usable with beat-shape scoring vs 83.5% with autocorrelation alone.
- Speed/memory: 1 h 250 Hz ECG in ~1 s; 24 h 250 Hz ECG (21.6M samples) in ~16 s / ~600 MB via `audit_long`; 24 h 64 Hz PPG in ~10 s / ~320 MB.

Sample-level recall on mixed 0.5–8 Hz electrode-motion noise (precision ~1.0; raise `min_beat_corr` to `0.85` for morphology work):

| SNR | ECG 250 / 360 Hz | PPG 125 Hz |
| --- | --- | --- |
| +6 dB | 0.00 | 0.00 |
| 0 dB | 0.35 / 0.31 | 0.91 |
| -6 dB | 0.99 / 1.00 | 1.00 |

- **Not validated on real PhysioNet recordings**: physionet.org was unreachable during development, so NSTDB, BIDMC, MIT-BIH loaders, and `accel_channels` have not run end-to-end on real data. Run online (`--tune` fits and scores on the same records; hold out test records before deploying `tuned_ecg.json`):

```sh
python -m sqa validate --duration 600 --out validation/          # NSTDB 118/119, MIT-BIH em/ma/bw, BIDMC PPG
python -m sqa validate --tune --out validation/                  # coordinate-descent F-beta tuning -> tuned_ecg.json
```

- **Limitations**: Mismatched `kind` (ECG vs PPG) yields invalid flags; `> 50%` artefact corrupts median/MAD baselines; slow wander (`< 0.5` Hz) below `0.5×` amplitude is ignored; windows with `> 10%` dropout/clipping skip motion checks; constant disconnect values not in `sentinel_values` look like clipping; single-channel pre-screen only.

## Layout

- `sqa/`: `detectors.py`, `audit.py`, `batch.py`, `benchmark.py`, `tune.py`, `validate.py`, `synth.py`, `io.py`, `__main__.py`
- `gui/`: iced desktop GUI (Rust). It talks to `sqa/gui_bridge.py` via `python -m sqa gui-bridge` (JSON lines). Set `SQA_PYTHON` to pick the interpreter, which must have the package dependencies installed. Otherwise it tries `sqa`, `python`, `py`.
- `tests/`: 61 pytest tests
