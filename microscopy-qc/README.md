# microqc

Open-source microscopy image quality control (Apache-2.0 license; scikit-image, OpenCV, NumPy/SciPy/pandas). Scores each image 0–100 (100 = typical, `< 50` = flagged) for **blur**, **uneven lighting**, and **staining variation** relative to its `--group-by` group (or a saved `--reference` profile) using median/MAD statistics, writing `qc_scores.csv`, `run_metadata.json`, and an interactive `qc_report.html` (lightbox thumbnails, group/flag/search filters, pagination, and `--well-regex` plate heatmap).

## Quick Start

```sh
pip install -e .            # add [dev] for pytest and ruff
microqc path/to/images -o qc_out                       # fluorescence (default)
microqc slides/ -m brightfield -g folder -o qc_out     # H&E-style RGB, grouped by folder
microqc plate/ -g "(w[12])" -o qc_out                  # grouped by channel regex
microqc stacks/ -c all --stack max -o qc_out           # all channels, max-project z-stacks
microqc plate/ --save-flatfield --thumbnails flagged   # export flat-fields; embed flagged previews
microqc plate/ --dark-offset 100 --bit-depth 12        # subtract camera offset & scale 12-bit TIFFs
microqc plate/ --save-reference ref.json               # save control baseline for future batches
microqc new_plate/ --reference ref.json --fail-above 0.2
```

```python
from microqc import run_qc
df = run_qc(["images/"], modality="fluorescence", group_by="folder")
df[df.flagged]
```

Multi-channel and multi-page files require `--channel` / `--stack` (OME-TIFF/ImageJ axis metadata such as `ZCYX`, `CZYX`, `ZYXC`, `TCZYX` is respected automatically). Three- or four-plane files are treated as RGB only when 8-bit/float or with `-m brightfield` (16-bit 3-channel fluorescence requires `--channel`).

## Scoring

| Metric | Measurement | Rule |
| --- | --- | --- |
| **Blur** | Laplacian variance, Tenengrad, and object-boundary sharpness on illumination-flattened foreground, divided by foreground/background contrast | Relative to group (or reference); only blurrier-than-typical images are penalized |
| **Illumination** | Quadratic surface fitted with robust outlier rejection to background-percentile blocks: CV, p90–p10, tilt, vignetting, `illum_resid` (patchiness), plus brightfield `bg_lab_*` white-balance drift | `ScoringConfig` absolute thresholds + relative outlier check |
| **Staining** | Fluorescence: per-object integrated intensity with local background-surface subtraction. Brightfield: optical density, H&E deconvolution, foreground Lab color | Relative to group (or reference); two-sided with `staining_driver` and signed `staining_z` |

Also flags `saturation` (sensor-max clipping, both modalities), `underexposed` (`clip_frac_lo`), optional `low_snr` (`min_snr`), `no_foreground` (empty field; skips blur and staining), `small_group` (`< 4` images without `--reference`; scores illumination only), and unreadable files (`error`, non-fatal).

## Flat-Fielding, Calibration, and Validation

- `--save-flatfield`: writes `flatfields/flatfield_<group>.tif` directly from cached per-image polynomial fits (no extra disk reads) and embeds previews in `qc_report.html`. Apply as `corrected = image / flat` after subtracting camera dark offset.
- **Calibrate thresholds**: label images in a CSV (`path,bad` with `blur`/`illumination`/`staining`/`saturation` or blank) and run `microqc-calibrate qc_out/qc_scores.csv labels.csv` for precision, recall, F1, ROC-AUC, PR-AUC, and recommended `--flag-below` / per-dimension thresholds.
- **Config files**: pass `--config config.json` (or YAML) to customize any `ScoringConfig` threshold (`illum_cv`, `illum_resid`, `saturation_frac`, `--blur-flag-below`, etc.).
- **BBBC focus validation**:

```sh
python scripts/download_bbbc.py <zip URLs> -d data/BBBC006
python scripts/validate_focus.py data/BBBC006 --z-focus 16 --field-regex "<regex>"
```

## Layout

- `src/microqc/`: `io.py`, `metrics.py`, `scoring.py`, `flatfield.py`, `pipeline.py`, `report.py`, `calibrate.py`, `cli.py`
- `tests/`: synthetic defect tests
- `scripts/`: `download_bbbc.py`, `validate_focus.py`
