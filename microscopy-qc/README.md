# microqc

Open-source microscopy image quality control (Apache-2.0 license; scikit-image, OpenCV, NumPy/SciPy/pandas). Scores each image 0–100 (100 = typical, `< 50` = flagged) for **blur**, **uneven lighting**, and **staining variation** relative to its `--group-by` group (or a saved `--reference` profile) using median/MAD statistics, writing `qc_scores.csv`, `run_metadata.json`, and an interactive `qc_report.html` (lightbox thumbnails, group/flag/search filters, pagination, and `--well-regex` plate heatmap).

## Quick start

```sh
uv sync                     # installs package and dev dependencies; run commands with `uv run`
uv run microqc path/to/images -o qc_out                       # fluorescence (default)
uv run microqc slides/ -m brightfield -g folder -o qc_out     # H&E-style RGB, grouped by folder
uv run microqc plate/ -g "(w[12])" -o qc_out                  # grouped by channel regex
uv run microqc stacks/ -c all --stack max -o qc_out           # all channels, max-project z-stacks
uv run microqc plate/ --save-flatfield --thumbnails flagged   # export flat-fields; embed flagged previews
uv run microqc plate/ --dark-offset 100 --bit-depth 12        # subtract camera offset & scale 12-bit TIFFs
uv run microqc plate/ --save-reference ref.json               # save control baseline for future batches
uv run microqc new_plate/ --reference ref.json --fail-above 0.2
```

```python
from microqc import run_qc
df = run_qc(["images/"], modality="fluorescence", group_by="folder")
df[df.flagged]
```

Multi-channel and multi-page files require `--channel` / `--stack` (OME-TIFF/ImageJ axis metadata such as `ZCYX`, `CZYX`, `ZYXC`, `TCZYX` is respected automatically). Every image series of an OME-TIFF (one per field or position) is scored as its own row, numbered from 0 in a `series` column. CZI, ND2 and LIF files cannot be read; microqc warns when it skips them in a folder, so export them to OME-TIFF first. Three- or four-plane files are treated as RGB only when 8-bit/float or with `-m brightfield` (16-bit 3-channel fluorescence requires `--channel`). Float TIFFs carry no full-scale value, so one of 1, 255 or 65535 is chosen per group from its brightest pixel; pass `--bit-depth` to fix the scale. A run with `--reference` uses the scale recorded in the reference file; references saved by older versions do not record it, so microqc warns and guesses, and you should save them again or pass the same `--bit-depth` to both runs.

## Scoring

| Metric | Measurement | Rule |
| --- | --- | --- |
| **Blur** | Laplacian variance, Tenengrad, and object-boundary sharpness on illumination-flattened foreground, divided by foreground/background contrast | Relative to group (or reference); only blurrier-than-typical images are penalized |
| **Illumination** | Quadratic surface fitted with robust outlier rejection to background-percentile blocks: CV, p90–p10, tilt, vignetting, `illum_resid` (patchiness), plus brightfield `bg_lab_*` white-balance drift | `ScoringConfig` absolute thresholds + relative outlier check |
| **Staining** | Fluorescence: per-object integrated intensity with local background-surface subtraction. Brightfield: optical density, H&E deconvolution, foreground Lab color | Relative to group (or reference); two-sided with `staining_driver` and signed `staining_z` |

Also flags `saturation` (sensor-max clipping, both modalities), `underexposed` (`clip_frac_lo`), optional `low_snr` (`min_snr`), `no_foreground` (empty field: signal under 5× pixel noise; skips blur and staining), `small_group` (`< 4` images without `--reference`; scores illumination only), and unreadable files (`error`, non-fatal).

## Flat-fielding, calibration and validation

- `--save-flatfield`: writes `flatfields/flatfield_<group>.tif` directly from cached per-image polynomial fits (no extra disk reads) and embeds previews in `qc_report.html`. Apply as `corrected = image / flat` after subtracting camera dark offset.
- **Calibrate thresholds**: label images in a CSV (`path,bad` with `blur`/`illumination`/`staining`/`saturation` or blank) and run `uv run microqc-calibrate qc_out/qc_scores.csv labels.csv` for precision, recall, F1, ROC-AUC, PR-AUC, and recommended `--flag-below` / per-dimension thresholds.
- **Config files**: pass `--config config.json` (or YAML) to customize any `ScoringConfig` threshold (`illum_cv`, `illum_resid`, `saturation_frac`, `--blur-flag-below`, etc.).
- **BBBC focus validation**:

```sh
uv run scripts/download_bbbc.py <zip URLs> -d data/BBBC006
uv run scripts/validate_focus.py data/BBBC006 --z-regex "images_z_(\d+)" --z-focus 16 \
    --field-regex "(_[a-p]\d{2}_s\d_w\d)" --channel-regex "(_w\d)"
```

Result on 16 randomly chosen wells of BBBC006 (site 1, all 34 planes, 1,088 images), as the median over fields of the Spearman correlation between distance from focus and `blur_z` (−1 is perfect):

| Focus reference | Hoechst (w1) | Phalloidin (w2) |
| --- | --- | --- |
| Nominal plane, z = 16 | −0.76 | −0.67 |
| Sharpest plane of the *other* channel (z = 18–21) | −0.99 | −0.96 |

In these wells both channels are sharpest 2 to 5 planes above the nominal plane, which is why the first row looks weak. The run also exposed a defect, now fixed: confluent actin and strongly defocused fields were called `no_foreground` and got no blur score (415 of 544 phalloidin images; now 0). An empty field with strong uneven background (well above the 10% tested) can still pass as foreground.

## Layout

- `src/microqc/`: `io.py`, `metrics.py`, `scoring.py`, `flatfield.py`, `pipeline.py`, `report.py`, `calibrate.py`, `cli.py`
- `tests/`: synthetic defect tests
- `scripts/`: `download_bbbc.py`, `validate_focus.py`
