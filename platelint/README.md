# platelint

Microplate layout linter, positional-bias detector, balanced layout optimizer (simulated annealing), and positional-bias corrector for 6- to 1536-well plates. Built with Python `>= 3.10`, pandas, numpy, scipy, and matplotlib.

## Quick Start

```sh
pip install -e ".[dev,excel]"
platelint demo            # synthetic scenarios + public plates -> examples/output/
pytest                    # 56 tests
```

```sh
platelint check data/public/hepg2_96_od.csv --matrix --layout data/public/hepg2_96_layout.csv \
    --condition-cols type --role-col id --out report/
platelint check plates.csv --value-col OD --out report/
platelint simulate --size 384 --layout-name rowblock --scenario edge_evaporation --out sim.csv
platelint suggest --size 96 --conditions "DrugA:10,DrugB:10,NEG:8,POS:8" --figure layout.png --out layout.csv
platelint suggest --size 96 --conditions "A:12,B:12,C:12,NEG:6,POS:6" --buffer-edge
platelint suggest --size 96 --conditions "A:10,B:10,NEG:6,POS:6,BLANK:4" \
    --fixed "A01:BLANK,H12:BLANK" --exclude "D06" --plates 3 --worklist picklist.csv --out layout.csv
platelint suggest --size 96 --conditions "DrugA:3,DrugB:3,DMSO:2" --strip-steps 8 --strip-axis col --out strips.csv
platelint correct plates.csv --condition-col condition --role-col role --out corrected.csv
platelint benchmark       # false-positive and detection rates
```

- **Exit codes**: `check` exits `1` on warn/fail; `correct` exits `2` when refusing a plate.
- **Outputs (`--out`)**: writes `report.json`, `report.txt`, `summary.csv`, a 6-panel diagnostic PNG per plate, and `*_suggested_layout.csv` (1-based `row`/`col`) + before/after figure when layout issues are found.
- **Inputs & roles**: accepts CSV, TSV, semicolon-delimited text, and Excel (`.xlsx`/`.xls` with `platelint[excel]`) for tidy tables and stacked matrix exports. `role` values canonicalize (`neg`/`negative`/`vehicle`/`dmso`/`untreated`, `pos`/`positive`, `blank`/`media`/`empty`, `standard`/`std`, `control`/`ctrl`, `buffer`/`excluded`; anything else = `sample`).

```python
from platelint import validate, simulate_plate, SCENARIOS, optimise_layout, optimise_strips, export_worklist
df = simulate_plate(384, "random", SCENARIOS["edge_evaporation"], seed=1)
rep = validate(df)
print(rep.to_text())
rep.plates[0].get("edge_effect").stats
new_layout = optimise_layout({"A": 20, "B": 20, "NEG": 16, "POS": 16}, size=96)
```

## Checks

All checks operate on within-condition residuals and are configurable via `Thresholds`:

| Check | Method | Warn / Fail Threshold |
| --- | --- | --- |
| `edge_effect` | Outer ring vs interior (`ring >= 2` when available; Mann-Whitney + effect size `d` in noise SDs) | `p < 0.01` and `\|d\| >= 0.5` / `1.0` |
| `gradient` | Robust Huber IRLS interior plane fit (row, col); drift in noise SDs | `p < 0.01` and drift `>= 1` / `2` SD |
| `row_col_effect` | Kruskal-Wallis by row/column after removing plane and sub-grid offsets | `epsilon² >= 0.06` / `0.14` |
| `interleave` | Kruskal-Wallis across 4 (row parity × col parity) sub-grids | `epsilon² >= 0.06` / `0.14` |
| `spatial_clusters` | Moran's I (permutation) on residuals after edge/plane removal | `I >= 0.10` / `0.25` |
| `hot_spot` | Vectorized 3×3 / 5×5 scan vs projected Gaussian-noise null | `p < 0.01` and offset `>= 0.5` / `1.0` SD |
| `randomisation_position` | Permutation chi² of condition vs row, col, edge/interior + Cramér's V | `p < 0.01` (warn), `V >= 0.4` (fail) |
| `randomisation_clustering` | Same-condition neighbor join-count vs permutation null | excess `>= 5` / `25` percentage points |
| `control_placement` | Controls on outer ring only, single row/col, permutation-calibrated `< 50%` span, or separated neg/pos | warn/fail per rule |
| `control_quality` | Overall, robust (median/MAD), and edge-vs-interior Z'; control trend by row/col | `Z' < 0.5` / `0`, or trend |
| `confounding` | Positional artefact + non-random layout (condition aligns with position) | escalates to fail |
| `layout_reuse` | Identical or partially reused layouts across plates | warn |
| `cross_plate_drift` / `cross_plate_zprime` | Plate median order trend / `CV > 20%`, or Z' drop across plates | warn |

## Positional Correction

`platelint correct` / `correct_positional(df)` jointly backfits only flagged terms (edge ring + corner boost, Huber plane, row/col median polish, sub-grid offsets, and leave-one-out kernel surface for hot spots) on log-ratio residuals when non-blank wells are positive (or additive otherwise), adds `value_raw` and `correction` columns, preserves median interior well scale and treatment differences, and re-runs all checks (including `hot_spot`). Refuses plates where conditions align with row/column positions unless `--force` is passed.

## Validation and Limits

- **`data/public/`** (`platelint demo`, GPL-3, see [data/public/README.md](data/public/README.md)): `hepg2_96` (standards in cols 1–2, row-aligned samples -> flagged for column drop and layout-position overlap), `bioassays_384` (synthetic 0.1–1.0 teaching ramps), `plater_96_killing` (unreplicated dose-response; capped at WARN).
- **Limitations**: Thresholds are tuned on simulations (not yet validated on real raw artefact screens such as cellHTS2). Requires `>= 3` replicates per condition (unlabeled plates assume uniform wells and cap at WARN).

## Layout

- `src/platelint/`: `geometry.py`, `io.py`, `simulate.py`, `checks.py`, `correct.py`, `layout.py`, `report.py`, `plots.py`, `benchmark.py`, `demo.py`, `cli.py`
- `tests/`: 56 tests
- `data/public/`: example plates + source notes
- `examples/output/`: demo reports and benchmark outputs
