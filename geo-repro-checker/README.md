# geo-repro-checker

Reproduces a paper's gene-expression figure and claims from a GEO series and methods text, logging every unstated analysis decision and re-running the pipeline to measure which choices change the outcome. Built with Python, GEOparse, and Jupyter.

## Quick Start

```sh
pip install -e ".[notebook,dev]"
repro-check demo -o demo_out          # offline synthetic GEO series + 3 simulated papers
jupyter lab notebooks/walkthrough.ipynb
pytest
```

On your own paper (`0` reproduced/no claims, `1` partial, `2` not reproduced, `3` failed to run):

```sh
cp examples/spec_template.yaml my_paper.yaml
repro-check inspect my_paper.yaml     # list sample metadata fields for groups/covariates
repro-check run my_paper.yaml -o out/
```

```python
from repro_checker import run_check
res = run_check("my_paper.yaml", out_dir="out")
res.verdict, res.n_significant
res.log.ranked_frame()      # ambiguity log ranked by impact
res.oat, res.marginals      # one-at-a-time sensitivity
res.loo, res.stability      # leave-one-out stability
```

## Pipeline

1. **Parse methods** (`paper.methods_text`): extracts hints for test, FDR, fold-change/p-value cutoffs, normalization, and probe collapsing; flags unsupported methods (ComBat/SVA, count-based RNA-seq, CEL reprocessing). Optional `--llm-extract` requires verbatim quotes or discards proposals.
2. **Resolve parameters**: priority is explicit spec -> methods hint -> documented default; unpinned choices are logged.
3. **Load GEO series**: fetches via GEOparse or local SOFT file, selects platform, builds expression matrix and sample table.
4. **Build design**: case/control groups plus optional `statistics.paired_by` and `statistics.covariates` linear model; detects one-to-one sample pairing if unstated and tests it in sensitivity runs.
5. **Repair gene symbols**: fixes spreadsheet-mangled dates (`1-Sep`), legacy symbols (`SEPT2`, `MARCH1`, `DEC1`), Ensembl versions, and optional aliases across data and claims.
6. **Run differential expression**: auto-detected log transform, normalization, filtering, probe-to-gene collapse, statistical test (Welch, Student, `limma_like` moderated t, Mann-Whitney), multiple-testing correction, and thresholds.
7. **Plot & compare**: generates volcano, PCA, boxplot, heatmap, and p-value histogram; checks counts, named genes/directions, full gene lists, and supplementary tables/digitized plots (`log2FC` rank correlation).
8. **Sensitivity & sample stability**: varies each unpinned choice one at a time (`consequential` if significant count changes `> 10%` or baseline overlap `< 0.8`) plus full-factorial search, and runs leave-one-sample-out (or leave-one-subject-out when paired) checks.

## Outputs

Written to `-o out/`:

| File | Contents |
| --- | --- |
| `report.md` | Verdict, claim checks, ranked ambiguity log, sensitivity, sample influence, config, figures |
| `ambiguity_log.csv` / `.jsonl` | Unpinned choices with measured impact |
| `headline_figure.png`, `diagnostics.png` | Recreated figure and QC panel |
| `de_results.csv` | Per-gene differential expression results |
| `sensitivity_oat.csv`, `sensitivity_grid.csv` | One-at-a-time and full-factorial results |
| `stability_leave_one_out.csv`, `gene_stability.csv` | Leave-one-out runs and per-gene stability |
| `resolved_config.yaml`, `summary.json` | Final parameters and their sources |

## Validation and Limits

- **Verified** (45 tests): statistical tests against SciPy, covariate recovery, empirical-Bayes prior recovery, methods parsing, claim matching, design building, and end-to-end synthetic series snapshots.
- **Not yet verified**: live GEO downloads and real-world SOFT metadata/platform quirks; `limma_like` against R `limma` (`validation/compare_with_limma.py` included for local/CI verification); live `--llm-extract` API calls (tested with stub only); and empirical calibration of the 10% / 0.8 sensitivity thresholds.
- **Scope**: supports processed per-sample expression tables in SOFT files only (raw RNA-seq count supplementary files raise an error). `source = tool_limit` entries indicate unsupported analysis steps rather than paper errors; check Jaccard overlap alongside tight count tolerances.

## Layout

- `repro_checker/`: `spec.py`, `geo_loader.py`, `groups.py`, `genes.py`, `analysis.py`, `stats.py`, `claims.py`, `sensitivity.py`, `stability.py`, `extract.py`, `ambiguity.py`, `figures.py`, `report.py`, `pipeline.py`, `cli.py`, `synthetic.py`
- `examples/`: `spec_template.yaml`, `synthetic/`
- `notebooks/`: `walkthrough.ipynb`, `build_notebook.py`
- `validation/`: `compare_with_limma.py`
- `tests/`: 45 tests
