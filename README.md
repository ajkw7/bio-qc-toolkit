# bio-qc-toolkit

Unified collection of biological and laboratory data quality-control tools. Each subproject keeps its own README, packaging metadata, and full git commit history inside its subdirectory.

## Included Tools

| Directory | Stack | CLI Entrypoint | Summary |
| :--- | :--- | :--- | :--- |
| [`biosanity/`](biosanity/README.md) | Rust (`clap`, `nalgebra`, `roxmltree`) | `biosanity` | Sanity checks for gene-expression matrices, dose-response IC50 fits, and PDB structures that report ambiguous cases instead of guessing. |
| [`geo-repro-checker/`](geo-repro-checker/README.md) | Python (`GEOparse`, `pandas`, `scipy`, `statsmodels`, Jupyter) | `repro-check` | Reproduces gene-expression figures and claims from a GEO series and methods text, logging unstated analysis decisions. |
| [`microscopy-qc/`](microscopy-qc/README.md) | Python (`scikit-image`, `opencv`, `numpy`, `scipy`, `pandas`) | `microqc` | Fluorescence and brightfield microscopy image QC (blur, uneven illumination, staining variation) with interactive HTML reports. |
| [`platelint/`](platelint/README.md) | Python (`pandas`, `numpy`, `scipy`, `matplotlib`) | `platelint` | Microplate layout linter, positional-bias detector, simulated-annealing layout optimizer, and positional-bias corrector (6–1536 wells). |
| [`signal-quality-auditor/`](signal-quality-auditor/README.md) | Python (`numpy`, `scipy`, `pandas`, `wfdb`) + Rust `iced` GUI | `sqa` | Single-channel ECG/PPG quality auditor (dropouts, clipping, motion noise, sensor drift) with an optional native desktop GUI. |

## Quick Start

Each tool can be built, installed, and tested independently from its subdirectory.

### `biosanity` (Rust)

```sh
cd biosanity
cargo build --release
cargo test --release
cargo run --release -- demo --out demo_data
```

### `geo-repro-checker` (Python + Jupyter)

```sh
cd geo-repro-checker
pip install -e ".[notebook,dev]"
pytest -q
repro-check demo -o demo_out
```

### `microscopy-qc` (Python)

```sh
cd microscopy-qc
pip install -e ".[dev]"
pytest -q
microqc --help
```

### `platelint` (Python)

```sh
cd platelint
pip install -e ".[dev,excel]"
pytest -q
platelint demo
```

### `signal-quality-auditor` (Python + Rust GUI)

```sh
cd signal-quality-auditor
pip install -e ".[all]"
pytest
python -m sqa validate --selftest

# Optional desktop GUI
cargo run --release --manifest-path gui/Cargo.toml
```

## Repository Layout

```text
bio-qc-toolkit/
├── .github/workflows/ci.yml   # Unified CI across all 5 tools
├── biosanity/                 # Rust CLI (expr, dose, pdb, calibrate)
├── geo-repro-checker/         # Python + Jupyter GEO reproducibility auditor
├── microscopy-qc/             # Python microscopy image QC CLI & HTML reports
├── platelint/                 # Python microplate layout linter & optimizer
├── signal-quality-auditor/    # Python ECG/PPG QC CLI + Rust iced GUI
├── LICENSE                    # Apache-2.0
└── NOTICE
```

## License

All tools in this repository are licensed under the [Apache License 2.0](LICENSE).
