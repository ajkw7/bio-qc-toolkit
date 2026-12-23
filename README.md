# bio-qc-toolkit

Collection of biological and laboratory data QC tools. Each subdirectory keeps its own README, packaging metadata, and git history.

## Tools

| Directory | Stack | CLI | Summary |
| :--- | :--- | :--- | :--- |
| [`biosanity/`](biosanity/README.md) | Rust (`clap`, `nalgebra`, `roxmltree`) | `biosanity` | Sanity checks for gene-expression matrices, dose-response IC50 fits, and PDB structures. |
| [`geo-repro-checker/`](geo-repro-checker/README.md) | Python (`GEOparse`, `pandas`, `scipy`, `statsmodels`, Jupyter) | `repro-check` | Reproduces gene-expression figures and claims from a GEO series and methods text. |
| [`microscopy-qc/`](microscopy-qc/README.md) | Python (`scikit-image`, `opencv`, `numpy`, `scipy`, `pandas`) | `microqc` | Fluorescence and brightfield microscopy image QC with HTML reports. |
| [`platelint/`](platelint/README.md) | Python (`pandas`, `numpy`, `scipy`, `matplotlib`) | `platelint` | Microplate layout linter, positional-bias detector, optimizer, and corrector (6–1536 wells). |
| [`signal-quality-auditor/`](signal-quality-auditor/README.md) | Python (`numpy`, `scipy`, `pandas`, `wfdb`) + Rust `iced` GUI | `sqa` | Single-channel ECG/PPG quality auditor with an optional desktop GUI. |

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
