# biosanity

Single Rust binary with three biological data quality checkers that report ambiguous cases instead of guessing.

## Quick Start

```sh
cargo build --release
./target/release/biosanity demo --out demo_data     # synthetic data with injected errors
cargo test --release                                # unit + CLI integration tests
```

All commands support `--out table.tsv`, `--html report.html` (self-contained light/dark), `--json file.json` (pass `-` for stdout), `-q`/`--quiet`, and `--fail-on` (exits with code `2` when the threshold is reached). CI runs formatting, Clippy, tests, demo outputs, and calibration on every push (`.github/workflows/ci.yml`).

## Commands

### `expr` (Gene-Expression Checker)

```sh
biosanity expr --matrix counts.tsv --meta meta.tsv [--subject-col patient] [--condition-col tissue]
               [--gene-map map.tsv] [--sample-col title] [--label-cols tissue,treatment]
               [--input-scale auto|counts|linear|log] [--knn-frac 0.8] [--dup-r 0.995] [--fail-on swap|review]
```

- **Input**: genes × samples table (tab, comma or semicolon separated; `.gz` supported; gene ID in column 1); raw and non-integer expected counts auto-convert to `log2(CPM+1)` (overridable via `--input-scale`), and coerced `NA`/non-numeric cells, duplicate sample or gene IDs, and all-zero samples emit warnings. `--gene-map` maps two-column ID-to-symbol tables (first `///`-separated symbol, strips Ensembl version suffixes).
- **Sex check**: 2D `(Y_mean, XIST)` classification (with Y-only clustering fallback when `XIST` is absent); flags cross-sex contamination (both elevated), Y-loss/low-depth (both low), borderline scores (`ambiguous`), and metadata mismatches.
- **Mislabels / swaps**: PCA (excluding sex genes) + adaptive-`k` hold-one-out nearest-neighbor check per categorical column + average-linkage clustering; mutual mismatches pair as `LIKELY_SWAP` without overwriting across columns.
- **Paired samples** (`--subject-col`, optional `--condition-col`): verifies same-subject partners using condition-residualized correlations and promotes mutual cross-subject swaps to `LIKELY_SWAP` (skipped if no subject signature is detectable).
- **Near-duplicates & GEO fetch**: flags gene-centered correlation `> --dup-r`. `biosanity fetch geo GSE12345` writes a metadata TSV from the series matrix (handling misaligned characteristics) and prints the supplementary counts folder URL. Multi-platform series are detected from NCBI's directory listing and get one `GSE12345-GPLxxx_meta.tsv` per platform.

### `dose` (IC50 Curve Fitter)

```sh
biosanity dose --input data.csv [--group-by drug,cell_line] [--direction auto|viability|inhibition]
               [--loss huber|ols] [--fix-top 1.0] [--boot 200] [--scale percent|fraction] [-j 0] [--fail-on unreliable|caution]
biosanity calibrate --n 1500 --seed 3 [--noise-model gaussian|student-t|outliers] [--loss huber|ols]
```

- **Input**: long format (auto-detected dose/response; tab, comma or semicolon separated, with decimal commas accepted in semicolon files), PRISM (`pert_dose`, `LFC` -> viability `2^LFC`), inhibition columns (auto-detected or `--direction inhibition`), or wide format (numeric dose headers). Zero-dose vehicle controls anchor the upper plateau; percent vs. fraction scaling uses the 95th percentile so single outliers `> 1.5` do not rescale the dataset.
- **Fitting & verdict**: 4-parameter logistic curve (42-start OLS + Huber IRLS by default, or `--loss ols`; 3-parameter with `--fix-top`), parallelized across curves (`-j`). Uncertainty combines Wald and centered residual-bootstrap CIs, scaled by `ci_scale` (`1.7×`) before gating `ci_fatal`/`ci_warn`. Verdicts are `RELIABLE`, `CAUTION`, or `UNRELIABLE`; reports relative `ic50`, absolute `abs_ic50` (50% crossing), observed AUC, and reasons.
- **Calibration** (1,500 simulated Gaussian-noise curves, seed 3, Huber loss, `ci_fatal=1.5`, `ci_scale=1.7`): 99.0% of `RELIABLE` curves within 2-fold of true IC50; 97.1% of 95% CIs cover truth; 2.7% non-identifiable wrongly called `RELIABLE`; 9.2% identifiable wrongly called `UNRELIABLE`. `calibrate` also benchmarks Student-t (`--df`) and outlier-contaminated (`--outlier-frac`) noise models.

### `pdb` (Structure Validation Checker)

```sh
biosanity pdb --report 1abc_validation.xml.gz [--coords 1abc.pdb|.cif.gz] [--pymol flags.pml] [--fail-on high|medium|any]
biosanity pdb --id 4hhb [--dir dl]  # downloads validation report and .pdb (or .cif.gz fallback) into --dir (default: .)
biosanity pdb --coords model.cif # coordinate-only screen (PDB or mmCIF)
```

- **Residues & ligands**: scores Ramachandran/rotamer outliers, RSRZ/RSCC, clashes (`>= 0.4` Å), and bond/angle/chirality/planarity outliers (`>= 5` HIGH, `3–4` MEDIUM), deduplicating `altcode`s per model before averaging across NMR models and merging adjacent regions (waters ignored). Non-standard ligands add Mogul bond/angle RMSZ, `<mog-torsion-outlier>`/`<mog-ring-outlier>`, and `LLDF` checks.
- **Entry & scripts**: reports Rfree–R gap, low resolution, clashscore percentile, full-chain residue strips, PyMOL/ChimeraX selection strings, and `--pymol` coloring scripts.
- **Gating**: `--fail-on high|medium` scores residues from a validation report, so it requires `--report` or `--id` (a `--coords`-only run errors instead of silently passing); use `--fail-on any` to gate a coordinate-only screen.
- **Coordinate-only screen**: parses PDB (`ATOM` + `HETATM`, Model 1 up to `ENDMDL`) and mmCIF (`_atom_site.*`); with hydrogens, checks van der Waals overlaps `>= 0.4` Å (excluding H-bonds and 1–3 bonded neighbors) and approximate clashscore; without hydrogens, flags heavy-atom pairs `< 2.2` Å plus robust median/MAD B-factor outliers.

## Limits

- CI does not hit live GEO or RCSB (tests and calibration use synthetic data and local fixtures); `fetch geo` and `pdb --id` were checked by hand against GSE1000, GSE10000 (two platforms) and 4hhb, and mmCIF/PDB parsing gave identical results for 4hhb and 1crn. GDSC files are untested.
- Unreadable input is an error (exit 1), not a clean pass: empty or non-PDB coordinate files, non-validation XML, and dose tables yielding no curves all fail loudly.
- `expr` flags expression evidence only (no genotyping, so swaps are suspected rather than proven); the H-aware clash screen is a simplified heuristic, not a full MolProbity replacement.
- mmCIF coordinate parsing reads the first `_atom_site` loop only. Rows may wrap across lines and values may be quoted or `;` text fields. A file with a single atom written as `_atom_site.x value` pairs (no `loop_`) is not recognised.
