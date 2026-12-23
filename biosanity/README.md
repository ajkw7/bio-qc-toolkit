# biosanity

Single Rust binary with three biological data quality checkers that report ambiguous cases instead of guessing.

## Quick start

```sh
cargo build --release
./target/release/biosanity demo --out demo_data     # synthetic data with injected errors
cargo test --release                                # unit + CLI integration tests
```

All commands support `--out table.tsv`, `--html report.html` (self-contained light/dark), `--json file.json` (pass `-` for stdout), `-q`/`--quiet`, and `--fail-on` (exits with code `2` when the threshold is reached). CI runs formatting, Clippy, tests, demo outputs, and calibration; start it by hand from the Actions tab (`.github/workflows/ci.yml`).

## Commands

### `expr` (gene-expression checker)

```sh
biosanity expr --matrix counts.tsv --meta meta.tsv [--subject-col patient] [--condition-col tissue]
               [--gene-map map.tsv] [--sample-col title] [--label-cols tissue,treatment]
               [--input-scale auto|counts|linear|log] [--knn-frac 0.8] [--dup-r 0.995] [--fail-on swap|review]
               [--vcf calls.vcf.gz | --baf baf.tsv] [--geno-min-sites 20] [--geno-min-contam-dp 30]
```

- **Input**: genes × samples table (tab, comma or semicolon separated; `.gz` supported; gene ID in column 1); raw and non-integer expected counts auto-convert to `log2(CPM+1)` (overridable via `--input-scale`), and missing (`NA`/non-numeric) cells, duplicate sample or gene IDs, and all-zero samples emit warnings. Missing cells are left out of the statistics rather than read as 0. featureCounts, GCT 1.2/1.3 and other annotation or text columns are not read as samples. `--gene-map` maps two-column ID-to-symbol tables (first `///`-separated symbol, strips Ensembl version suffixes).
- **Sex check**: 2D `(Y_mean, XIST)` classification (with Y-only clustering fallback when `XIST` is absent); flags cross-sex contamination (both elevated), Y-loss/low-depth (both low), borderline scores (`ambiguous`), and metadata mismatches.
- **Mislabels / swaps**: PCA (excluding sex genes) + adaptive-`k` hold-one-out nearest-neighbor check per categorical column + average-linkage clustering; mutual mismatches pair as `LIKELY_SWAP` without overwriting across columns.
- **Paired samples** (`--subject-col`, optional `--condition-col`): verifies same-subject partners using condition-residualized correlations and promotes mutual cross-subject swaps to `LIKELY_SWAP` (skipped if no subject signature is detectable).
- **Contamination from genotypes** (`--vcf` or `--baf`): flags a sample when at least 15% of its informative sites (those with alt reads) have an allele fraction of 0.15-0.35 or 0.65-0.85. At low depth clean samples reach that by chance, so a sample whose median depth at these sites is below `--geno-min-contam-dp` (default 30) is not scored: a warning counts such samples and their rows say `GENO_CONTAMINATION_NOT_CHECKED`. A `--baf` table of fractions carries no depth (`ref:alt` counts do); those samples are scored, with a note that low-depth ones may be flagged wrongly. VCF sites without read counts (`AD`) are not used, and a sample left with fewer than `--geno-min-sites` measured sites is reported as not checked; swap and duplicate checks only need genotypes. Detection limit, from simulation rather than real mixtures: at 50x, mixtures with 20% foreign DNA are caught, but those with 5% and nearly all with 10% are missed, so an unflagged sample can still be lightly contaminated.
- **Near-duplicates & GEO fetch**: flags gene-centered correlation `> --dup-r`. `biosanity fetch geo GSE12345` writes a metadata TSV from the series matrix (handling misaligned characteristics) and prints the supplementary counts folder URL. Multi-platform series are detected from NCBI's directory listing and get one `GSE12345-GPLxxx_meta.tsv` per platform.

### `dose` (IC50 curve fitter)

```sh
biosanity dose --input data.csv [--group-by drug,cell_line] [--direction auto|viability|inhibition]
               [--loss huber|ols] [--fix-top 1.0] [--boot 200] [--scale percent|fraction] [-j 0] [--fail-on unreliable|caution]
biosanity calibrate --n 1500 --seed 3 [--noise-model gaussian|student-t|outliers] [--loss huber|ols]
```

- **Input**: long format (auto-detected dose/response; tab, comma or semicolon separated, with decimal commas accepted in semicolon files), PRISM (`pert_dose`, `LFC` -> viability `2^LFC`), inhibition columns (auto-detected or `--direction inhibition`), or wide format (numeric dose headers). Zero-dose vehicle controls anchor the upper plateau; percent vs. fraction scaling uses the 95th percentile so single outliers `> 1.5` do not rescale the dataset.
- **Fitting & verdict**: 4-parameter logistic curve (42-start OLS + Huber IRLS by default, or `--loss ols`; 3-parameter with `--fix-top`), parallelized across curves (`-j`). Uncertainty combines Wald and centered residual-bootstrap CIs, scaled by `ci_scale` (`1.7×`) before gating `ci_fatal`/`ci_warn`. Verdicts are `RELIABLE`, `CAUTION`, or `UNRELIABLE`; reports relative `ic50`, absolute `abs_ic50` (50% crossing), observed AUC (1 = no effect, 0 = full kill or inhibition, for either input direction), and reasons.
- **Calibration** (1,500 simulated Gaussian-noise curves, seed 3, Huber loss, `ci_fatal=1.5`, `ci_scale=1.7`): 99.0% of `RELIABLE` curves within 2-fold of true IC50; 97.1% of 95% CIs cover truth; 2.7% non-identifiable wrongly called `RELIABLE`; 9.2% identifiable wrongly called `UNRELIABLE`. `calibrate` also benchmarks Student-t (`--df`) and outlier-contaminated (`--outlier-frac`) noise models.

### `pdb` (structure validation checker)

```sh
biosanity pdb --report 1abc_validation.xml.gz [--coords 1abc.pdb|.cif.gz] [--pymol flags.pml] [--fail-on high|medium|any]
biosanity pdb --id 4hhb [--dir dl]  # downloads validation report and .pdb (or .cif.gz fallback) into --dir (default: .)
biosanity pdb --coords model.cif # coordinate-only screen (PDB or mmCIF)
```

- **Residues & ligands**: scores Ramachandran/rotamer outliers, RSRZ/RSCC, clashes (`>= 0.4` Å), and bond/angle/chirality/planarity outliers (`>= 5` HIGH, `3–4` MEDIUM), deduplicating `altcode`s per model before averaging across NMR models and merging adjacent regions (waters ignored). Non-standard ligands add Mogul bond/angle RMSZ, `<mog-torsion-outlier>`/`<mog-ring-outlier>`, and `LLDF` checks.
- **Entry & scripts**: reports Rfree–R gap, low resolution, clashscore percentile, full-chain residue strips, PyMOL/ChimeraX selection strings, and `--pymol` coloring scripts.
- **Gating**: `--fail-on high|medium` scores residues from a validation report, so it requires `--report` or `--id` (a `--coords`-only run errors instead of silently passing); use `--fail-on any` to gate a coordinate-only screen.
- **Coordinate-only screen**: parses PDB (`ATOM` + `HETATM`, Model 1 up to `ENDMDL`) and mmCIF (`_atom_site.*`), taking links from `CONECT` or `_struct_conn`; with hydrogens, checks van der Waals overlaps `>= 0.4` Å (excluding H-bonds and 1–3 bonded neighbors) and approximate clashscore; without hydrogens, flags heavy-atom pairs `< 2.2` Å plus robust median/MAD B-factor outliers.

## Validation

- **GDSC2** (`uv run validation/compare_with_gdsc.py`, needs the raw and fitted files from release 8.5): 1,906 curves from 60 random plates, against the published IC50s. All 71 `RELIABLE` curves have a published IC50 inside the tested dose range, as do 76% of `CAUTION` and 19% of `UNRELIABLE` ones. Where it is inside the range, `abs_ic50` is within 2-fold of the published value for 79% of `RELIABLE` and 82% of `CAUTION` curves (median difference 1.4-fold). The two are different models: GDSC shares the slope of each cell line across drugs, this tool fits every curve alone.
- **GEO and RCSB downloads** were run live against `GSE5583`, `GSE60450`, `GSE2990` and PDB entries `4hhb`, `1ubq`, `6vxx`. CI stays offline, on synthetic data and local fixtures.
