use anyhow::{Result, bail};
use biosanity::{demo, dose, expr, outln, pdb, util};
use clap::{Parser, Subcommand, ValueEnum};
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "biosanity",
    version,
    about = "Sanity checks for expression data, dose-response fits and PDB structures"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum ExprFailOn {
    Swap,
    Review,
}

#[derive(Clone, Copy, ValueEnum)]
enum DoseFailOn {
    Unreliable,
    Caution,
}

#[derive(Clone, Copy, ValueEnum)]
enum PdbFailOn {
    High,
    Medium,
    Any,
}

#[derive(Clone, Copy, ValueEnum)]
enum InputScaleArg {
    Auto,
    Counts,
    Linear,
    Log,
}

impl InputScaleArg {
    fn as_str(self) -> &'static str {
        match self {
            InputScaleArg::Auto => "auto",
            InputScaleArg::Counts => "counts",
            InputScaleArg::Linear => "linear",
            InputScaleArg::Log => "log",
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum ResponseScaleArg {
    Auto,
    Percent,
    Fraction,
}

impl ResponseScaleArg {
    fn as_str(self) -> &'static str {
        match self {
            ResponseScaleArg::Auto => "auto",
            ResponseScaleArg::Percent => "percent",
            ResponseScaleArg::Fraction => "fraction",
        }
    }
}

/// Parses a finite float in (0, 1].
fn unit_interval(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("`{s}` is not a number"))?;
    if v.is_finite() && v > 0.0 && v <= 1.0 {
        Ok(v)
    } else {
        Err(format!("must be greater than 0 and at most 1, got {s}"))
    }
}

/// Parses a finite float > 0.
fn positive(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("`{s}` is not a number"))?;
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(format!("must be greater than 0, got {s}"))
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum DirectionArg {
    Auto,
    Viability,
    Inhibition,
}

impl From<DirectionArg> for dose::Direction {
    fn from(d: DirectionArg) -> Self {
        match d {
            DirectionArg::Auto => dose::Direction::Auto,
            DirectionArg::Viability => dose::Direction::Viability,
            DirectionArg::Inhibition => dose::Direction::Inhibition,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum LossArg {
    Huber,
    Ols,
}

impl From<LossArg> for dose::Loss {
    fn from(l: LossArg) -> Self {
        match l {
            LossArg::Huber => dose::Loss::Huber,
            LossArg::Ols => dose::Loss::Ols,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum NoiseModelArg {
    Gaussian,
    StudentT,
    Outliers,
}

impl From<NoiseModelArg> for dose::NoiseModel {
    fn from(m: NoiseModelArg) -> Self {
        match m {
            NoiseModelArg::Gaussian => dose::NoiseModel::Gaussian,
            NoiseModelArg::StudentT => dose::NoiseModel::StudentT,
            NoiseModelArg::Outliers => dose::NoiseModel::Outliers,
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Gene-expression sanity checker: sex mismatches, sample swaps, mislabelled metadata
    Expr {
        /// Genes x samples matrix (TSV/CSV, optionally .gz). First column = gene symbol.
        #[arg(long)]
        matrix: String,
        /// Sample metadata table (TSV/CSV). Needs a sample ID column; optional 'sex' column.
        #[arg(long)]
        meta: Option<String>,
        /// Name of the sample ID column in the metadata (default: auto)
        #[arg(long)]
        sample_col: Option<String>,
        /// Comma-separated metadata columns to check against expression (default: auto)
        #[arg(long)]
        label_cols: Option<String>,
        /// Write the full per-sample table here (or '-' for stdout)
        #[arg(long)]
        out: Option<String>,
        /// Number of most-variable genes used for PCA
        #[arg(long, default_value_t = 2000)]
        top_genes: usize,
        /// Two-column table mapping Ensembl IDs / array probe IDs to gene symbols
        #[arg(long)]
        gene_map: Option<String>,
        /// Metadata column with the subject/patient ID; enables the paired-sample swap check
        #[arg(long)]
        subject_col: Option<String>,
        /// Metadata column with condition/tissue for the paired-sample check (default: first label column)
        #[arg(long)]
        condition_col: Option<String>,
        /// Input scale override: auto | counts | linear | log
        #[arg(long, value_enum, default_value_t = InputScaleArg::Auto)]
        input_scale: InputScaleArg,
        /// Fraction of expression neighbours that must disagree with a label to flag it
        #[arg(long, default_value_t = 0.8, value_parser = unit_interval)]
        knn_frac: f64,
        /// Gene-centred correlation above which two samples count as near-duplicates
        #[arg(long, default_value_t = 0.995, value_parser = unit_interval)]
        dup_r: f64,
        /// Optional multi-sample VCF (.vcf or .vcf.gz) for genotyping swap/contamination evidence
        #[arg(long)]
        vcf: Option<String>,
        /// Optional variant x sample B-allele frequency table (TSV/CSV) for genotyping checks
        #[arg(long)]
        baf: Option<String>,
        /// Minimum sequencing depth (DP/AD) per VCF genotype call
        #[arg(long, default_value_t = 10)]
        geno_min_dp: usize,
        /// Minimum shared called sites, not counting those 0/0 in both samples, to compare a pair
        #[arg(long, default_value_t = 20)]
        geno_min_sites: usize,
        /// Minimum median depth at a sample's informative sites to check it for contamination
        #[arg(long, default_value_t = 30)]
        geno_min_contam_dp: usize,
        /// Genotype concordance threshold for matching individuals
        #[arg(long, default_value_t = 0.85, value_parser = unit_interval)]
        geno_concordance: f64,
        #[arg(long)]
        html: Option<String>,
        #[arg(long)]
        json: Option<String>,
        /// Exit with code 2 if any sample reaches this severity
        #[arg(long, value_enum)]
        fail_on: Option<ExprFailOn>,
        /// Suppress summary output on stdout
        #[arg(short, long)]
        quiet: bool,
    },
    /// Dose-response IC50 fitter that says when the fit cannot be trusted
    Dose {
        /// Long-format CSV/TSV with dose and response columns (one row per measurement)
        #[arg(long)]
        input: String,
        /// Comma-separated columns identifying one curve (default: auto-detect id/drug/cell_line)
        #[arg(long)]
        group_by: Option<String>,
        #[arg(long)]
        dose_col: Option<String>,
        #[arg(long)]
        resp_col: Option<String>,
        /// Response scale: auto | percent | fraction (viability, 1 = untreated control)
        #[arg(long, value_enum, default_value_t = ResponseScaleArg::Auto)]
        scale: ResponseScaleArg,
        /// Response direction: auto | viability | inhibition
        #[arg(long, value_enum, default_value_t = DirectionArg::Auto)]
        direction: DirectionArg,
        /// Fitting loss: huber (outlier-resistant) | ols
        #[arg(long, value_enum, default_value_t = LossArg::Huber)]
        loss: LossArg,
        /// Worker threads (0 = auto)
        #[arg(short, long, default_value_t = 0)]
        jobs: usize,
        #[arg(long)]
        out: Option<String>,
        /// Self-contained HTML report with a plot per curve
        #[arg(long)]
        html: Option<String>,
        /// JSON output for pipelines (or '-' for stdout)
        #[arg(long)]
        json: Option<String>,
        /// Fix the top (untreated) asymptote, e.g. 1.0 for control-normalised data
        #[arg(long)]
        fix_top: Option<f64>,
        /// Bootstrap replicates for the IC50 confidence interval (0 = Wald only)
        #[arg(long, default_value_t = 200)]
        boot: usize,
        /// 95% CI width (log10 units) above which the curve is rejected
        #[arg(long, default_value_t = 1.5, value_parser = positive)]
        ci_fatal: f64,
        /// Multiplier on the CI half-width (calibrated; see `calibrate`)
        #[arg(long, default_value_t = 1.7, value_parser = positive)]
        ci_scale: f64,
        /// Exit with code 2 if any curve reaches this verdict
        #[arg(long, value_enum)]
        fail_on: Option<DoseFailOn>,
        /// Suppress summary output on stdout
        #[arg(short, long)]
        quiet: bool,
    },
    /// Simulate curves with known truth and measure how trustworthy the verdicts are
    Calibrate {
        #[arg(long, default_value_t = 2000)]
        n: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        fix_top: Option<f64>,
        #[arg(long, default_value_t = 100)]
        boot: usize,
        #[arg(long, default_value_t = 1.5, value_parser = positive)]
        ci_fatal: f64,
        #[arg(long, default_value_t = 1.7, value_parser = positive)]
        ci_scale: f64,
        /// Noise model for simulated curves
        #[arg(long, value_enum, default_value_t = NoiseModelArg::Gaussian)]
        noise_model: NoiseModelArg,
        /// Outlier probability per point when --noise-model outliers
        #[arg(long, default_value_t = 0.05)]
        outlier_frac: f64,
        /// Degrees of freedom when --noise-model student-t
        #[arg(long, default_value_t = 3.0)]
        df: f64,
        /// Minimum points per simulated curve
        #[arg(long, default_value_t = 4)]
        min_pts: usize,
        /// Maximum points per simulated curve
        #[arg(long, default_value_t = 12)]
        max_pts: usize,
        /// Fitting loss: huber | ols
        #[arg(long, value_enum, default_value_t = LossArg::Huber)]
        loss: LossArg,
        /// Worker threads (0 = auto)
        #[arg(short, long, default_value_t = 0)]
        jobs: usize,
    },
    /// Flag suspicious regions of a PDB entry from its wwPDB validation report
    Pdb {
        /// Validation report XML (optionally .gz)
        #[arg(long)]
        report: Option<String>,
        /// Fetch the report (and coordinates) for this PDB ID instead of --report
        #[arg(long)]
        id: Option<String>,
        /// Directory the --id downloads are written to (created if missing)
        #[arg(long, default_value = ".")]
        dir: String,
        /// Coordinate-only screen (clashes, B-factor outliers) for a PDB or mmCIF file
        #[arg(long)]
        coords: Option<String>,
        /// Minimum residue score to list
        #[arg(long, default_value_t = 2)]
        min_score: u32,
        #[arg(long)]
        out: Option<String>,
        #[arg(long)]
        html: Option<String>,
        #[arg(long)]
        json: Option<String>,
        /// Write a PyMOL script that selects and colours the flagged regions
        #[arg(long)]
        pymol: Option<String>,
        /// Exit with code 2 if any flagged residue/clash reaches this level
        #[arg(long, value_enum)]
        fail_on: Option<PdbFailOn>,
        /// Suppress summary output on stdout
        #[arg(short, long)]
        quiet: bool,
    },
    /// Download public data
    Fetch {
        #[command(subcommand)]
        what: Fetch,
    },
    /// Write synthetic example data with known injected problems
    Demo {
        #[arg(long, default_value = "demo_data")]
        out: String,
    },
}

#[derive(Subcommand)]
enum Fetch {
    /// GEO series matrix -> sample metadata TSV (counts live in the series' supplementary files)
    Geo {
        acc: String,
        #[arg(long, default_value = ".")]
        out: String,
    },
    /// PDB validation report (+ coordinates)
    Pdb {
        id: String,
        #[arg(long, default_value = ".")]
        out: String,
    },
}

fn fetch_pdb(id: &str, dir: &str) -> Result<(String, Option<String>)> {
    let id = id.to_ascii_lowercase();
    if id.len() != 4 || !id.bytes().all(|b| b.is_ascii_alphanumeric()) {
        bail!("PDB ID must be 4 letters or digits, e.g. 1abc");
    }
    std::fs::create_dir_all(dir)?;
    let mid = &id[1..3];
    let rep = format!("{dir}/{id}_validation.xml.gz");
    let mut ok = false;
    for host in ["files.wwpdb.org", "files.rcsb.org"] {
        let url =
            format!("https://{host}/pub/pdb/validation_reports/{mid}/{id}/{id}_validation.xml.gz");
        match util::get(&url) {
            Ok(b) => {
                std::fs::write(&rep, b)?;
                ok = true;
                break;
            }
            Err(e) => eprintln!("{e}"),
        }
    }
    if !ok {
        bail!("could not download the validation report for {id}");
    }
    let pdb_path = format!("{dir}/{id}.pdb");
    let cif_path = format!("{dir}/{id}.cif.gz");
    let up = id.to_uppercase();
    let coords = match util::get(&format!("https://files.rcsb.org/download/{up}.pdb")) {
        Ok(b) => {
            std::fs::write(&pdb_path, b)?;
            Some(pdb_path)
        }
        Err(_) => match util::get(&format!("https://files.rcsb.org/download/{up}.cif.gz")) {
            Ok(b) => {
                std::fs::write(&cif_path, b)?;
                Some(cif_path)
            }
            Err(e) => {
                eprintln!("coordinates not downloaded (.pdb or .cif.gz): {e}");
                None
            }
        },
    };
    Ok((rep, coords))
}

fn run_cli() -> Result<u8> {
    match Cli::parse().cmd {
        Cmd::Expr {
            matrix,
            meta,
            sample_col,
            label_cols,
            out,
            top_genes,
            gene_map,
            subject_col,
            condition_col,
            input_scale,
            knn_frac,
            dup_r,
            vcf,
            baf,
            geno_min_dp,
            geno_min_sites,
            geno_min_contam_dp,
            geno_concordance,
            html,
            json,
            fail_on,
            quiet,
        } => {
            let r = expr::run(expr::Opts {
                matrix,
                meta,
                sample_col,
                label_cols,
                out,
                top_genes,
                gene_map,
                subject_col,
                condition_col,
                input_scale: input_scale.as_str().to_string(),
                knn_frac,
                dup_r,
                geno: biosanity::geno::GenoOpts {
                    vcf,
                    baf,
                    min_dp: geno_min_dp,
                    min_sites: geno_min_sites,
                    min_contam_dp: geno_min_contam_dp,
                    concordance_thr: geno_concordance,
                },
                html,
                json,
                quiet,
            })?;
            let triggered = match fail_on {
                Some(ExprFailOn::Swap) => r.count("LIKELY_SWAP") > 0,
                Some(ExprFailOn::Review) => r.count("LIKELY_SWAP") > 0 || r.count("REVIEW") > 0,
                None => false,
            };
            Ok(if triggered { 2 } else { 0 })
        }
        Cmd::Dose {
            input,
            group_by,
            dose_col,
            resp_col,
            scale,
            direction,
            loss,
            jobs,
            out,
            html,
            json,
            fix_top,
            boot,
            ci_fatal,
            ci_scale,
            fail_on,
            quiet,
        } => {
            let cfg = dose::Cfg {
                fix_top,
                boot,
                ci_fatal,
                ci_warn: ci_fatal / 2.0,
                ci_scale,
                direction: direction.into(),
                loss: loss.into(),
                jobs,
            };
            let rows = dose::run(dose::Opts {
                input,
                group_by,
                dose_col,
                resp_col,
                scale: scale.as_str().to_string(),
                out,
                html,
                json,
                cfg,
                quiet,
            })?;
            let triggered = match fail_on {
                Some(DoseFailOn::Unreliable) => rows
                    .iter()
                    .any(|r| r.a.verdict == dose::Verdict::Unreliable),
                Some(DoseFailOn::Caution) => {
                    rows.iter().any(|r| r.a.verdict != dose::Verdict::Reliable)
                }
                None => false,
            };
            Ok(if triggered { 2 } else { 0 })
        }
        Cmd::Calibrate {
            n,
            seed,
            fix_top,
            boot,
            ci_fatal,
            ci_scale,
            noise_model,
            outlier_frac,
            df,
            min_pts,
            max_pts,
            loss,
            jobs,
        } => {
            if n == 0 {
                bail!("--n must be at least 1");
            }
            if min_pts > max_pts {
                bail!("--min-pts ({min_pts}) must not exceed --max-pts ({max_pts})");
            }
            let cfg = dose::Cfg {
                fix_top,
                boot,
                ci_fatal,
                ci_warn: ci_fatal / 2.0,
                ci_scale,
                direction: dose::Direction::Viability,
                loss: loss.into(),
                jobs,
            };
            dose::calibrate(&dose::CalibrateOpts {
                n,
                seed,
                cfg,
                noise_model: noise_model.into(),
                outlier_frac,
                df,
                min_pts,
                max_pts,
            })?;
            Ok(0)
        }
        Cmd::Pdb {
            report,
            id,
            dir,
            coords,
            min_score,
            out,
            html,
            json,
            pymol,
            fail_on,
            quiet,
        } => {
            if matches!(fail_on, Some(PdbFailOn::High | PdbFailOn::Medium))
                && report.is_none()
                && id.is_none()
            {
                bail!(
                    "--fail-on high/medium scores residues from a validation report, so it needs --report or --id; \
                     a --coords-only screen can only gate on --fail-on any"
                );
            }
            let (mut report, mut coords) = (report, coords);
            if let Some(id) = id {
                let (r, c) = fetch_pdb(&id, &dir)?;
                report = Some(r);
                if coords.is_none() {
                    coords = c;
                }
            }
            let (data, cs) = pdb::run(pdb::Opts {
                report,
                coords,
                min_score,
                out,
                html,
                json,
                pymol,
                quiet,
            })?;
            let triggered = match fail_on {
                Some(PdbFailOn::High) => data
                    .as_ref()
                    .map(|d| d.flags.iter().any(|f| f.score >= 5))
                    .unwrap_or(false),
                Some(PdbFailOn::Medium) => data
                    .as_ref()
                    .map(|d| d.flags.iter().any(|f| f.score >= 3))
                    .unwrap_or(false),
                Some(PdbFailOn::Any) => {
                    data.as_ref()
                        .map(|d| d.flags.iter().any(|f| f.score >= min_score))
                        .unwrap_or(false)
                        || cs
                            .as_ref()
                            .map(|c| !c.clashes.is_empty() || !c.high_b.is_empty())
                            .unwrap_or(false)
                }
                None => false,
            };
            Ok(if triggered { 2 } else { 0 })
        }
        Cmd::Fetch { what } => match what {
            Fetch::Geo { acc, out } => {
                let acc = acc.to_ascii_uppercase();
                let digits = acc.strip_prefix("GSE").unwrap_or("");
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    bail!("expected a GEO series accession like GSE12345");
                }
                let stub = if digits.len() <= 3 {
                    "GSEnnn".to_string()
                } else {
                    format!("GSE{}nnn", &digits[..digits.len() - 3])
                };
                let base = format!("https://ftp.ncbi.nlm.nih.gov/geo/series/{stub}/{acc}");
                std::fs::create_dir_all(&out)?;
                // Single-platform series have one matrix; multi-platform series store one per
                // platform (<acc>-<GPL>_series_matrix.txt.gz), found via the directory listing.
                let mut fetched: Vec<(String, Vec<u8>)> = vec![];
                match util::get(&format!("{base}/matrix/{acc}_series_matrix.txt.gz")) {
                    Ok(b) => fetched.push((acc.clone(), b)),
                    Err(e) => {
                        let gpls = util::get(&format!("{base}/matrix/"))
                            .map(|b| {
                                util::geo_platform_matrices(&String::from_utf8_lossy(&b), &acc)
                            })
                            .unwrap_or_default();
                        if gpls.is_empty() {
                            bail!("{e}\nnote: no series matrix found under {base}/matrix/");
                        }
                        for gpl in gpls {
                            let url = format!("{base}/matrix/{acc}-{gpl}_series_matrix.txt.gz");
                            fetched.push((format!("{acc}-{gpl}"), util::get(&url)?));
                        }
                    }
                }
                let multi = fetched.len() > 1;
                if multi {
                    outln!(
                        "{acc} spans {} platforms; gene IDs differ between them, so analyse each platform's samples separately",
                        fetched.len()
                    );
                }
                for (stem, bytes) in &fetched {
                    let text = util::decode(bytes.clone())?;
                    std::fs::write(format!("{out}/{stem}_series_matrix.txt.gz"), bytes)?;
                    std::fs::write(format!("{out}/{stem}_meta.tsv"), expr::geo_meta(&text))?;
                    outln!("wrote {out}/{stem}_meta.tsv");
                }
                let meta_name = if multi {
                    format!("{acc}-<GPL>_meta.tsv")
                } else {
                    format!("{acc}_meta.tsv")
                };
                outln!("RNA-seq counts are usually in the supplementary files: {base}/suppl/");
                outln!(
                    "Download the counts table (gene symbols x samples) and run: biosanity expr --matrix <counts> --meta {out}/{meta_name} [--sample-col title]"
                );
                Ok(0)
            }
            Fetch::Pdb { id, out } => {
                let (r, c) = fetch_pdb(&id, &out)?;
                match c {
                    Some(cp) => outln!("wrote {r} and {cp}"),
                    None => outln!("wrote {r}"),
                }
                Ok(0)
            }
        },
        Cmd::Demo { out } => {
            demo::write_all(&out)?;
            outln!("demo data written to {out}/ (see TRUTH.txt for the injected problems)");
            outln!("  biosanity expr --matrix {out}/expr_matrix.tsv --meta {out}/expr_meta.tsv");
            outln!("  biosanity dose --input {out}/dose.csv --group-by drug");
            outln!(
                "  biosanity expr --matrix {out}/paired_matrix.tsv --meta {out}/paired_meta.tsv --subject-col subject"
            );
            outln!(
                "  biosanity expr --matrix {out}/clean_matrix.tsv --meta {out}/clean_meta.tsv   (negative control)"
            );
            outln!("  biosanity pdb --report {out}/1xyz_validation.xml --coords {out}/toy.pdb");
            outln!("  biosanity pdb --report {out}/2abc_nmr_validation.xml");
            outln!("  biosanity pdb --coords {out}/toy_h.pdb");
            Ok(0)
        }
    }
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(1)
        }
    }
}
