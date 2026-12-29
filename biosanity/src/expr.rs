//! Expression sanity checker: sex check from X/Y markers, PCA + kNN + clustering
//! label consistency, swap-pair and near-duplicate detection. Uses expression only.

use crate::util::*;
use anyhow::{Result, bail};
use nalgebra::{DMatrix, SymmetricEigen};
use std::collections::{BTreeMap, HashMap};

const Y_GENES: &[&str] = &[
    "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY", "ZFY", "USP9Y", "TXLNGY", "NLGN4Y", "TMSB4Y",
    "EIF2S3Y",
];
const X_GENES: &[&str] = &["XIST"];
// Ensembl gene IDs (human). Symbols are the primary route; verify these before relying on them.
const Y_ENSG: &[&str] = &[
    "ENSG00000129824",
    "ENSG00000067048",
    "ENSG00000012817",
    "ENSG00000183878",
    "ENSG00000198692",
    "ENSG00000067646",
    "ENSG00000114374",
];
const X_ENSG: &[&str] = &["ENSG00000229807"];

pub struct Opts {
    pub matrix: String,
    pub meta: Option<String>,
    pub sample_col: Option<String>,
    pub label_cols: Option<String>,
    pub out: Option<String>,
    pub top_genes: usize,
    /// Two-column table (id -> symbol) for Ensembl IDs or array probe IDs.
    pub gene_map: Option<String>,
    /// Metadata column identifying the subject/patient, enables the paired-sample swap check.
    pub subject_col: Option<String>,
    /// Metadata column with condition/tissue for paired-sample check (default: first label column).
    pub condition_col: Option<String>,
    /// Input scale override: auto | counts | linear | log
    pub input_scale: String,
    /// Fraction of nearest neighbours that must disagree with a label before it is flagged.
    pub knn_frac: f64,
    /// Gene-centred correlation above which two samples are called near-duplicates.
    pub dup_r: f64,
    /// Optional multi-sample VCF or BAF table for genotyping swap/duplicate/contamination checks.
    pub geno: crate::geno::GenoOpts,
    pub html: Option<String>,
    pub json: Option<String>,
    pub quiet: bool,
}

impl Opts {
    #[allow(dead_code)]
    pub fn new(matrix: &str, meta: Option<&str>) -> Self {
        Opts {
            matrix: matrix.into(),
            meta: meta.map(|s| s.into()),
            sample_col: None,
            label_cols: None,
            out: None,
            top_genes: 2000,
            gene_map: None,
            subject_col: None,
            condition_col: None,
            input_scale: "auto".into(),
            knn_frac: 0.8,
            dup_r: 0.995,
            geno: crate::geno::GenoOpts::default(),
            html: None,
            json: None,
            quiet: false,
        }
    }
}

pub struct Report {
    pub samples: Vec<String>,
    pub status: Vec<String>,
    pub flags: Vec<Vec<String>>,
    pub pred_sex: Vec<String>,
    pub meta_sex: Vec<String>,
    pub sex_score: Vec<f64>,
    pub has_sex_markers: bool,
    pub pcs: Vec<Vec<f64>>,
    pub var_expl: Vec<f64>,
    pub color_col: String,
    pub color_label: Vec<String>,
    pub notes: Vec<String>,
    pub warnings: Vec<String>,
    pub tsv: String,
}

#[allow(dead_code)]
impl Report {
    pub fn count(&self, st: &str) -> usize {
        self.status.iter().filter(|s| *s == st).count()
    }
    pub fn flagged(&self, sample: &str, kind: &str) -> bool {
        self.samples
            .iter()
            .position(|s| s == sample)
            .map(|i| self.flags[i].iter().any(|f| f.starts_with(kind)))
            .unwrap_or(false)
    }
    pub fn status_of(&self, sample: &str) -> &str {
        self.samples
            .iter()
            .position(|s| s == sample)
            .map(|i| self.status[i].as_str())
            .unwrap_or("?")
    }
}

fn apply_gene_map(m: &mut Matrix, path: &str) -> Result<usize> {
    let text = read_text(path)?;
    let mut map: HashMap<String, String> = HashMap::new();
    for l in text.lines() {
        let f: Vec<&str> = l
            .split(['\t', ','])
            .map(|x| x.trim().trim_matches('"'))
            .collect();
        if f.len() >= 2 && !f[0].is_empty() && !f[1].is_empty() {
            let sym = f[1].split("///").next().unwrap_or(f[1]).trim().to_string();
            map.insert(f[0].to_uppercase(), sym);
        }
    }
    let mut n = 0;
    for g in m.genes.iter_mut() {
        let up = g.to_uppercase();
        let base = up.split('.').next().unwrap_or(&up).to_string();
        if let Some(sym) = map.get(&up).or_else(|| map.get(&base)) {
            *g = sym.clone();
            n += 1;
        }
    }
    Ok(n)
}

struct Matrix {
    genes: Vec<String>,
    samples: Vec<String>,
    data: Vec<Vec<f64>>, // gene x sample, NaN where the value is missing
}

/// Annotation columns written next to the samples by featureCounts, GCT files and biomaRt joins.
const ANNOTATION_COLUMNS: &[&str] = &[
    "chr",
    "chrom",
    "chromosome",
    "seqname",
    "description",
    "length",
    "gene_length",
    "effective_length",
    "symbol",
    "gene_symbol",
    "gene_name",
    "gene_id",
    "gene_type",
    "gene_biotype",
    "biotype",
    "entrezid",
    "entrez_id",
    "entrezgene",
    "entrezgene_id",
];

fn is_missing(cell: &str) -> bool {
    matches!(
        cell.to_ascii_lowercase().as_str(),
        "" | "na" | "nan" | "n/a" | "null" | "none" | "." | "-"
    )
}

/// A GCT file opens with `#1.2` (or `#1.3`) and a line of dimensions, neither of which is a table row.
/// Returns the table text and the number of sample-metadata rows below its header.
fn strip_gct(text: &str) -> (&str, usize) {
    let mut parts = text.trim_start_matches('\u{feff}').splitn(3, '\n');
    let (Some(version), Some(dims), Some(body)) = (parts.next(), parts.next(), parts.next()) else {
        return (text, 0);
    };
    match version.trim() {
        "#1.2" => (body, 0),
        "#1.3" => (
            body,
            dims.split_whitespace()
                .nth(3)
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        ),
        _ => (text, 0),
    }
}

struct LoadNotes {
    /// Cells with no usable number, kept as NaN.
    missing: usize,
    /// Columns skipped because of their name.
    annotation: Vec<String>,
    /// Columns skipped because they hold text.
    text: Vec<String>,
}

fn load_matrix(path: &str) -> Result<(Matrix, LoadNotes)> {
    let raw = read_text(path)?;
    let (body, meta_rows) = strip_gct(&raw);
    let (mut header, mut rows) = parse_table(body)?;
    rows.drain(..meta_rows.min(rows.len()));
    let w = rows.first().map(|r| r.len()).unwrap_or(0);
    if w == header.len() + 1 {
        header.insert(0, String::new()); // R-style header without corner cell
    }
    // "Start"/"End" are plausible sample names, so they only count as positions beside a chromosome.
    let lower: Vec<String> = header.iter().map(|h| h.to_lowercase()).collect();
    let has_chr = lower[1..]
        .iter()
        .any(|h| ["chr", "chrom", "chromosome", "seqname"].contains(&h.as_str()));
    let (mut annotation, mut text, mut keep) = (vec![], vec![], vec![]);
    for (c, name) in lower.iter().enumerate().skip(1) {
        if ANNOTATION_COLUMNS.contains(&name.as_str())
            || (has_chr && ["start", "end", "strand"].contains(&name.as_str()))
        {
            annotation.push(header[c].clone());
            continue;
        }
        let (mut numbers, mut words) = (0usize, 0usize);
        for cell in rows.iter().filter_map(|r| r.get(c)) {
            if cell.parse::<f64>().is_ok_and(f64::is_finite) {
                numbers += 1;
            } else if !is_missing(cell) {
                words += 1;
            }
        }
        if words > numbers {
            text.push(header[c].clone());
        } else {
            keep.push(c);
        }
    }
    let samples: Vec<String> = keep.iter().map(|&c| header[c].clone()).collect();
    let mut genes = vec![];
    let mut data = vec![];
    let mut bad_cells = 0usize;
    for r in rows {
        if r.len() < 2 {
            continue;
        }
        genes.push(r[0].clone());
        let v: Vec<f64> = keep
            .iter()
            .map(|&c| match r.get(c).map(|s| s.parse::<f64>()) {
                Some(Ok(x)) if x.is_finite() => x,
                _ => {
                    bad_cells += 1;
                    f64::NAN
                }
            })
            .collect();
        data.push(v);
    }
    if samples.len() < 4 {
        bail!("need at least 4 samples, found {}", samples.len());
    }
    Ok((
        Matrix {
            genes,
            samples,
            data,
        },
        LoadNotes {
            missing: bad_cells,
            annotation,
            text,
        },
    ))
}

/// Bring the matrix to log2 scale. Returns (note, is_negative_present).
fn to_log(m: &mut Matrix, input_scale: &str) -> (String, bool) {
    let mut vals = 0usize;
    let mut ints = 0usize;
    let mut mx = f64::MIN;
    let mut mn = f64::MAX;
    for row in &m.data {
        for &v in row.iter().step_by(3).filter(|v| v.is_finite()) {
            vals += 1;
            if (v - v.round()).abs() < 1e-9 {
                ints += 1;
            }
            mx = mx.max(v);
            mn = mn.min(v);
        }
    }
    let ns = m.samples.len();
    let libs: Vec<f64> = (0..ns)
        .map(|j| {
            let lib: f64 = m.data.iter().map(|r| r[j]).filter(|v| v.is_finite()).sum();
            lib.max(1.0)
        })
        .collect();
    let med_lib = median(&libs);
    let min_lib = libs.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_lib = libs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let int_frac = ints as f64 / vals.max(1) as f64;
    let auto_counts = mn >= 0.0
        && mx > 100.0
        && (int_frac > 0.9 || (med_lib > 50_000.0 && max_lib / min_lib.max(1.0) > 1.2));

    let mode = match input_scale {
        "counts" => "counts",
        "linear" => "linear",
        "log" => "log",
        _ => {
            if auto_counts {
                "counts"
            } else if mx > 50.0 && mn >= 0.0 {
                "linear"
            } else {
                "log"
            }
        }
    };

    match mode {
        "counts" => {
            for row in m.data.iter_mut() {
                for j in 0..ns {
                    row[j] = (row[j] / libs[j] * 1e6 + 1.0).log2();
                }
            }
            let why = if int_frac > 0.9 {
                "raw counts"
            } else {
                "expected counts (variable library sizes)"
            };
            (format!("input looks like {why} -> log2(CPM+1)"), false)
        }
        "linear" => {
            for row in m.data.iter_mut() {
                for v in row.iter_mut() {
                    *v = (*v + 1.0).log2();
                }
            }
            (
                "input looks like linear-scale expression -> log2(x+1)".into(),
                false,
            )
        }
        _ => ("input assumed already log-scale".into(), mn < 0.0),
    }
}

/// Replace missing values by the gene's mean over the samples that have one, so they pull a sample
/// neither up nor down, and drop genes with no value at all. Call on the log scale.
/// Returns which cells were filled (gene x sample).
fn fill_missing(m: &mut Matrix) -> Vec<Vec<bool>> {
    let has_value: Vec<bool> = m
        .data
        .iter()
        .map(|r| r.iter().any(|v| !v.is_nan()))
        .collect();
    let mut it = has_value.iter();
    m.genes.retain(|_| *it.next().unwrap());
    m.data.retain(|r| r.iter().any(|v| !v.is_nan()));
    m.data
        .iter_mut()
        .map(|row| {
            let missing: Vec<bool> = row.iter().map(|v| v.is_nan()).collect();
            if missing.contains(&true) {
                let seen: Vec<f64> = row.iter().copied().filter(|v| !v.is_nan()).collect();
                let mu = mean(&seen);
                for v in row.iter_mut().filter(|v| v.is_nan()) {
                    *v = mu;
                }
            }
            missing
        })
        .collect()
}

fn marker_rows(m: &Matrix, syms: &[&str], ens: &[&str]) -> Vec<usize> {
    let mut out = vec![];
    for (i, g) in m.genes.iter().enumerate() {
        let base = g.split('.').next().unwrap_or(g);
        let clean = g.split(['|', ' ']).next().unwrap_or(g);
        if syms.iter().any(|s| s.eq_ignore_ascii_case(clean))
            || ens.iter().any(|e| e.eq_ignore_ascii_case(base))
        {
            out.push(i);
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Sex {
    Male,
    Female,
    Ambiguous,
}

fn norm_sex(s: &str) -> Option<Sex> {
    let l = s.trim().to_lowercase();
    if l.starts_with("male") || l == "m" || l == "man" || l == "boy" {
        Some(Sex::Male)
    } else if l.starts_with("female") || l == "f" || l == "woman" || l == "girl" {
        Some(Sex::Female)
    } else {
        None
    }
}

fn two_means_1d(v: &[f64]) -> (f64, f64) {
    let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (mut a, mut b) = (mn, mx);
    for _ in 0..100 {
        let (mut sa, mut na, mut sb, mut nb) = (0.0, 0, 0.0, 0);
        for &x in v {
            if (x - a).abs() <= (x - b).abs() {
                sa += x;
                na += 1;
            } else {
                sb += x;
                nb += 1;
            }
        }
        let (na_, nb_) = (
            if na > 0 { sa / na as f64 } else { a },
            if nb > 0 { sb / nb as f64 } else { b },
        );
        if (na_ - a).abs() < 1e-9 && (nb_ - b).abs() < 1e-9 {
            break;
        }
        a = na_;
        b = nb_;
    }
    (a, b)
}

struct Flag {
    kind: &'static str,
    detail: String,
}

fn push_hint(hints: &mut [Vec<String>], idx: usize, msg: String) {
    if !hints[idx].contains(&msg) {
        hints[idx].push(msg);
    }
}

/// IDs that occur more than once, sorted, as `ID (xN)`; long lists are cut after five.
fn duplicate_ids<'a>(ids: impl Iterator<Item = &'a str>) -> Option<String> {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for id in ids {
        *counts.entry(id).or_default() += 1;
    }
    let dups: Vec<String> = counts
        .into_iter()
        .filter(|&(_, c)| c > 1)
        .map(|(id, c)| format!("{id} (x{c})"))
        .collect();
    if dups.is_empty() {
        return None;
    }
    let more = dups.len().saturating_sub(5);
    let mut shown = dups.into_iter().take(5).collect::<Vec<_>>().join(", ");
    if more > 0 {
        shown.push_str(&format!(", and {more} more"));
    }
    Some(shown)
}

pub fn analyze(o: &Opts) -> Result<Report> {
    let mut notes: Vec<String> = vec![];
    let mut warnings: Vec<String> = vec![];
    let (mut m, loaded) = load_matrix(&o.matrix)?;
    if loaded.missing > 0 {
        warnings.push(format!(
            "warning: {} non-numeric/NA matrix cell(s) treated as missing, not as 0",
            loaded.missing
        ));
    }
    if !loaded.annotation.is_empty() {
        notes.push(format!(
            "annotation column(s) not read as samples: {}",
            loaded.annotation.join(", ")
        ));
    }
    if !loaded.text.is_empty() {
        warnings.push(format!(
            "warning: column(s) holding text instead of numbers were skipped, not read as samples: {}",
            loaded.text.join(", ")
        ));
    }
    if let Some(d) = duplicate_ids(m.samples.iter().map(String::as_str)) {
        warnings.push(format!(
            "warning: duplicate sample IDs in the matrix header: {d}; metadata can only attach to one column of each"
        ));
    }
    if o.gene_map.is_none()
        && let Some(d) = duplicate_ids(m.genes.iter().map(String::as_str))
    {
        warnings.push(format!(
            "warning: duplicate gene IDs in the matrix: {d}; each copy is treated as a separate gene"
        ));
    }
    let empty: Vec<&str> = (0..m.samples.len())
        .filter(|&j| m.data.iter().all(|r| r[j] == 0.0 || r[j].is_nan()))
        .map(|j| m.samples[j].as_str())
        .collect();
    if !empty.is_empty() {
        warnings.push(format!(
            "warning: {} sample(s) have no signal (every value is 0 or missing): {}; failed library or misread column? They will look like outliers in every check",
            empty.len(),
            empty.iter().take(5).copied().collect::<Vec<_>>().join(", ")
        ));
    }
    if let Some(gm) = &o.gene_map {
        let k = apply_gene_map(&mut m, gm)?;
        notes.push(format!(
            "gene map: {k}/{} gene IDs mapped to symbols",
            m.genes.len()
        ));
        if k == 0 {
            warnings.push("warning: no gene IDs matched the map".into());
        }
    }
    let n = m.samples.len();
    let (note, has_neg) = to_log(&mut m, &o.input_scale);
    let filled = fill_missing(&mut m);
    notes.push(format!("{} genes x {} samples; {note}", m.genes.len(), n));

    let mut flags: Vec<Vec<Flag>> = (0..n).map(|_| vec![]).collect();
    let mut swap_hints: Vec<Vec<String>> = (0..n).map(|_| vec![]).collect();

    // ---------- metadata ----------
    let mut meta_cols: Vec<String> = vec![];
    let mut meta: Vec<HashMap<String, String>> = vec![HashMap::new(); n];
    let mut sex_col: Option<String> = None;
    if let Some(mp) = &o.meta {
        let (h, rows) = read_table(mp)?;
        let sc = match &o.sample_col {
            Some(c) => h.iter().position(|x| x == c),
            None => h
                .iter()
                .position(|x| {
                    ["sample", "sample_id", "id", "geo_accession", "run", "title"]
                        .contains(&x.to_lowercase().as_str())
                })
                .or(Some(0)),
        };
        let Some(sc) = sc else {
            bail!("sample column not found in metadata")
        };
        let idx: HashMap<&str, usize> = m
            .samples
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let mut seen = vec![false; n];
        if let Some(d) = duplicate_ids(rows.iter().filter_map(|r| r.get(sc).map(String::as_str))) {
            warnings.push(format!(
                "warning: duplicate sample IDs in the metadata: {d}; the last row of each is used"
            ));
        }
        for r in &rows {
            if let Some(&i) = r.get(sc).and_then(|s| idx.get(s.as_str())) {
                seen[i] = true;
                for (j, col) in h.iter().enumerate() {
                    if j != sc {
                        meta[i].insert(col.clone(), r.get(j).cloned().unwrap_or_default());
                    }
                }
            }
        }
        let matched = seen.iter().filter(|&&b| b).count();
        if matched == 0 {
            bail!(
                "no metadata sample IDs match the matrix columns (matrix e.g. {:?}, metadata e.g. {:?}); try --sample-col",
                &m.samples[..2.min(n)],
                rows.first().and_then(|r| r.get(sc))
            );
        }
        if matched < n {
            warnings.push(format!("warning: metadata matched {matched}/{n} samples; unmatched samples are only checked on expression"));
        }
        meta_cols = h
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != sc)
            .map(|(_, c)| c.clone())
            .collect();
        sex_col = meta_cols
            .iter()
            .find(|c| ["sex", "gender"].contains(&c.to_lowercase().as_str()))
            .cloned();
    }

    // ---------- sex check (2D Y vs XIST + Y-only fallback) ----------
    let yr = marker_rows(&m, Y_GENES, Y_ENSG);
    let xr = marker_rows(&m, X_GENES, X_ENSG);
    let no_marker_value = |rows: &[usize], j: usize| rows.iter().all(|&i| filled[i][j]);
    let mut y_score = vec![f64::NAN; n];
    let mut x_score = vec![f64::NAN; n];
    let mut pred = vec![Sex::Ambiguous; n];
    let mut sexscore = vec![0.0; n];
    let mut ambig_detail: Vec<Option<String>> = vec![None; n];
    let mut has_sex_markers = false;
    if yr.len() >= 2 && !xr.is_empty() {
        has_sex_markers = true;
        for j in 0..n {
            y_score[j] = mean(&yr.iter().map(|&i| m.data[i][j]).collect::<Vec<_>>());
            x_score[j] = mean(&xr.iter().map(|&i| m.data[i][j]).collect::<Vec<_>>());
            sexscore[j] = y_score[j] - x_score[j];
        }
        let (a, b) = two_means_1d(&sexscore);
        let gap = (b - a).abs();
        let thr = if gap >= 3.0 { (a + b) / 2.0 } else { 0.0 };
        let (ya, yb) = two_means_1d(&y_score);
        let (xa, xb) = two_means_1d(&x_score);
        let y_gap = (yb - ya).abs();
        let x_gap = (xb - xa).abs();
        let y_thr = (ya + yb) / 2.0;
        let x_thr = (xa + xb) / 2.0;
        let check_2d = y_gap >= 2.0 && x_gap >= 2.0;
        for j in 0..n {
            if check_2d && y_score[j] > y_thr + 0.5 && x_score[j] > x_thr + 0.5 {
                pred[j] = Sex::Ambiguous;
                ambig_detail[j] = Some(format!(
                    "both Y and XIST elevated (Y={:.1}, XIST={:.1}); possible cross-sex contamination",
                    y_score[j], x_score[j]
                ));
            } else if check_2d && y_score[j] < y_thr - 0.5 && x_score[j] < x_thr - 0.5 {
                pred[j] = Sex::Ambiguous;
                ambig_detail[j] = Some(format!(
                    "both Y and XIST low (Y={:.1}, XIST={:.1}); possible Y-loss, XIST silencing, or low depth",
                    y_score[j], x_score[j]
                ));
            } else if no_marker_value(&yr, j) || no_marker_value(&xr, j) {
                pred[j] = Sex::Ambiguous;
                ambig_detail[j] = Some("Y-gene or XIST values are missing for this sample".into());
            } else if (sexscore[j] - thr).abs() < 1.0 {
                pred[j] = Sex::Ambiguous;
            } else if sexscore[j] > thr {
                pred[j] = Sex::Male;
            } else {
                pred[j] = Sex::Female;
            }
        }
        let nm = pred.iter().filter(|s| **s == Sex::Male).count();
        let nf = pred.iter().filter(|s| **s == Sex::Female).count();
        notes.push(format!(
            "sex markers: {} Y genes, XIST found; predicted {nm} male, {nf} female, {} ambiguous{}",
            yr.len(),
            n - nm - nf,
            if gap < 3.0 {
                " (single-sex-looking cohort; using absolute sign of Y-XIST)"
            } else {
                ""
            }
        ));
    } else if yr.len() >= 2 {
        has_sex_markers = true;
        for j in 0..n {
            y_score[j] = mean(&yr.iter().map(|&i| m.data[i][j]).collect::<Vec<_>>());
            sexscore[j] = y_score[j];
        }
        let (ya, yb) = two_means_1d(&y_score);
        let y_gap = (yb - ya).abs();
        let y_thr = (ya + yb) / 2.0;
        if y_gap >= 2.5 {
            for j in 0..n {
                pred[j] = if no_marker_value(&yr, j) || (y_score[j] - y_thr).abs() < 0.5 {
                    Sex::Ambiguous
                } else if y_score[j] > y_thr {
                    Sex::Male
                } else {
                    Sex::Female
                };
            }
            let nm = pred.iter().filter(|s| **s == Sex::Male).count();
            let nf = pred.iter().filter(|s| **s == Sex::Female).count();
            notes.push(format!("sex markers: {} Y genes (XIST absent; Y-only clustering); predicted {nm} male, {nf} female, {} ambiguous", yr.len(), n - nm - nf));
        } else {
            warnings.push(format!("warning: XIST not found and Y-gene bimodal gap is small ({y_gap:.1}); sex predictions marked Ambiguous"));
        }
    } else {
        warnings.push(format!("warning: sex markers not found ({} Y genes, {} XIST); gene IDs must be symbols (or human Ensembl IDs). Skipping sex check.", yr.len(), xr.len()));
    }
    let mut sex_mm: Vec<usize> = vec![];
    if has_sex_markers && let Some(sc) = &sex_col {
        let mut mism = 0;
        for j in 0..n {
            let Some(ms) = meta[j].get(sc).and_then(|s| norm_sex(s)) else {
                continue;
            };
            if pred[j] != Sex::Ambiguous && pred[j] != ms {
                mism += 1;
                sex_mm.push(j);
                flags[j].push(Flag {
                    kind: "SEX_MISMATCH",
                    detail: format!(
                        "metadata says {:?}, expression says {:?} (score {:+.1})",
                        ms, pred[j], sexscore[j]
                    ),
                });
            } else if pred[j] == Sex::Ambiguous {
                let detail = ambig_detail[j].clone().unwrap_or_else(|| format!("Y/XIST signal is intermediate (score {:+.1}); possible contamination, aneuploidy or low depth", sexscore[j]));
                flags[j].push(Flag {
                    kind: "SEX_AMBIGUOUS",
                    detail,
                });
            }
        }
        notes.push(format!("sex metadata column '{sc}': {mism} mismatches"));
    }

    // ---------- gene selection + PCA ----------
    let excl: std::collections::HashSet<usize> = yr.iter().chain(xr.iter()).cloned().collect();
    let mut cand: Vec<(usize, f64)> = (0..m.genes.len())
        .filter(|i| !excl.contains(i))
        .filter_map(|i| {
            let mu = mean(&m.data[i]);
            let s = sd(&m.data[i]);
            if (has_neg || mu >= 1.0) && s > 0.0 {
                Some((i, s * s))
            } else {
                None
            }
        })
        .collect();
    if cand.len() < 50 {
        cand = (0..m.genes.len())
            .filter(|i| !excl.contains(i))
            .map(|i| (i, sd(&m.data[i]).powi(2)))
            .filter(|(_, v)| *v > 0.0)
            .collect();
    }
    if cand.len() < 10 {
        bail!("too few informative genes ({}) for PCA", cand.len());
    }
    cand.sort_by(|a, b| b.1.total_cmp(&a.1));
    cand.truncate(o.top_genes);
    let g = cand.len();
    let mut x = DMatrix::<f64>::zeros(g, n);
    for (r, (gi, _)) in cand.iter().enumerate() {
        let mu = mean(&m.data[*gi]);
        for j in 0..n {
            x[(r, j)] = m.data[*gi][j] - mu;
        }
    }
    let gram = x.transpose() * &x;
    if !gram.iter().all(|v| v.is_finite()) {
        bail!(
            "expression values are too large to analyse (overflow); check --input-scale and the matrix units"
        );
    }
    // nalgebra's default eigen-solver has no iteration cap; bound it so odd input errors out.
    let Some(eig) = SymmetricEigen::try_new(gram.clone(), f64::EPSILON, 10_000) else {
        bail!("PCA did not converge; the expression matrix looks degenerate or corrupt");
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
    let total: f64 = (0..n).map(|i| gram[(i, i)]).sum();
    let npc = 10.min(n - 1);
    let mut pcs = vec![vec![0.0; npc]; n];
    let mut var_expl = vec![];
    for (k, &oi) in order.iter().take(npc).enumerate() {
        let lam = eig.eigenvalues[oi].max(0.0);
        var_expl.push(lam / total.max(1e-12));
        for (j, pc_row) in pcs.iter_mut().enumerate().take(n) {
            pc_row[k] = eig.eigenvectors[(j, oi)] * lam.sqrt();
        }
    }
    notes.push(format!("PCA on top {g} variable genes (sex markers excluded); PC1-3 explain {:.1}%, {:.1}%, {:.1}%", var_expl[0] * 100.0, var_expl.get(1).copied().unwrap_or(0.0) * 100.0, var_expl.get(2).copied().unwrap_or(0.0) * 100.0));
    let mut corr = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            corr[i][j] = gram[(i, j)] / (gram[(i, i)] * gram[(j, j)]).sqrt().max(1e-12);
        }
    }

    // ---------- label consistency ----------
    let label_cols: Vec<String> = match &o.label_cols {
        Some(s) => s.split(',').map(|x| x.trim().to_string()).collect(),
        None => meta_cols
            .iter()
            .filter(|c| Some(*c) != sex_col.as_ref())
            .filter(|c| {
                ![
                    "title",
                    "geo_accession",
                    "sample",
                    "id",
                    "subject",
                    "patient",
                    "description",
                ]
                .contains(&c.to_lowercase().as_str())
            })
            .filter(|c| {
                let mut d: Vec<&str> = meta
                    .iter()
                    .filter_map(|r| r.get(*c).map(|s| s.as_str()))
                    .filter(|s| !s.is_empty())
                    .collect();
                d.sort();
                d.dedup();
                d.len() >= 2 && d.len() <= 20 && d.len() * 2 <= n
            })
            .cloned()
            .collect(),
    };
    let pc_dist = |i: usize, j: usize| -> f64 {
        (0..npc)
            .map(|c| (pcs[i][c] - pcs[j][c]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let mut mutual_label_pairs: Vec<(usize, usize)> = vec![];
    for col in &label_cols {
        let lab: Vec<Option<String>> = (0..n)
            .map(|j| {
                meta[j]
                    .get(col)
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty() && s != "na" && s != "nan")
            })
            .collect();
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for l in lab.iter().flatten() {
            *counts.entry(l.as_str()).or_default() += 1;
        }
        let usable: Vec<&str> = counts
            .iter()
            .filter(|(_, c)| **c >= 3)
            .map(|(k, _)| *k)
            .collect();
        if usable.len() < 2 {
            notes.push(format!(
                "label '{col}': fewer than 2 classes with >=3 samples; skipped"
            ));
            continue;
        }
        let min_cls = usable.iter().map(|u| counts[u]).min().unwrap_or(3);
        let k = 5.min(min_cls).min(n - 1);
        let mut sugg: Vec<Option<(String, f64)>> = vec![None; n];
        for i in 0..n {
            let Some(own) = &lab[i] else { continue };
            if !usable.contains(&own.as_str()) {
                continue;
            }
            let mut d: Vec<(f64, usize)> = (0..n)
                .filter(|&j| j != i && lab[j].is_some())
                .map(|j| (pc_dist(i, j), j))
                .collect();
            d.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut votes: BTreeMap<&str, usize> = BTreeMap::new();
            let kk = k.min(d.len());
            for (_, j) in d.iter().take(kk) {
                *votes.entry(lab[*j].as_deref().unwrap()).or_default() += 1;
            }
            let (top, tv) = votes
                .iter()
                .max_by_key(|(_, v)| **v)
                .map(|(a, b)| (*a, *b))
                .unwrap();
            let own_v = *votes.get(own.as_str()).unwrap_or(&0);
            if top != own
                && tv as f64 / kk as f64 >= o.knn_frac
                && own_v as f64 / kk as f64 <= 1.0 - o.knn_frac
            {
                sugg[i] = Some((top.to_string(), tv as f64 / kk as f64));
            }
        }
        // hierarchical clustering cut at #classes, as supporting evidence
        let cl = hclust(&corr, usable.len());
        let mut maj: HashMap<usize, (String, f64, usize)> = HashMap::new();
        for c in cl
            .iter()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
        {
            let mem: Vec<usize> = (0..n).filter(|&j| cl[j] == c && lab[j].is_some()).collect();
            let mut v: BTreeMap<&str, usize> = BTreeMap::new();
            for &j in &mem {
                *v.entry(lab[j].as_deref().unwrap()).or_default() += 1;
            }
            if let Some((l, cnt)) = v.iter().max_by_key(|(_, c)| **c) {
                maj.insert(
                    c,
                    (
                        l.to_string(),
                        *cnt as f64 / mem.len().max(1) as f64,
                        mem.len(),
                    ),
                );
            }
        }
        let mut nflag = 0;
        for i in 0..n {
            if let Some((s, frac)) = &sugg[i] {
                nflag += 1;
                let (cm, cp, cs) = maj.get(&cl[i]).cloned().unwrap_or_default();
                let support = if cs >= 3 && cp >= 0.8 && &cm == s {
                    "; hierarchical clustering agrees"
                } else {
                    ""
                };
                flags[i].push(Flag {
                    kind: "LABEL_MISMATCH",
                    detail: format!(
                        "{col}='{}' but {:.0}% of nearest expression neighbours are '{s}'{support}",
                        lab[i].as_deref().unwrap(),
                        frac * 100.0
                    ),
                });
            }
        }
        notes.push(format!("label '{col}': {} classes, {nflag} samples inconsistent with their expression neighbours", usable.len()));
        // Find mutual swap candidates; if multiple, pair closest mutual PC-distance matches
        let mut cands: Vec<(f64, usize, usize)> = vec![];
        for a in 0..n {
            for b in (a + 1)..n {
                if let (Some((sa, _)), Some((sb, _))) = (&sugg[a], &sugg[b])
                    && lab[a].as_deref() == Some(sb.as_str())
                    && lab[b].as_deref() == Some(sa.as_str())
                {
                    cands.push((pc_dist(a, b), a, b));
                }
            }
        }
        cands.sort_by(|u, v| u.0.total_cmp(&v.0));
        let mut paired = vec![false; n];
        for (_, a, b) in cands {
            if !paired[a] && !paired[b] {
                paired[a] = true;
                paired[b] = true;
                mutual_label_pairs.push((a, b));
                push_hint(
                    &mut swap_hints,
                    a,
                    format!("{col} labels look swapped with {}", m.samples[b]),
                );
                push_hint(
                    &mut swap_hints,
                    b,
                    format!("{col} labels look swapped with {}", m.samples[a]),
                );
            }
        }
    }

    // Sex mismatch swap pairing: only pair when unique opposite-sex pair or supported by another swap pair
    if let Some(sc) = &sex_col {
        for (idx_a, &a) in sex_mm.iter().enumerate() {
            for &b in &sex_mm[idx_a + 1..] {
                let (sa, sb) = (
                    meta[a].get(sc).and_then(|s| norm_sex(s)),
                    meta[b].get(sc).and_then(|s| norm_sex(s)),
                );
                if sa == Some(pred[b])
                    && sb == Some(pred[a])
                    && (sex_mm.len() == 2 || mutual_label_pairs.contains(&(a, b)))
                {
                    push_hint(
                        &mut swap_hints,
                        a,
                        format!("sex labels look swapped with {}", m.samples[b]),
                    );
                    push_hint(
                        &mut swap_hints,
                        b,
                        format!("sex labels look swapped with {}", m.samples[a]),
                    );
                }
            }
        }
    }

    // ---------- paired / subject-level check ----------
    if let Some(subj_col) = &o.subject_col {
        let subj: Vec<Option<String>> = (0..n)
            .map(|j| {
                meta[j]
                    .get(subj_col)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .collect();
        let cond_col = o
            .condition_col
            .clone()
            .or_else(|| label_cols.first().cloned());
        let cond: Vec<Option<String>> = (0..n)
            .map(|j| {
                cond_col
                    .as_ref()
                    .and_then(|c| meta[j].get(c))
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty())
            })
            .collect();
        // Condition-residualized correlation so condition effects don't mask subject identity
        let mut cond_groups: HashMap<&str, Vec<usize>> = HashMap::new();
        for (j, c) in cond.iter().enumerate() {
            if let Some(cs) = c {
                cond_groups.entry(cs.as_str()).or_default().push(j);
            }
        }
        let use_resid = !cond_groups.is_empty() && cond_groups.values().all(|v| v.len() >= 2);
        let pair_corr = if use_resid {
            let mut xr = x.clone();
            for members in cond_groups.values() {
                for r in 0..g {
                    let m_c =
                        members.iter().map(|&j| xr[(r, j)]).sum::<f64>() / members.len() as f64;
                    for &j in members {
                        xr[(r, j)] -= m_c;
                    }
                }
            }
            let rg = xr.transpose() * &xr;
            let mut rc = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..n {
                    rc[i][j] = rg[(i, j)] / (rg[(i, i)] * rg[(j, j)]).sqrt().max(1e-12);
                }
            }
            rc
        } else {
            corr.clone()
        };

        // (sample, partner, rank fraction of partner among same-condition samples, similarity gap, better match, n_cands)
        let mut info: Vec<(usize, usize, f64, f64, usize, usize)> = vec![];
        for s in 0..n {
            let Some(ss) = &subj[s] else { continue };
            for p in 0..n {
                if p == s || subj[p].as_ref() != Some(ss) || cond[p].is_none() || cond[p] == cond[s]
                {
                    continue;
                }
                let cands: Vec<usize> = (0..n)
                    .filter(|&q| {
                        q != s
                            && q != p
                            && cond[q] == cond[p]
                            && subj[q].is_some()
                            && subj[q] != subj[s]
                    })
                    .collect();
                if cands.len() < 3 {
                    continue;
                }
                let better = cands
                    .iter()
                    .filter(|&&q| pair_corr[s][q] > pair_corr[s][p])
                    .count();
                let (bq, br) = cands.iter().map(|&q| (q, pair_corr[s][q])).fold(
                    (cands[0], f64::NEG_INFINITY),
                    |a, b| if b.1 > a.1 { b } else { a },
                );
                info.push((
                    s,
                    p,
                    better as f64 / cands.len() as f64,
                    br - pair_corr[s][p],
                    bq,
                    cands.len(),
                ));
            }
        }
        if info.len() >= 6 {
            let mut rf: Vec<f64> = info.iter().map(|t| t.2).collect();
            rf.sort_by(|a, b| a.total_cmp(b));
            let med = rf[rf.len() / 2];
            if med < 0.2 {
                notes.push(format!(
                    "subject effect detectable (median partner rank: top {:.0}%); checking pairs",
                    med * 100.0 + 1.0
                ));
                let mut best_for: HashMap<usize, usize> = HashMap::new();
                let mut partner_of: HashMap<usize, usize> = HashMap::new();
                for (s, p, r, gap, q, k) in info {
                    if r > 0.5 && gap > 0.03 {
                        best_for.insert(s, q);
                        partner_of.insert(s, p);
                        flags[s].push(Flag {
                            kind: "PAIR_MISMATCH",
                            detail: format!("less similar to its {subj_col} partner {} than to {} ({subj_col}={}); {} of {} {} samples from other subjects are more similar to it than that partner", m.samples[p], m.samples[q], subj[q].as_deref().unwrap_or("?"), (r * k as f64).round() as usize, k, cond[p].as_deref().unwrap_or("?")),
                        });
                    }
                }
                // Detect mutual cross-subject swaps (e.g., T03 <-> T09)
                for (&s1, &q1) in &best_for {
                    for (&s2, &q2) in &best_for {
                        if s1 < s2
                            && cond[s1] == cond[s2]
                            && partner_of.get(&s1) == Some(&q2)
                            && partner_of.get(&s2) == Some(&q1)
                        {
                            // s1 (in cond C) is actually from subj[s2], and s2 is from subj[s1]
                            push_hint(
                                &mut swap_hints,
                                s1,
                                format!("paired sample looks swapped with {}", m.samples[s2]),
                            );
                            push_hint(
                                &mut swap_hints,
                                s2,
                                format!("paired sample looks swapped with {}", m.samples[s1]),
                            );
                        }
                    }
                }
            } else {
                notes.push(format!("subject-level similarity is not detectable in this dataset (median partner rank {:.0}%); pair check skipped", med * 100.0));
            }
        } else {
            warnings.push("warning: --subject-col given but fewer than 6 usable cross-condition pairs; pair check skipped".into());
        }
    }

    // ---------- near-duplicates ----------
    let mut ndup = 0;
    for a in 0..n {
        for b in (a + 1)..n {
            if corr[a][b] > o.dup_r {
                ndup += 1;
                flags[a].push(Flag { kind: "NEAR_DUPLICATE", detail: format!("expression almost identical to {} (r={:.4}); duplicated or re-labelled sample?", m.samples[b], corr[a][b]) });
                flags[b].push(Flag { kind: "NEAR_DUPLICATE", detail: format!("expression almost identical to {} (r={:.4}); duplicated or re-labelled sample?", m.samples[a], corr[a][b]) });
            }
        }
    }
    if ndup > 0 {
        notes.push(format!("{ndup} near-duplicate sample pair(s) found"));
    }

    // ---------- genotyping swap / duplicate / contamination checks ----------
    let mut contam_skipped: Vec<Option<String>> = vec![None; n];
    if let Some(gm) = crate::geno::load_geno(&o.geno)? {
        let map = crate::geno::align_samples(&m.samples, &gm.samples);
        notes.push(format!(
            "genotypes loaded: {} sites x {} samples ({} matched expression IDs)",
            gm.n_sites,
            gm.samples.len(),
            map.len()
        ));
        // Per-sample cross-contamination check via intermediate BAF fraction.
        let (mut unscored, mut no_counts) = (0usize, 0usize);
        let (mut shallow, mut unknown_depth) = (0usize, 0usize);
        let min_dp = o.geno.min_contam_dp;
        for (&ei, &gi) in &map {
            let (score, sites) = crate::geno::contamination_score(&gm, gi).unwrap_or((0.0, 0));
            if sites < o.geno.min_sites {
                let inferred = crate::geno::unmeasured_alt_sites(&gm, gi);
                contam_skipped[ei] = Some(if inferred > 0 {
                    no_counts += 1;
                    format!(
                        "no read counts (AD) at {inferred} of {} sites with an alt allele",
                        sites + inferred
                    )
                } else {
                    unscored += 1;
                    format!("only {sites} sites with alt reads")
                });
                continue;
            }
            match crate::geno::informative_depth(&gm, gi) {
                Some(depth) if depth < min_dp as f64 => {
                    shallow += 1;
                    contam_skipped[ei] = Some(format!(
                        "median depth {depth} at {sites} informative sites is below {min_dp}"
                    ));
                    continue;
                }
                Some(_) => {}
                None => unknown_depth += 1,
            }
            if score >= 0.15 {
                flags[ei].push(Flag {
                    kind: "GENO_CONTAMINATION",
                    detail: format!(
                        "{:.0}% of {sites} informative sites show intermediate BAF (0.15-0.35 or 0.65-0.85)",
                        score * 100.0
                    ),
                });
            }
        }
        if unscored > 0 {
            warnings.push(format!(
                "warning: {unscored} sample(s) not checked for contamination: fewer than {} sites with alt reads",
                o.geno.min_sites
            ));
        }
        if no_counts > 0 {
            warnings.push(format!(
                "warning: {no_counts} sample(s) not checked for contamination: no read counts (AD), so fewer than {} sites have a measured allele fraction",
                o.geno.min_sites
            ));
        }
        if shallow > 0 {
            warnings.push(format!(
                "warning: {shallow} sample(s) not checked for contamination: median depth at informative sites below {min_dp} (--geno-min-contam-dp)"
            ));
        }
        if unknown_depth > 0 {
            notes.push(format!(
                "contamination: sequencing depth is unknown for {unknown_depth} sample(s); samples with low depth (below about {min_dp}) may be flagged wrongly"
            ));
        }
        // Pairwise checks across aligned expression samples.
        let mut expr_ids: Vec<(usize, usize)> = map.iter().map(|(&e, &g)| (e, g)).collect();
        expr_ids.sort_unstable_by_key(|&(e, _)| e);
        let subj_col_opt = o.subject_col.as_deref();
        let subject = |j: usize| {
            let s = subj_col_opt.and_then(|c| meta[j].get(c))?.trim();
            (!s.is_empty()).then_some(s)
        };
        let mut too_few_sites = 0usize;
        for ia in 0..expr_ids.len() {
            let (ea, ga) = expr_ids[ia];
            let sa = subject(ea);
            for &(eb, gb) in &expr_ids[ia + 1..] {
                let sb = subject(eb);
                let st = crate::geno::compare_samples(&gm, ga, gb);
                if st.informative_sites < o.geno.min_sites {
                    too_few_sites += 1;
                    continue;
                }
                let matches = st.concordance >= o.geno.concordance_thr && st.ibs0 <= 0.02;
                let mismatches = st.concordance < o.geno.concordance_thr || st.ibs0 > 0.03;
                match (sa, sb) {
                    (Some(a), Some(b)) if a == b && mismatches => {
                        flags[ea].push(Flag {
                            kind: "GENO_PAIR_MISMATCH",
                            detail: format!(
                                "declared same subject '{a}' as {} but genotype concordance is {:.1}% (IBS0={:.3}, n={})",
                                m.samples[eb], st.concordance * 100.0, st.ibs0, st.informative_sites
                            ),
                        });
                        flags[eb].push(Flag {
                            kind: "GENO_PAIR_MISMATCH",
                            detail: format!(
                                "declared same subject '{b}' as {} but genotype concordance is {:.1}% (IBS0={:.3}, n={})",
                                m.samples[ea], st.concordance * 100.0, st.ibs0, st.informative_sites
                            ),
                        });
                    }
                    (Some(a), Some(b)) if a != b && matches => {
                        let msg = format!(
                            "genotypes match {} (different subject '{b}' vs '{a}'; conc={:.1}%, IBS0={:.3}, n={})",
                            m.samples[eb],
                            st.concordance * 100.0,
                            st.ibs0,
                            st.informative_sites
                        );
                        flags[ea].push(Flag { kind: "GENO_SWAP", detail: msg });
                        swap_hints[ea].push(m.samples[eb].clone());
                        let msg_b = format!(
                            "genotypes match {} (different subject '{a}' vs '{b}'; conc={:.1}%, IBS0={:.3}, n={})",
                            m.samples[ea],
                            st.concordance * 100.0,
                            st.ibs0,
                            st.informative_sites
                        );
                        flags[eb].push(Flag { kind: "GENO_SWAP", detail: msg_b });
                        swap_hints[eb].push(m.samples[ea].clone());
                    }
                    (None, None) if matches && st.concordance >= 0.90 && st.ibs0 <= 0.015 => {
                        flags[ea].push(Flag {
                            kind: "GENO_DUPLICATE",
                            detail: format!(
                                "identical genotypes with {} (conc={:.1}%, IBS0={:.3}, n={})",
                                m.samples[eb],
                                st.concordance * 100.0,
                                st.ibs0,
                                st.informative_sites
                            ),
                        });
                        flags[eb].push(Flag {
                            kind: "GENO_DUPLICATE",
                            detail: format!(
                                "identical genotypes with {} (conc={:.1}%, IBS0={:.3}, n={})",
                                m.samples[ea],
                                st.concordance * 100.0,
                                st.ibs0,
                                st.informative_sites
                            ),
                        });
                    }
                    _ => {}
                }
            }
        }
        if too_few_sites > 0 {
            warnings.push(format!(
                "warning: {too_few_sites} sample pair(s) not compared by genotype: fewer than {} shared sites with an alt allele in either sample",
                o.geno.min_sites
            ));
        }
    }

    // ---------- report ----------
    let mut tsv = vec!["sample\tstatus\tpred_sex\tmeta_sex\tsex_score\tflags".to_string()];
    let mut status_v = vec![];
    let mut flags_v = vec![];
    let mut meta_sex_v = vec![];
    for j in 0..n {
        let sw = &swap_hints[j];
        let both = flags[j].iter().any(|f| f.kind == "SEX_MISMATCH")
            && flags[j].iter().any(|f| f.kind == "LABEL_MISMATCH");
        let status = if !sw.is_empty() || both {
            "LIKELY_SWAP"
        } else if !flags[j].is_empty() {
            "REVIEW"
        } else {
            "OK"
        };
        let ms = sex_col
            .as_ref()
            .and_then(|c| meta[j].get(c))
            .cloned()
            .unwrap_or_default();
        let mut fl: Vec<String> = flags[j]
            .iter()
            .map(|f| format!("{}: {}", f.kind, f.detail))
            .collect();
        for s in sw {
            fl.push(format!("SWAP_PAIR: {s}"));
        }
        if let Some(why) = &contam_skipped[j] {
            fl.push(format!("GENO_CONTAMINATION_NOT_CHECKED: {why}"));
        }
        if both && sw.is_empty() {
            fl.push("SWAP_SUSPECT: both sex and group labels disagree with expression; sample identity is probably wrong".into());
        }
        tsv.push(format!(
            "{}\t{status}\t{:?}\t{ms}\t{:.2}\t{}",
            m.samples[j],
            pred[j],
            sexscore[j],
            fl.join(" | ")
        ));
        status_v.push(status.to_string());
        flags_v.push(fl);
        meta_sex_v.push(ms);
    }
    let color_col = label_cols.first().cloned().unwrap_or_default();
    let color_label: Vec<String> = (0..n)
        .map(|j| {
            meta[j]
                .get(&color_col)
                .map(|s| s.trim().to_lowercase())
                .unwrap_or_default()
        })
        .collect();
    Ok(Report {
        samples: m.samples.clone(),
        status: status_v,
        flags: flags_v,
        pred_sex: pred.iter().map(|p| format!("{p:?}")).collect(),
        meta_sex: meta_sex_v,
        sex_score: sexscore,
        has_sex_markers,
        pcs: pcs
            .iter()
            .map(|r| r.iter().take(3).cloned().collect())
            .collect(),
        var_expl,
        color_col,
        color_label,
        notes,
        warnings,
        tsv: tsv.join("\n") + "\n",
    })
}

pub fn run(o: Opts) -> Result<Report> {
    let r = analyze(&o)?;
    let stdout_taken = o.out.as_deref() == Some("-")
        || o.json.as_deref() == Some("-")
        || o.html.as_deref() == Some("-");
    if !o.quiet && !stdout_taken {
        for w in &r.warnings {
            eprintln!("{w}");
        }
        for n in &r.notes {
            outln!("{n}");
        }
        outln!("\nFlagged samples:");
        for (j, sample) in r.samples.iter().enumerate() {
            if r.status[j] != "OK" {
                outln!("  {} [{}]", sample, r.status[j]);
                for f in &r.flags[j] {
                    outln!("      - {f}");
                }
            }
        }
        let nswap = r.count("LIKELY_SWAP");
        let nrev = r.count("REVIEW");
        let nok = r.count("OK");
        outln!(
            "\nsummary: {} samples; {nswap} likely swap, {nrev} to review, {nok} OK",
            r.samples.len()
        );
        outln!(
            "caveat: flags are evidence from expression only; confirm against sample sheets before correcting labels."
        );
    }
    if let Some(out) = &o.out {
        write_output(out, &r.tsv)?;
        if !o.quiet && out != "-" && !stdout_taken {
            outln!("per-sample table written to {out}");
        }
    }
    if let Some(out) = &o.html {
        write_output(out, &html(&r))?;
        if !o.quiet && out != "-" && !stdout_taken {
            outln!("HTML report written to {out}");
        }
    }
    if let Some(out) = &o.json {
        let v: Vec<_> = (0..r.samples.len()).map(|i| serde_json::json!({"sample": r.samples[i], "status": r.status[i], "pred_sex": r.pred_sex[i], "meta_sex": r.meta_sex[i], "sex_score": r.sex_score[i], "flags": r.flags[i]})).collect();
        write_output(out, &serde_json::to_string_pretty(&v)?)?;
        if !o.quiet && out != "-" && !stdout_taken {
            outln!("JSON written to {out}");
        }
    }
    Ok(r)
}

fn html(r: &Report) -> String {
    use crate::report::*;
    let n = r.samples.len();
    let mut labs: Vec<&String> = r.color_label.iter().filter(|l| !l.is_empty()).collect();
    labs.sort();
    labs.dedup();
    let cls = |l: &str| labs.iter().position(|x| x.as_str() == l).unwrap_or(5);
    let nflag = n - r.count("OK");
    let mut b = format!(
        "<div class=\"card\">{n} samples: {} {} &nbsp; {} {} &nbsp; {} {}</div>",
        r.count("OK"),
        pill("OK"),
        r.count("REVIEW"),
        pill("REVIEW"),
        r.count("LIKELY_SWAP"),
        pill("LIKELY_SWAP")
    );
    let mk = |a: usize, c: usize| -> Vec<SPoint> {
        (0..n)
            .map(|i| SPoint {
                x: r.pcs[i][a],
                y: r.pcs[i][c],
                class: cls(&r.color_label[i]),
                label: format!("{} ({})", r.samples[i], r.color_label[i]),
                flagged: r.status[i] != "OK",
            })
            .collect()
    };
    b += &format!("<h2>PCA coloured by {}</h2>", esc(&r.color_col));
    b += &legend(
        &labs
            .iter()
            .enumerate()
            .map(|(i, l)| (i, l.to_string()))
            .collect::<Vec<_>>(),
    );
    if r.pcs[0].len() >= 2 {
        b += &scatter(
            &mk(0, 1),
            &format!("PC1 ({:.0}%)", r.var_expl[0] * 100.0),
            &format!("PC2 ({:.0}%)", r.var_expl[1] * 100.0),
        );
    }
    if r.pcs[0].len() >= 3 {
        b += &scatter(
            &mk(1, 2),
            &format!("PC2 ({:.0}%)", r.var_expl[1] * 100.0),
            &format!("PC3 ({:.0}%)", r.var_expl[2] * 100.0),
        );
    }
    if r.has_sex_markers {
        b += "<h2>Sex score (Y genes minus XIST)</h2>";
        b += &legend(&[
            (0, "metadata male".into()),
            (1, "metadata female".into()),
            (11, "no metadata".into()),
        ]);
        let sp: Vec<SPoint> = (0..n)
            .map(|i| SPoint {
                x: i as f64,
                y: r.sex_score[i],
                class: match r.meta_sex[i].to_lowercase().chars().next() {
                    Some('m') => 0,
                    Some('f') => 1,
                    _ => 11,
                },
                label: format!("{} predicted {}", r.samples[i], r.pred_sex[i]),
                flagged: r.flags[i].iter().any(|f| f.starts_with("SEX")),
            })
            .collect();
        b += &scatter(&sp, "sample index", "Y - XIST (log2)");
    }
    b += &format!("<h2>Flagged samples ({nflag})</h2>");
    if nflag == 0 {
        b += "<p>No samples flagged.</p>";
    } else {
        b += "<table><tr><th>sample</th><th>status</th><th>evidence</th></tr>";
        for i in 0..n {
            if r.status[i] != "OK" {
                b += &format!(
                    "<tr><td>{}</td><td>{}</td><td>{}</td></tr>",
                    esc(&r.samples[i]),
                    pill(&r.status[i]),
                    r.flags[i]
                        .iter()
                        .map(|f| esc(f))
                        .collect::<Vec<_>>()
                        .join("<br>")
                );
            }
        }
        b += "</table>";
    }
    b += "<p class=\"sub\">Flags are expression-only evidence. Confirm against sample sheets or genotypes before relabelling.</p>";
    page("Expression sanity report", "biosanity expr", &b)
}

/// Average-linkage agglomerative clustering on distance 1-r; returns cluster ids for k clusters.
fn hclust(corr: &[Vec<f64>], k: usize) -> Vec<usize> {
    let n = corr.len();
    let mut d: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| 1.0 - corr[i][j]).collect())
        .collect();
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut active: Vec<bool> = vec![true; n];
    let mut count = n;
    while count > k.max(1) {
        let (mut bi, mut bj, mut bd) = (0, 0, f64::INFINITY);
        for i in 0..n {
            if !active[i] {
                continue;
            }
            for j in (i + 1)..n {
                if active[j] && d[i][j] < bd {
                    bd = d[i][j];
                    bi = i;
                    bj = j;
                }
            }
        }
        let (si, sj) = (members[bi].len() as f64, members[bj].len() as f64);
        for t in 0..n {
            if active[t] && t != bi && t != bj {
                let v = (d[bi][t] * si + d[bj][t] * sj) / (si + sj);
                d[bi][t] = v;
                d[t][bi] = v;
            }
        }
        let mv = std::mem::take(&mut members[bj]);
        members[bi].extend(mv);
        active[bj] = false;
        count -= 1;
    }
    let mut out = vec![0; n];
    for i in 0..n {
        if active[i] {
            for &j in &members[i] {
                out[j] = i;
            }
        }
    }
    out
}

/// Parse a GEO series_matrix file into a metadata TSV (one row per sample).
pub fn geo_meta(text: &str) -> String {
    let mut cols: Vec<(String, Vec<String>)> = vec![];
    let mut char_rows: Vec<Vec<String>> = vec![];
    let mut ns = 0usize;
    for line in text.lines() {
        if !line.starts_with("!Sample_") {
            if line.starts_with("!series_matrix_table_begin") {
                break;
            }
            continue;
        }
        let mut parts = line.split('\t');
        let key = parts
            .next()
            .unwrap()
            .trim_start_matches("!Sample_")
            .to_string();
        let vals: Vec<String> = parts
            .map(|s| s.trim().trim_matches('"').to_string())
            .collect();
        ns = ns.max(vals.len());
        if key == "characteristics_ch1" {
            char_rows.push(vals);
        } else if ["geo_accession", "title", "source_name_ch1", "platform_id"]
            .contains(&key.as_str())
        {
            cols.push((key, vals));
        }
    }
    let mut char_cols: Vec<(String, Vec<String>)> = vec![];
    let mut char_idx: HashMap<String, usize> = HashMap::new();
    for vals in char_rows {
        for (i, v) in vals.iter().enumerate() {
            let Some((k, val)) = v.split_once(':') else {
                continue;
            };
            let name = k.trim().to_lowercase().replace(' ', "_");
            let val = val.trim();
            if name.is_empty() || val.is_empty() {
                continue;
            }
            let ci = *char_idx.entry(name.clone()).or_insert_with(|| {
                let idx = char_cols.len();
                char_cols.push((name, vec![String::new(); ns]));
                idx
            });
            if char_cols[ci].1[i].is_empty() {
                char_cols[ci].1[i] = val.to_string();
            } else {
                char_cols[ci].1[i].push_str("; ");
                char_cols[ci].1[i].push_str(val);
            }
        }
    }
    cols.extend(char_cols);
    let mut out = cols
        .iter()
        .map(|c| c.0.clone())
        .collect::<Vec<_>>()
        .join("\t")
        + "\n";
    for i in 0..ns {
        out += &cols
            .iter()
            .map(|c| c.1.get(i).cloned().unwrap_or_default())
            .collect::<Vec<_>>()
            .join("\t");
        out += "\n";
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_dir(tag: &str) -> String {
        let d = std::env::temp_dir().join(format!("biosanity_{tag}_{}", std::process::id()));
        crate::demo::write_all(d.to_str().unwrap()).unwrap();
        d.to_string_lossy().into_owned()
    }

    #[test]
    fn injected_problems_are_found() {
        let d = demo_dir("inj");
        let r = analyze(&Opts::new(
            &format!("{d}/expr_matrix.tsv"),
            Some(&format!("{d}/expr_meta.tsv")),
        ))
        .unwrap();
        assert!(r.flagged("S07", "SEX_MISMATCH"));
        assert_eq!(r.status_of("S12"), "LIKELY_SWAP");
        assert_eq!(r.status_of("S25"), "LIKELY_SWAP");
        assert!(r.flagged("S33", "NEAR_DUPLICATE") && r.flagged("S35", "NEAR_DUPLICATE"));
        assert_eq!(
            r.count("OK"),
            35,
            "unexpected extra flags: {:?}",
            r.samples
                .iter()
                .zip(&r.status)
                .filter(|(_, s)| *s != "OK")
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn duplicate_ids_and_empty_samples_are_warned_about() {
        let d = demo_dir("dups");
        let text = std::fs::read_to_string(format!("{d}/clean_matrix.tsv")).unwrap();
        let mut lines: Vec<String> = text.lines().map(String::from).collect();
        let header: Vec<&str> = lines[0].split('\t').collect();
        let (first, last) = (header[1].to_string(), header.len() - 1);
        // Duplicate a sample ID, zero out the last sample, and repeat the first gene.
        lines[0] = lines[0].replacen(header[last], &first, 1);
        for l in lines.iter_mut().skip(1) {
            let mut f: Vec<String> = l.split('\t').map(String::from).collect();
            f[last] = "0".into();
            *l = f.join("\t");
        }
        lines.push(lines[1].clone());
        let mp = format!("{d}/dups_matrix.tsv");
        std::fs::write(&mp, lines.join("\n")).unwrap();

        let r = analyze(&Opts::new(&mp, Some(&format!("{d}/clean_meta.tsv")))).unwrap();
        let w = r.warnings.join("\n");
        assert!(
            w.contains("duplicate sample IDs in the matrix header"),
            "{w}"
        );
        assert!(w.contains("duplicate gene IDs"), "{w}");
        assert!(w.contains("no signal"), "{w}");

        let clean = analyze(&Opts::new(
            &format!("{d}/clean_matrix.tsv"),
            Some(&format!("{d}/clean_meta.tsv")),
        ))
        .unwrap();
        assert!(clean.warnings.is_empty(), "{:?}", clean.warnings);
    }

    #[test]
    fn duplicate_ids_are_summarised() {
        assert_eq!(duplicate_ids(["a", "b", "c"].into_iter()), None);
        assert_eq!(
            duplicate_ids(["b", "a", "b", "a", "b"].into_iter()).as_deref(),
            Some("a (x2), b (x3)")
        );
        let many: Vec<String> = (0..8)
            .flat_map(|i| [format!("g{i}"), format!("g{i}")])
            .collect();
        let s = duplicate_ids(many.iter().map(String::as_str)).unwrap();
        assert!(s.ends_with("and 3 more"), "{s}");
    }

    #[test]
    fn clean_dataset_has_no_false_positives() {
        let d = demo_dir("clean");
        let r = analyze(&Opts::new(
            &format!("{d}/clean_matrix.tsv"),
            Some(&format!("{d}/clean_meta.tsv")),
        ))
        .unwrap();
        assert_eq!(
            r.count("OK"),
            40,
            "{:?}",
            r.flags.iter().filter(|f| !f.is_empty()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn paired_swap_is_found_only_for_swapped_subjects() {
        let d = demo_dir("pair");
        let mut o = Opts::new(
            &format!("{d}/paired_matrix.tsv"),
            Some(&format!("{d}/paired_meta.tsv")),
        );
        o.subject_col = Some("subject".into());
        let r = analyze(&o).unwrap();
        for s in ["N03", "N09", "T03", "T09"] {
            assert!(r.flagged(s, "PAIR_MISMATCH"), "{s} not flagged");
        }
        assert_eq!(r.count("OK"), 20);
    }

    #[test]
    fn gene_map_renames_ids() {
        let d = std::env::temp_dir().join(format!("bs_map_{}.tsv", std::process::id()));
        std::fs::write(&d, "ENSG00000229807\tXIST\n1007_s_at\tDDR1 /// MIR4640\n").unwrap();
        let mut m = Matrix {
            genes: vec![
                "ENSG00000229807.5".into(),
                "1007_s_at".into(),
                "OTHER".into(),
            ],
            samples: vec![],
            data: vec![],
        };
        let k = apply_gene_map(&mut m, d.to_str().unwrap()).unwrap();
        assert_eq!(k, 2);
        assert_eq!(m.genes, vec!["XIST", "DDR1", "OTHER"]);
        let _ = std::fs::remove_file(d);
    }

    #[test]
    fn geo_meta_parses_characteristics() {
        let t = "!Sample_title\t\"a\"\t\"b\"\n!Sample_geo_accession\t\"GSM1\"\t\"GSM2\"\n!Sample_characteristics_ch1\t\"Sex: male\"\t\"Sex: female\"\n!Sample_characteristics_ch1\t\"tissue: liver\"\t\"tissue: lung\"\n";
        let out = geo_meta(t);
        assert!(out.contains("sex") && out.contains("GSM2\ta\t") || out.contains("GSM1"));
        assert!(out.contains("liver"));
    }

    #[test]
    fn hclust_separates_two_blocks() {
        let n = 6;
        let mut c = vec![vec![0.1; n]; n];
        for (i, row) in c.iter_mut().enumerate().take(n) {
            for (j, cell) in row.iter_mut().enumerate().take(n) {
                if (i < 3) == (j < 3) {
                    *cell = 0.9;
                }
            }
            row[i] = 1.0;
        }
        let cl = hclust(&c, 2);
        assert_eq!(cl[0], cl[2]);
        assert_ne!(cl[0], cl[3]);
    }

    #[test]
    fn geo_meta_handles_misaligned_characteristics() {
        let t = "!Sample_geo_accession\t\"GSM1\"\t\"GSM2\"\n!Sample_characteristics_ch1\t\"sex: male\"\t\"tissue: lung\"\n!Sample_characteristics_ch1\t\"tissue: liver\"\t\"\"\n";
        let out = geo_meta(t);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "geo_accession\tsex\ttissue");
        assert_eq!(lines[1], "GSM1\tmale\tliver");
        assert_eq!(lines[2], "GSM2\t\tlung");
    }

    #[test]
    fn sex_2d_and_y_only_fallback_work() {
        let d = std::env::temp_dir().join(format!("bs_sex2d_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        // 8 samples: 4 male (high Y, low XIST), 3 female (low Y, high XIST), 1 contaminated (high Y + high XIST)
        let mut mat = String::from("gene\tS1\tS2\tS3\tS4\tS5\tS6\tS7\tS8\n");
        let y_vals = [8.0, 8.2, 7.9, 8.1, 0.2, 0.3, 0.1, 8.0];
        let x_vals = [0.2, 0.1, 0.3, 0.2, 9.0, 9.2, 8.8, 8.9];
        for g in ["RPS4Y1", "DDX3Y", "KDM5D"] {
            mat.push_str(g);
            for v in y_vals {
                mat.push_str(&format!("\t{v}"));
            }
            mat.push('\n');
        }
        mat.push_str("XIST");
        for v in x_vals {
            mat.push_str(&format!("\t{v}"));
        }
        mat.push('\n');
        for i in 0..30 {
            mat.push_str(&format!("G{i}"));
            for j in 0..8 {
                mat.push_str(&format!("\t{:.2}", 5.0 + ((i + j) % 5) as f64));
            }
            mat.push('\n');
        }
        let mp = d.join("m.tsv");
        let mt = d.join("meta.tsv");
        std::fs::write(&mp, &mat).unwrap();
        std::fs::write(&mt, "sample\tsex\nS1\tmale\nS2\tmale\nS3\tmale\nS4\tmale\nS5\tfemale\nS6\tfemale\nS7\tfemale\nS8\tfemale\n").unwrap();
        let r = analyze(&Opts::new(mp.to_str().unwrap(), Some(mt.to_str().unwrap()))).unwrap();
        assert!(
            r.flags[7]
                .iter()
                .any(|f| f.contains("both Y and XIST elevated")),
            "{:?}",
            r.flags[7]
        );

        // Y-only fallback (remove XIST)
        let mat_nox: String = mat
            .lines()
            .filter(|l| !l.starts_with("XIST\t"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        std::fs::write(&mp, mat_nox).unwrap();
        let r2 = analyze(&Opts::new(mp.to_str().unwrap(), Some(mt.to_str().unwrap()))).unwrap();
        assert!(r2.has_sex_markers);
        assert_eq!(r2.pred_sex[0], "Male");
        assert_eq!(r2.pred_sex[4], "Female");
        let _ = std::fs::remove_dir_all(&d);
    }

    fn small_matrix(ids: [&str; 6]) -> String {
        let mut mat = format!("gene\t{}\n", ids.join("\t"));
        for i in 0..30 {
            mat.push_str(&format!("G{i}"));
            for j in 0..6 {
                mat.push_str(&format!("\t{:.2}", 5.0 + ((i * 7 + j * 3) % 5) as f64));
            }
            mat.push('\n');
        }
        mat
    }

    #[test]
    fn contamination_is_scored_on_informative_sites_only() {
        let d = std::env::temp_dir().join(format!("bs_contam_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ids = ["S1", "S2", "S3", "S4", "S5", "S6"];
        let mat = small_matrix(ids);
        // S1 is a mixture at 25 of its 50 informative sites, S2 is 0/0 everywhere, the rest are clean.
        let mut baf = format!("variant\t{}\n", ids.join("\t"));
        for i in 0..350 {
            let (s1, clean) = match i {
                0..25 => ("0.25", "0.5"),
                25..50 => ("0.5", "0.5"),
                _ => ("0.0", "0.0"),
            };
            baf.push_str(&format!(
                "v{i}\t{s1}\t0.0\t{clean}\t{clean}\t{clean}\t{clean}\n"
            ));
        }
        let (mp, bp) = (d.join("m.tsv"), d.join("baf.tsv"));
        std::fs::write(&mp, mat).unwrap();
        std::fs::write(&bp, baf).unwrap();
        let mut o = Opts::new(mp.to_str().unwrap(), None);
        o.geno.baf = Some(bp.to_str().unwrap().into());
        let r = analyze(&o).unwrap();
        let hit = |j: usize| r.flags[j].iter().any(|f| f.contains("GENO_CONTAMINATION:"));
        assert!(
            r.flags[0]
                .iter()
                .any(|f| f.contains("50% of 50 informative sites")),
            "{:?}",
            r.flags[0]
        );
        assert!((1..6).all(|j| !hit(j)), "{:?}", r.flags);
        assert!(
            r.warnings
                .iter()
                .any(|w| w.contains("1 sample(s) not checked for contamination")),
            "{:?}",
            r.warnings
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn contamination_needs_enough_depth() {
        let d = std::env::temp_dir().join(format!("bs_contam_dp_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ids = ["LOW", "DEEP", "CLEAN", "FRAC", "S5", "S6"];
        let mat = small_matrix(ids);
        // LOW, DEEP and FRAC all have a BAF of 0.25 everywhere, from 20 reads, 40 reads and unknown depth.
        let mut baf = format!("variant\t{}\n", ids.join("\t"));
        for i in 0..50 {
            baf.push_str(&format!("v{i}\t15:5\t30:10\t20:20\t0.25\t20:20\t20:20\n"));
        }
        let (mp, bp) = (d.join("m.tsv"), d.join("baf.tsv"));
        std::fs::write(&mp, mat).unwrap();
        std::fs::write(&bp, baf).unwrap();
        let mut o = Opts::new(mp.to_str().unwrap(), None);
        o.geno.baf = Some(bp.to_str().unwrap().into());
        let r = analyze(&o).unwrap();
        let has = |r: &Report, j: usize, s: &str| r.flags[j].iter().any(|f| f.starts_with(s));
        let hits = |r: &Report| -> Vec<bool> {
            (0..6).map(|j| has(r, j, "GENO_CONTAMINATION:")).collect()
        };
        assert_eq!(hits(&r), [false, true, false, true, false, false]);
        // The skipped sample says so in its own row, and only that one does.
        let skipped = "GENO_CONTAMINATION_NOT_CHECKED: median depth 20 ";
        assert!(has(&r, 0, skipped), "{:?}", r.flags[0]);
        assert!((1..6).all(|j| !has(&r, j, "GENO_CONTAMINATION_NOT_CHECKED")));
        let warned = |r: &Report| {
            let text = "1 sample(s) not checked for contamination: median depth";
            r.warnings.iter().any(|w| w.contains(text))
        };
        assert!(warned(&r), "{:?}", r.warnings);
        let note = "depth is unknown for 1 sample(s)";
        assert!(r.notes.iter().any(|n| n.contains(note)), "{:?}", r.notes);

        o.geno.min_contam_dp = 20;
        let r = analyze(&o).unwrap();
        assert!(hits(&r)[0] && !warned(&r));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn contamination_needs_read_counts_but_swap_detection_does_not() {
        let d = std::env::temp_dir().join(format!("bs_contam_gt_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ids = ["S1", "S2", "S3", "S4", "S5", "S6"];
        let (mp, vp, tp) = (d.join("m.tsv"), d.join("g.vcf"), d.join("meta.tsv"));
        std::fs::write(&mp, small_matrix(ids)).unwrap();
        std::fs::write(
            &tp,
            "sample\tpatient\nS1\tp1\nS2\tp2\nS3\tp3\nS4\tp4\nS5\tp5\nS6\tp6\n",
        )
        .unwrap();
        // S1 and S2 share every genotype. The first `with_ad` sites have read counts, a quarter alt in S1's hets.
        let run = |with_ad: usize, meta: bool| {
            let mut vcf = format!(
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{}\n",
                ids.join("\t")
            );
            for i in 0..81usize {
                let ad = i < with_ad;
                let fmt = if ad { "GT:AD" } else { "GT" };
                vcf.push_str(&format!("chr1\t{i}\t.\tA\tG\t.\tPASS\t.\t{fmt}"));
                let own = i % 3;
                for (j, g) in [own, own, (i + 1) % 3, i / 3 % 3, i / 9 % 3, (i / 3 + i) % 3]
                    .into_iter()
                    .enumerate()
                {
                    vcf.push_str(["\t0/0", "\t0/1", "\t1/1"][g]);
                    if ad {
                        let het = if j == 0 { ":30,10" } else { ":20,20" };
                        vcf.push_str([":40,0", het, ":0,40"][g]);
                    }
                }
                vcf.push('\n');
            }
            std::fs::write(&vp, vcf).unwrap();
            let mut o = Opts::new(mp.to_str().unwrap(), meta.then(|| tp.to_str().unwrap()));
            o.subject_col = meta.then(|| "patient".to_string());
            o.geno.vcf = Some(vp.to_str().unwrap().into());
            analyze(&o).unwrap()
        };
        let of_kind = |r: &Report, j: usize, kind: &str| -> Vec<String> {
            let mine = r.flags[j].iter().filter(|f| f.starts_with(kind));
            mine.cloned().collect()
        };
        let warned = |r: &Report, k: usize| {
            let text = format!("{k} sample(s) not checked for contamination: no read counts (AD)");
            r.warnings.iter().any(|w| w.contains(&text))
        };

        // GT only: nobody is scored, and each row says why.
        let gt = run(0, false);
        assert!(warned(&gt, 6), "{:?}", gt.warnings);
        for j in 0..6 {
            assert_eq!(
                of_kind(&gt, j, "GENO_CONTAMINATION"),
                [
                    "GENO_CONTAMINATION_NOT_CHECKED: no read counts (AD) at 54 of 54 sites with an alt allele"
                ]
            );
        }

        // 36 sites with AD: S1 is scored on its 24 measured sites only, half of them mixed.
        let part = run(36, false);
        let hit = of_kind(&part, 0, "GENO_CONTAMINATION");
        assert!(
            hit.len() == 1 && hit[0].starts_with("GENO_CONTAMINATION: 50% of 24 "),
            "{hit:?}"
        );
        assert!(of_kind(&part, 1, "GENO_CONTAMINATION").is_empty());

        // 9 sites with AD are too few.
        let few = run(9, false);
        assert!(
            of_kind(&few, 0, "GENO_CONTAMINATION")[0]
                .contains("NOT_CHECKED: no read counts (AD) at 48 of 54")
        );

        // Duplicates and swaps use the genotypes, so they do not depend on AD.
        let full = run(81, false);
        let dup = of_kind(&gt, 0, "GENO_DUPLICATE");
        assert_eq!(
            dup,
            ["GENO_DUPLICATE: identical genotypes with S2 (conc=100.0%, IBS0=0.000, n=54)"]
        );
        let (gt_meta, full_meta) = (run(0, true), run(81, true));
        assert_eq!(of_kind(&gt_meta, 0, "GENO_SWAP").len(), 1);
        assert_eq!(gt_meta.status[..2], ["LIKELY_SWAP", "LIKELY_SWAP"]);
        for j in 0..6 {
            for (a, b) in [(&gt, &full), (&gt_meta, &full_meta)] {
                for kind in ["GENO_DUPLICATE", "GENO_SWAP", "GENO_PAIR_MISMATCH"] {
                    assert_eq!(of_kind(a, j, kind), of_kind(b, j, kind));
                }
            }
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn samples_without_a_subject_are_not_one_subject() {
        let d = std::env::temp_dir().join(format!("bs_nosubj_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ids = ["S1", "S2", "S3", "S4", "S5", "S6"];
        let (mp, vp, tp) = (d.join("m.tsv"), d.join("g.vcf"), d.join("meta.tsv"));
        std::fs::write(&mp, small_matrix(ids)).unwrap();
        std::fs::write(
            &tp,
            "sample\tpatient\nS1\t\nS2\t\nS3\tp3\nS4\tp3\nS5\tp5\nS6\tp6\n",
        )
        .unwrap();
        let mut vcf = format!(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{}\n",
            ids.join("\t")
        );
        for i in 0..81usize {
            vcf.push_str(&format!("chr1\t{i}\t.\tA\tG\t.\tPASS\t.\tGT"));
            for g in [i, i + 1, i / 3, i / 9, i / 27, i / 3 + i] {
                vcf.push_str(["\t0/0", "\t0/1", "\t1/1"][g % 3]);
            }
            vcf.push('\n');
        }
        std::fs::write(&vp, vcf).unwrap();
        let mut o = Opts::new(mp.to_str().unwrap(), Some(tp.to_str().unwrap()));
        o.subject_col = Some("patient".into());
        o.geno.vcf = Some(vp.to_str().unwrap().into());
        let r = analyze(&o).unwrap();
        let bad: Vec<bool> = r
            .flags
            .iter()
            .map(|f| f.iter().any(|x| x.starts_with("GENO_PAIR_MISMATCH")))
            .collect();
        assert_eq!(
            bad,
            [false, false, true, true, false, false],
            "{:?}",
            r.flags
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn non_integer_expected_counts_and_na_warning() {
        let d = std::env::temp_dir().join(format!("bs_expcnt_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let mut mat = String::from("gene\tS1\tS2\tS3\tS4\tS5\tS6\n");
        let libs = [1.0, 1.0, 1.0, 4.0, 4.0, 4.0];
        for i in 0..30 {
            mat.push_str(&format!("G{i}"));
            for (j, &l) in libs.iter().enumerate() {
                if i == 0 && j == 0 {
                    mat.push_str("\tNA");
                } else {
                    mat.push_str(&format!("\t{:.2}", (1000.5 + (i * 10) as f64) * l));
                }
            }
            mat.push('\n');
        }
        let mp = d.join("m.tsv");
        std::fs::write(&mp, mat).unwrap();
        let r = analyze(&Opts::new(mp.to_str().unwrap(), None)).unwrap();
        assert!(
            r.warnings.iter().any(|w| w.contains("non-numeric/NA")),
            "{:?}",
            r.warnings
        );
        assert!(
            r.notes.iter().any(|n| n.contains("expected counts")),
            "{:?}",
            r.notes
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Rewrite the clean demo matrix through `edit(line_no, cells)` and analyse it.
    fn analyze_edited(tag: &str, prefix: &str, edit: impl Fn(usize, &mut Vec<String>)) -> Report {
        let d = demo_dir(tag);
        let text = std::fs::read_to_string(format!("{d}/clean_matrix.tsv")).unwrap();
        let mut out = String::from(prefix);
        for (i, l) in text.lines().enumerate() {
            let mut f: Vec<String> = l.split('\t').map(String::from).collect();
            edit(i, &mut f);
            out.push_str(&f.join("\t"));
            out.push('\n');
        }
        let mp = format!("{d}/{tag}.tsv");
        std::fs::write(&mp, out).unwrap();
        let r = analyze(&Opts::new(&mp, Some(&format!("{d}/clean_meta.tsv")))).unwrap();
        let _ = std::fs::remove_dir_all(&d);
        r
    }

    #[test]
    fn annotation_columns_are_not_samples() {
        let insert = |f: &mut Vec<String>, cells: &[&str]| {
            f.splice(1..1, cells.iter().map(|c| c.to_string()));
        };
        let fc = analyze_edited(
            "featurecounts",
            "# Program:featureCounts v2.0.6\n",
            |i, f| {
                if i == 0 {
                    insert(f, &["Chr", "Start", "End", "Strand", "Length"]);
                } else {
                    insert(f, &["chr1;chr1", "100;900", "200;950", "+;+", "1500"]);
                }
            },
        );
        assert_eq!(
            (fc.samples.len(), fc.count("OK")),
            (40, 40),
            "{:?}",
            fc.samples
        );
        assert!(fc.warnings.is_empty(), "{:?}", fc.warnings);
        assert!(
            fc.notes
                .iter()
                .any(|n| n.contains("Chr, Start, End, Strand, Length"))
        );

        let gct = analyze_edited("gct", "#1.2\n1000\t40\n", |i, f| {
            insert(f, &[if i == 0 { "Description" } else { "a protein" }]);
        });
        assert_eq!(
            (gct.samples.len(), gct.count("OK")),
            (40, 40),
            "{:?}",
            gct.samples
        );

        let gct3 = analyze_edited("gct3", "#1.3\n1000\t40\t1\t1\n", |i, f| {
            insert(f, &[if i == 0 { "pr_name" } else { "a protein" }]);
            if i == 0 {
                let meta = vec!["7"; f.len()].join("\t"); // a numeric sample-metadata row
                f.last_mut().unwrap().push_str(&format!("\n{meta}"));
            }
        });
        assert_eq!(
            (gct3.samples.len(), gct3.count("OK")),
            (40, 40),
            "{:?}",
            gct3.samples
        );
        assert!(
            !gct3.notes.iter().any(|n| n.contains(" 1001 genes")),
            "{:?}",
            gct3.notes
        );

        // Without a chromosome column these are ordinary sample names.
        let named = analyze_edited("startend", "", |i, f| {
            if i == 0 {
                f.push("Start".into());
                f.push("End".into());
            } else {
                f.push(f[1].clone());
                f.push(f[2].clone());
            }
        });
        assert_eq!(named.samples.len(), 42);
    }

    #[test]
    fn missing_values_are_not_zero_expression() {
        // A third of the first sample's genes (not XIST) are NA. Read as 0 it looks like a failed library.
        let r = analyze_edited("missing", "", |i, f| {
            if i % 3 == 1 {
                f[1] = "NA".into();
            }
        });
        assert_eq!(r.count("OK"), 40, "{:?}", r.flags);
        let pc1: Vec<f64> = r.pcs.iter().map(|p| p[0].abs()).collect();
        let others = pc1[1..].iter().cloned().fold(0.0, f64::max);
        assert!(pc1[0] <= others * 1.1, "{} vs {others}", pc1[0]);

        let mut m = Matrix {
            genes: vec!["a".into(), "b".into()],
            samples: vec!["s1".into(), "s2".into(), "s3".into()],
            data: vec![vec![f64::NAN; 3], vec![2.0, f64::NAN, 4.0]],
        };
        assert_eq!(fill_missing(&mut m), vec![vec![false, true, false]]);
        assert_eq!(
            (m.genes, m.data),
            (vec!["b".to_string()], vec![vec![2.0, 3.0, 4.0]])
        );
    }

    #[test]
    fn paired_swap_promotes_to_likely_swap_and_honors_condition_col() {
        let d = demo_dir("pair_swap");
        let mut o = Opts::new(
            &format!("{d}/paired_matrix.tsv"),
            Some(&format!("{d}/paired_meta.tsv")),
        );
        o.subject_col = Some("subject".into());
        o.condition_col = Some("condition".into());
        let r = analyze(&o).unwrap();
        assert_eq!(r.status_of("T03"), "LIKELY_SWAP");
        assert_eq!(r.status_of("T09"), "LIKELY_SWAP");
        assert_eq!(r.count("OK"), 20);
        let _ = std::fs::remove_dir_all(&d);
    }
}
