//! Genotyping-based sample-swap, duplicate, and cross-contamination checks
//! using multi-sample VCF (`GT`/`AD`/`DP`/`GQ`) or B-allele frequency (BAF) tables.

use crate::util::read_text;
use anyhow::{bail, Result};
use std::collections::HashMap;

/// Genotyping input and threshold options attached to `expr::Opts`.
#[derive(Debug, Clone)]
pub struct GenoOpts {
    pub vcf: Option<String>,
    pub baf: Option<String>,
    pub min_dp: usize,
    pub min_sites: usize,
    /// Median depth at a sample's informative sites below which contamination is not scored.
    pub min_contam_dp: usize,
    pub concordance_thr: f64,
}

impl Default for GenoOpts {
    fn default() -> Self {
        Self {
            vcf: None,
            baf: None,
            min_dp: 10,
            min_sites: 20,
            min_contam_dp: 30,
            concordance_thr: 0.85,
        }
    }
}

/// Variant x sample genotype dosage (`0`/`1`/`2`) and B-allele frequency (`[0, 1]`).
#[derive(Debug, Clone)]
pub struct GenoMatrix {
    pub samples: Vec<String>,
    pub n_sites: usize,
    /// `genotypes[sample_idx][site_idx]` -> dosage `0`, `1`, `2` (or `None` if missing/low-DP).
    pub genotypes: Vec<Vec<Option<u8>>>,
    /// `bafs[sample_idx][site_idx]` -> alt allele fraction in `[0.0, 1.0]`.
    pub bafs: Vec<Vec<Option<f64>>>,
    /// Whether the BAF was measured from reads. If not, it is half the genotype dosage, which says
    /// nothing about contamination.
    pub measured: Vec<Vec<bool>>,
    /// `depths[sample_idx][site_idx]` -> reads behind the BAF (`None` if the input does not say).
    pub depths: Vec<Vec<Option<usize>>>,
}

/// Pairwise genotype concordance metrics between two samples.
#[derive(Debug, Clone, Copy)]
pub struct PairGenoStats {
    /// Sites called in both samples.
    pub shared_sites: usize,
    /// Shared sites where at least one sample carries the alt allele. Sites that are 0/0 in both
    /// say nothing about identity, so `concordance` and `ibs0` are fractions of these only.
    pub informative_sites: usize,
    pub concordance: f64,
    pub ibs0: f64,
    pub baf_r: Option<f64>,
}

fn parse_gt_dosage(gt: &str) -> Option<u8> {
    let trimmed = gt.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == "./." || trimmed == ".|." {
        return None;
    }
    let sep = if trimmed.contains('|') { '|' } else { '/' };
    let mut parts = trimmed.split(sep);
    let a = parts.next()?.trim();
    let b = parts.next()?.trim();
    if parts.next().is_some() || a == "." || b == "." {
        return None;
    }
    let ai: u8 = a.parse().ok()?;
    let bi: u8 = b.parse().ok()?;
    if ai > 1 || bi > 1 {
        return None;
    }
    Some(ai + bi)
}

fn parse_ad_baf(ad: &str) -> Option<(f64, usize)> {
    let mut parts = ad.split([',', ':']);
    let r: f64 = parts.next()?.trim().parse().ok()?;
    let a: f64 = parts.next()?.trim().parse().ok()?;
    if !r.is_finite() || !a.is_finite() || r < 0.0 || a < 0.0 {
        return None;
    }
    let dp = r + a;
    if dp <= 0.0 {
        return None;
    }
    Some((a / dp, dp.round() as usize))
}

/// Parses a multi-sample VCF text into a [`GenoMatrix`], filtering calls below `min_dp`
/// or `GQ < 20` when those `FORMAT` fields are present.
pub fn parse_vcf(text: &str, min_dp: usize) -> Result<GenoMatrix> {
    let mut samples: Vec<String> = Vec::new();
    let mut genotypes: Vec<Vec<Option<u8>>> = Vec::new();
    let mut bafs: Vec<Vec<Option<f64>>> = Vec::new();
    let mut measured: Vec<Vec<bool>> = Vec::new();
    let mut depths: Vec<Vec<Option<usize>>> = Vec::new();
    let mut n_sites = 0usize;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("##") {
            continue;
        }
        if line.starts_with("#CHROM") {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 10 {
                bail!("VCF header has no sample columns (expected >= 10 tab-separated columns)");
            }
            samples = cols[9..].iter().map(|s| (*s).trim().to_string()).collect();
            genotypes = vec![Vec::new(); samples.len()];
            bafs = vec![Vec::new(); samples.len()];
            measured = vec![Vec::new(); samples.len()];
            depths = vec![Vec::new(); samples.len()];
            continue;
        }
        if samples.is_empty() {
            bail!("VCF data line encountered before #CHROM header");
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 9 + samples.len() {
            continue;
        }
        let fmt: Vec<&str> = cols[8].split(':').collect();
        let gt_idx = fmt.iter().position(|&k| k == "GT");
        let ad_idx = fmt.iter().position(|&k| k == "AD");
        let dp_idx = fmt.iter().position(|&k| k == "DP");
        let gq_idx = fmt.iter().position(|&k| k == "GQ");

        for si in 0..samples.len() {
            let fields: Vec<&str> = cols[9 + si].split(':').collect();
            let mut dp_ok = true;
            let mut baf_val = None;
            let mut depth = None;

            if let Some(i) = dp_idx
                && let Some(s) = fields.get(i)
                && let Ok(dp) = s.parse::<usize>()
                && dp < min_dp
            {
                dp_ok = false;
            }
            if let Some(i) = ad_idx
                && let Some(s) = fields.get(i)
                && let Some((baf, ad_dp)) = parse_ad_baf(s)
            {
                depth = Some(ad_dp);
                if ad_dp < min_dp {
                    dp_ok = false;
                } else {
                    baf_val = Some(baf);
                }
            }
            if let Some(i) = gq_idx
                && let Some(s) = fields.get(i)
                && let Ok(gq) = s.parse::<f64>()
                && gq.is_finite()
                && gq < 20.0
            {
                dp_ok = false;
            }

            let gt_val = if dp_ok {
                gt_idx
                    .and_then(|i| fields.get(i))
                    .and_then(|s| parse_gt_dosage(s))
            } else {
                None
            };
            if !dp_ok {
                baf_val = None;
            }
            measured[si].push(baf_val.is_some());
            if baf_val.is_none()
                && let Some(d) = gt_val
            {
                baf_val = Some(f64::from(d) * 0.5);
            }
            genotypes[si].push(gt_val);
            bafs[si].push(baf_val);
            depths[si].push(depth);
        }
        n_sites += 1;
    }

    if samples.is_empty() {
        bail!("VCF contains no #CHROM header");
    }
    Ok(GenoMatrix {
        samples,
        n_sites,
        genotypes,
        bafs,
        measured,
        depths,
    })
}

/// Parses a TSV/CSV variant x sample BAF table (`[0, 1]` floats or `ref:alt` counts).
pub fn parse_baf_table(text: &str) -> Result<GenoMatrix> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let header = lines
        .next()
        .ok_or_else(|| anyhow::anyhow!("BAF table is empty"))?;
    let sep = if header.contains('\t') { '\t' } else { ',' };
    let cols: Vec<&str> = header
        .split(sep)
        .map(|s| s.trim().trim_matches('"'))
        .collect();
    if cols.len() < 3 {
        bail!("BAF table must have a variant ID column and at least 2 sample columns");
    }
    let samples: Vec<String> = cols[1..].iter().map(|s| (*s).to_string()).collect();
    let mut genotypes = vec![Vec::new(); samples.len()];
    let mut bafs = vec![Vec::new(); samples.len()];
    let mut measured = vec![Vec::new(); samples.len()];
    let mut depths = vec![Vec::new(); samples.len()];
    let mut n_sites = 0usize;

    for line in lines {
        let fields: Vec<&str> = line
            .split(sep)
            .map(|s| s.trim().trim_matches('"'))
            .collect();
        if fields.len() < 1 + samples.len() {
            continue;
        }
        for si in 0..samples.len() {
            let raw = fields[1 + si];
            let (baf, depth) = if raw.contains(':') || raw.contains('/') {
                parse_ad_baf(&raw.replace('/', ":")).unzip()
            } else {
                let baf = raw.parse::<f64>().ok();
                (
                    baf.filter(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                    None,
                )
            };
            let gt = baf.and_then(|v| {
                if v <= 0.15 {
                    Some(0u8)
                } else if (0.35..=0.65).contains(&v) {
                    Some(1u8)
                } else if v >= 0.85 {
                    Some(2u8)
                } else {
                    None
                }
            });
            bafs[si].push(baf);
            measured[si].push(baf.is_some());
            depths[si].push(depth);
            genotypes[si].push(gt);
        }
        n_sites += 1;
    }

    Ok(GenoMatrix {
        samples,
        n_sites,
        genotypes,
        bafs,
        measured,
        depths,
    })
}

/// Loads a [`GenoMatrix`] from either `--vcf` or `--baf` (supports `.gz`).
pub fn load_geno(opts: &GenoOpts) -> Result<Option<GenoMatrix>> {
    if let Some(ref path) = opts.vcf {
        let text = read_text(path)?;
        return Ok(Some(parse_vcf(&text, opts.min_dp)?));
    }
    if let Some(ref path) = opts.baf {
        let text = read_text(path)?;
        return Ok(Some(parse_baf_table(&text)?));
    }
    Ok(None)
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let n = xs.len();
    if n < 3 || n != ys.len() {
        return None;
    }
    let mx = xs.iter().sum::<f64>() / n as f64;
    let my = ys.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let den = (dx2 * dy2).sqrt();
    (den > 1e-12).then_some(num / den)
}

/// Compares two samples across shared called sites, ignoring sites that are 0/0 in both.
pub fn compare_samples(gm: &GenoMatrix, a: usize, b: usize) -> PairGenoStats {
    let mut shared = 0usize;
    let mut informative = 0usize;
    let mut exact = 0usize;
    let mut ibs0_cnt = 0usize;
    let mut xs = Vec::new();
    let mut ys = Vec::new();

    for s in 0..gm.n_sites {
        if let (Some(ga), Some(gb)) = (gm.genotypes[a][s], gm.genotypes[b][s]) {
            shared += 1;
            if ga > 0 || gb > 0 {
                informative += 1;
                if ga == gb {
                    exact += 1;
                } else if ga.abs_diff(gb) == 2 {
                    ibs0_cnt += 1;
                }
            }
        }
        if let (Some(ba), Some(bb)) = (gm.bafs[a][s], gm.bafs[b][s]) {
            xs.push(ba);
            ys.push(bb);
        }
    }

    let concordance = if informative > 0 {
        exact as f64 / informative as f64
    } else {
        0.0
    };
    let ibs0 = if informative > 0 {
        ibs0_cnt as f64 / informative as f64
    } else {
        0.0
    };
    PairGenoStats {
        shared_sites: shared,
        informative_sites: informative,
        concordance,
        ibs0,
        baf_r: pearson_r(&xs, &ys),
    }
}

/// BAF and depth of the sites that can show contamination of `sample`.
///
/// A site that is 0/0 in both the sample and its contaminant has a BAF near zero whatever the
/// mixture, so it is left out: 0/0 or no genotype call, and a BAF below the mixture zone. A 0/0 call
/// inside the zone is kept, because the alt reads must come from somewhere. Sites without a measured
/// BAF are left out too, see [`unmeasured_alt_sites`].
fn informative_sites(
    gm: &GenoMatrix,
    sample: usize,
) -> impl Iterator<Item = (f64, Option<usize>)> + '_ {
    gm.bafs[sample]
        .iter()
        .zip(&gm.genotypes[sample])
        .zip(&gm.measured[sample])
        .zip(&gm.depths[sample])
        .filter(|&((_, &measured), _)| measured)
        .filter_map(|(((&b, &gt), _), &dp)| b.map(|v| (v, gt, dp)))
        .filter(|&(v, gt, _)| v > 0.15 || gt.unwrap_or(0) != 0)
        .map(|(v, _, dp)| (v, dp))
}

/// Number of sites where `sample` is called with an alt allele but the input gives no read counts.
pub fn unmeasured_alt_sites(gm: &GenoMatrix, sample: usize) -> usize {
    gm.genotypes[sample]
        .iter()
        .zip(&gm.measured[sample])
        .filter(|&(gt, &measured)| !measured && gt.unwrap_or(0) > 0)
        .count()
}

/// Median depth at the informative sites of `sample`, or `None` if fewer than half of them have one.
///
/// The median, because a few very deep sites (repeats, copy gains) raise the mean of a sample whose
/// typical site is too shallow to tell a heterozygote from a mixture.
pub fn informative_depth(gm: &GenoMatrix, sample: usize) -> Option<f64> {
    let all: Vec<Option<usize>> = informative_sites(gm, sample).map(|(_, dp)| dp).collect();
    let mut known: Vec<usize> = all.iter().flatten().copied().collect();
    if known.is_empty() || known.len() * 2 < all.len() {
        return None;
    }
    known.sort_unstable();
    let mid = known.len() / 2;
    Some(if known.len() % 2 == 1 {
        known[mid] as f64
    } else {
        (known[mid - 1] + known[mid]) as f64 / 2.0
    })
}

/// Fraction of informative BAF sites falling in the intermediate mixture zone
/// `(0.15, 0.35) U (0.65, 0.85)`, indicative of sample cross-contamination, and the number of
/// informative sites (`None` if there are none). Shallow sites scatter into the zone by chance, so
/// check [`informative_depth`] first.
pub fn contamination_score(gm: &GenoMatrix, sample: usize) -> Option<(f64, usize)> {
    let mut total = 0usize;
    let mut mixed = 0usize;
    for (v, _) in informative_sites(gm, sample) {
        total += 1;
        if (v > 0.15 && v < 0.35) || (v > 0.65 && v < 0.85) {
            mixed += 1;
        }
    }
    (total > 0).then_some((mixed as f64 / total as f64, total))
}

/// Maps expression sample index -> genotype sample index by exact ID match.
pub fn align_samples(expr_samples: &[String], geno_samples: &[String]) -> HashMap<usize, usize> {
    let lookup: HashMap<&str, usize> = geno_samples
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut out = HashMap::new();
    for (ei, name) in expr_samples.iter().enumerate() {
        if let Some(&gi) = lookup.get(name.as_str()) {
            out.insert(ei, gi);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcf_detects_matching_pair_swap_and_contamination() {
        let mut lines = vec![
            "##fileformat=VCFv4.2".to_string(),
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3\tCONTAM".to_string(),
        ];
        // S1 and S2 are genetically identical; S3 differs; CONTAM has intermediate BAF.
        for i in 0..30 {
            let g1 = if i % 3 == 0 {
                "0/0:30,0:30:99"
            } else if i % 3 == 1 {
                "0/1:15,15:30:99"
            } else {
                "1/1:0,30:30:99"
            };
            let g3 = if i % 3 == 0 {
                "1/1:0,30:30:99"
            } else if i % 3 == 1 {
                "0/0:30,0:30:99"
            } else {
                "0/1:15,15:30:99"
            };
            let gc = if i % 2 == 0 {
                "0/1:22,8:30:99" // BAF = 0.267 (mixed)
            } else {
                "0/1:8,22:30:99" // BAF = 0.733 (mixed)
            };
            lines.push(format!("chr1\t{}\t.\tA\tG\t.\tPASS\t.\tGT:AD:DP:GQ\t{g1}\t{g1}\t{g3}\t{gc}", 100 + i));
        }
        let gm = parse_vcf(&lines.join("\n"), 10).unwrap();
        assert_eq!(gm.samples.len(), 4);
        assert_eq!(gm.n_sites, 30);

        let same = compare_samples(&gm, 0, 1);
        assert_eq!(same.shared_sites, 30);
        assert!((same.concordance - 1.0).abs() < 1e-12);
        assert_eq!(same.ibs0, 0.0);

        let diff = compare_samples(&gm, 0, 2);
        assert!(diff.concordance < 0.1);
        assert!(diff.ibs0 > 0.3);

        let (c_score, c_sites) = contamination_score(&gm, 3).unwrap();
        assert_eq!(c_sites, 30);
        assert!((c_score - 1.0).abs() < 1e-12);
    }

    #[test]
    fn sites_that_are_hom_ref_in_both_do_not_count_as_agreement() {
        // 400 sites are 0/0 in both; at the other 40 the samples share only a quarter of genotypes.
        let mut a = vec![Some(0u8); 400];
        let mut b = a.clone();
        for i in 0..40 {
            a.push(Some(1));
            b.push(Some(if i % 4 == 0 { 1 } else { 0 }));
        }
        let gm = GenoMatrix {
            samples: vec!["A".into(), "B".into()],
            n_sites: a.len(),
            bafs: vec![vec![None; a.len()]; 2],
            measured: vec![vec![false; a.len()]; 2],
            depths: vec![vec![None; a.len()]; 2],
            genotypes: vec![a, b],
        };
        let st = compare_samples(&gm, 0, 1);
        assert_eq!((st.shared_sites, st.informative_sites), (440, 40));
        assert!((st.concordance - 0.25).abs() < 1e-12, "{st:?}");
    }

    #[test]
    fn contamination_score_ignores_sites_that_are_hom_ref() {
        // 300 plain 0/0 sites, 30 clean hets, and 10 sites called 0/0 where a quarter of the reads is alt.
        let mut gts = vec![Some(0u8); 300];
        let mut bafs = vec![Some(0.01); 300];
        gts.extend(vec![Some(1); 30]);
        bafs.extend(vec![Some(0.5); 30]);
        gts.extend(vec![Some(0); 10]);
        bafs.extend(vec![Some(0.25); 10]);
        let n_sites = gts.len();
        let gm = GenoMatrix {
            samples: vec!["MIX".into(), "REF".into()],
            n_sites,
            genotypes: vec![gts, vec![Some(0); n_sites]],
            bafs: vec![bafs, vec![Some(0.0); n_sites]],
            measured: vec![vec![true; n_sites]; 2],
            depths: vec![vec![None; n_sites]; 2],
        };
        assert_eq!(contamination_score(&gm, 0), Some((0.25, 40)));
        // No informative site left: no score, not a score of zero.
        assert_eq!(contamination_score(&gm, 1), None);
    }

    #[test]
    fn informative_depth_is_the_median_over_sites_with_alt_reads() {
        // A: deep 0/0 sites and one very deep het must not hide that the typical het has 20 reads.
        // B: depth is known at one of three informative sites. C: fractions only.
        let text = "v\tA\tB\tC\n1\t500:0\t50:50\t0.5\n2\t10:10\t0.5\t0.5\n3\t10:10\t0.5\t0.5\n4\t900:900\t0.0\t0.5\n";
        let gm = parse_baf_table(text).unwrap();
        assert_eq!(informative_depth(&gm, 0), Some(20.0));
        assert_eq!(informative_depth(&gm, 1), None);
        assert_eq!(informative_depth(&gm, 2), None);

        // VCF: the reads in AD. Without AD there is no measured fraction, whatever DP says.
        let head = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA";
        for (fmt, call, want) in [
            ("GT:AD:DP", "0/1:12,12:40", Some(24.0)),
            ("GT:DP", "0/1:40", None),
            ("GT", "0/1", None),
        ] {
            let vcf = format!("{head}\nchr1\t1\t.\tA\tG\t.\tPASS\t.\t{fmt}\t{call}\n");
            let gm = parse_vcf(&vcf, 10).unwrap();
            assert_eq!(informative_depth(&gm, 0), want, "{fmt}");
            assert_eq!(contamination_score(&gm, 0).is_some(), want.is_some());
            assert_eq!(unmeasured_alt_sites(&gm, 0), usize::from(want.is_none()));
        }
    }

    #[test]
    fn baf_table_parses_floats_and_counts() {
        let text = "variant\tA\tB\nv1\t0.02\t18:2\nv2\t0.98\t0.01\nv3\t0.51\t0.49\n";
        let gm = parse_baf_table(text).unwrap();
        assert_eq!(gm.n_sites, 3);
        let st = compare_samples(&gm, 0, 1);
        assert_eq!(st.shared_sites, 3);
        assert!(st.ibs0 > 0.2);
    }
}
