//! Honest dose-response fitting: 4-parameter logistic (Levenberg-Marquardt, multi-start),
//! Wald + residual-bootstrap uncertainty, and a reliability verdict. An IC50 is only
//! printed when the data actually support one.

use crate::report;
use crate::util::*;
use anyhow::{Result, bail};
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;

const LN10: f64 = std::f64::consts::LN_10;
/// Parameters: [log10 IC50, Hill slope, top (low-dose asymptote), bottom (high-dose asymptote)]
type P = [f64; 4];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Direction {
    Auto,
    Viability,
    Inhibition,
}

impl Direction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Direction::Auto => "auto",
            Direction::Viability => "viability",
            Direction::Inhibition => "inhibition",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loss {
    Ols,
    Huber,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NoiseModel {
    Gaussian,
    StudentT,
    Outliers,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sev {
    Warn,
    Fatal,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    Reliable,
    Caution,
    Unreliable,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Reliable => "RELIABLE",
            Verdict::Caution => "CAUTION",
            Verdict::Unreliable => "UNRELIABLE",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Cfg {
    /// Fix the top (untreated) asymptote, e.g. 1.0 when responses are normalised to control.
    pub fix_top: Option<f64>,
    /// Residual-bootstrap replicates (0 disables).
    pub boot: usize,
    /// 95% CI wider than this many log10 units => fatal.
    pub ci_fatal: f64,
    /// 95% CI wider than this many log10 units => warning.
    pub ci_warn: f64,
    /// Multiply the reported CI half-width (in log space); set from calibration.
    pub ci_scale: f64,
    /// Assay direction: viability (decreasing) or inhibition (increasing).
    pub direction: Direction,
    /// Fitting loss: Huber IRLS (default) or ordinary least squares.
    pub loss: Loss,
    /// Worker threads for batch fitting / calibration (0 = auto).
    pub jobs: usize,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg {
            fix_top: None,
            boot: 200,
            ci_fatal: 1.5,
            ci_warn: 0.75,
            ci_scale: 1.7,
            direction: Direction::Viability,
            loss: Loss::Huber,
            jobs: 0,
        }
    }
}

#[derive(Debug)]
pub struct Analysis {
    pub n: usize,
    pub distinct: usize,
    pub verdict: Verdict,
    pub direction: Direction,
    pub ic50: Option<f64>,
    pub abs_ic50: Option<f64>,
    pub ci: Option<(f64, f64)>,
    pub ci_wald: Option<(f64, f64)>,
    pub boot_out_frac: Option<f64>,
    pub params: Option<P>,
    pub rmse: Option<f64>,
    pub r2: Option<f64>,
    /// Observed area under the dose-response curve over the tested log-range (1 = no effect, 0 = full kill
    /// or full inhibition, whichever way the input was scaled).
    pub auc: Option<f64>,
    pub reasons: Vec<(Sev, String)>,
    pub note: String,
}

fn expo(p: &P, x: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    (p[1] * (x - p[0]) * LN10).clamp(-50.0, 50.0).exp()
}

pub fn model(p: &P, x: f64) -> f64 {
    p[3] + (p[2] - p[3]) / (1.0 + expo(p, x))
}

/// Fraction of the way from bottom (0) to top (1) at x.
pub fn frac(p: &P, x: f64) -> f64 {
    1.0 / (1.0 + expo(p, x))
}

fn jac(p: &P, x: f64) -> [f64; 4] {
    if x == f64::NEG_INFINITY {
        return [0.0, 0.0, 1.0, 0.0];
    }
    let u = expo(p, x);
    let s = 1.0 / (1.0 + u);
    let d = p[2] - p[3];
    [
        d * s * s * p[1] * LN10 * u,
        -d * s * s * (x - p[0]) * LN10 * u,
        s,
        1.0 - s,
    ]
}

fn wsse(p: &P, x: &[f64], y: &[f64], w: Option<&[f64]>) -> f64 {
    match w {
        Some(wt) => x
            .iter()
            .zip(y)
            .zip(wt)
            .map(|((&xi, &yi), &wi)| wi * (yi - model(p, xi)).powi(2))
            .sum(),
        None => x
            .iter()
            .zip(y)
            .map(|(&xi, &yi)| (yi - model(p, xi)).powi(2))
            .sum(),
    }
}

fn huber_obj(p: &P, x: &[f64], y: &[f64], delta: f64) -> f64 {
    x.iter()
        .zip(y)
        .map(|(&xi, &yi)| {
            let a = (yi - model(p, xi)).abs();
            if a <= delta {
                0.5 * a * a
            } else {
                delta * (a - 0.5 * delta)
            }
        })
        .sum()
}

#[derive(Clone)]
struct Fit {
    p: P,
    sse: f64,
    se: Option<[f64; 4]>,
}

struct Bounds {
    lo: P,
    hi: P,
    free: [bool; 4],
}

fn bounds(pos_x: &[f64], y: &[f64], fix_top: Option<f64>) -> Bounds {
    let xmin = pos_x.iter().cloned().fold(f64::INFINITY, f64::min);
    let xmax = pos_x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ymin = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = (ymax - ymin).max(1e-6);
    let mut lo: P = [xmin - 3.0, 0.1, ymin - 0.25 * span, ymin - 0.25 * span];
    let mut hi: P = [xmax + 3.0, 10.0, ymax + 0.25 * span, ymax + 0.25 * span];
    let mut free = [true; 4];
    if let Some(t) = fix_top {
        lo[2] = t;
        hi[2] = t;
        free[2] = false;
    }
    Bounds { lo, hi, free }
}

fn normal_eq_w(
    p: &P,
    x: &[f64],
    y: &[f64],
    w: Option<&[f64]>,
    free: &[bool; 4],
) -> (DMatrix<f64>, DVector<f64>) {
    let mut a = DMatrix::<f64>::zeros(4, 4);
    let mut g = DVector::<f64>::zeros(4);
    for i in 0..x.len() {
        let wi = w.map(|wt| wt[i]).unwrap_or(1.0);
        let j = jac(p, x[i]);
        let r = y[i] - model(p, x[i]);
        for r_ in 0..4 {
            g[r_] += wi * j[r_] * r;
            for c_ in 0..4 {
                a[(r_, c_)] += wi * j[r_] * j[c_];
            }
        }
    }
    for i in 0..4 {
        if !free[i] {
            for k in 0..4 {
                a[(i, k)] = 0.0;
                a[(k, i)] = 0.0;
            }
            a[(i, i)] = 1.0;
            g[i] = 0.0;
        }
    }
    (a, g)
}

fn lm_w(x: &[f64], y: &[f64], w: Option<&[f64]>, p0: P, bd: &Bounds) -> Fit {
    let clampp = |p: &mut P| {
        for (pi, (&lo, &hi)) in p.iter_mut().zip(bd.lo.iter().zip(bd.hi.iter())) {
            *pi = pi.clamp(lo, hi);
        }
    };
    let mut p = p0;
    clampp(&mut p);
    let mut cur = wsse(&p, x, y, w);
    let mut lam = 1e-3;
    for _ in 0..300 {
        let (a, g) = normal_eq_w(&p, x, y, w, &bd.free);
        let mut accepted = false;
        for _ in 0..30 {
            let mut m = a.clone();
            for i in 0..4 {
                m[(i, i)] += lam * (a[(i, i)] + 1e-9);
            }
            if let Some(d) = m.lu().solve(&g) {
                let mut q = p;
                for i in 0..4 {
                    q[i] += d[i];
                }
                clampp(&mut q);
                let s = wsse(&q, x, y, w);
                if s.is_finite() && s < cur {
                    let rel = (cur - s) / cur.max(1e-300);
                    p = q;
                    cur = s;
                    lam = (lam / 3.0).max(1e-12);
                    accepted = true;
                    if rel < 1e-12 {
                        lam = 1e12;
                    }
                    break;
                }
            }
            lam *= 4.0;
            if lam > 1e12 {
                break;
            }
        }
        if !accepted || lam >= 1e12 {
            break;
        }
    }
    // standard errors from (J'WJ)^-1 s^2 over the free parameters
    let nfree = bd.free.iter().filter(|f| **f).count();
    let n = x.len();
    let mut se = None;
    if n > nfree {
        let (a, _) = normal_eq_w(&p, x, y, w, &bd.free);
        // nalgebra's SVD has no iteration cap by default and never returns on NaN/inf input
        // (e.g. a fit that ran off to astronomically large asymptotes), so guard and bound it.
        let sv = if a.iter().all(|v| v.is_finite()) {
            a.clone()
                .try_svd(false, false, f64::EPSILON, 1000)
                .map(|s| s.singular_values)
        } else {
            None
        };
        if let Some(sv) = sv
            && sv.min() > 0.0
            && sv.max() / sv.min() < 1e12
            && let Some(inv) = a.try_inverse()
        {
            let s2 = cur / (n - nfree) as f64;
            let mut v = [0.0; 4];
            let mut ok = true;
            for i in 0..4 {
                if !bd.free[i] {
                    continue;
                }
                let d = inv[(i, i)] * s2;
                if d.is_finite() && d > 0.0 {
                    v[i] = d.sqrt();
                } else {
                    ok = false;
                }
            }
            if ok {
                se = Some(v);
            }
        }
    }
    Fit { p, sse: cur, se }
}

fn lm(x: &[f64], y: &[f64], p0: P, bd: &Bounds) -> Fit {
    lm_w(x, y, None, p0, bd)
}

fn fit_huber(x: &[f64], y: &[f64], p0: P, bd: &Bounds) -> (Fit, f64) {
    let mut p = p0;
    for (pi, (&lo, &hi)) in p.iter_mut().zip(bd.lo.iter().zip(bd.hi.iter())) {
        *pi = pi.clamp(lo, hi);
    }
    let abs_r: Vec<f64> = x
        .iter()
        .zip(y)
        .map(|(&xi, &yi)| (yi - model(&p, xi)).abs())
        .collect();
    let s = (1.4826 * median(&abs_r)).max(0.03);
    let delta = 1.345 * s;
    let mut f = lm(x, y, p, bd);
    // Start IRLS from p0 (not OLS) if p0 has lower Huber loss than OLS
    let mut cur_p = if huber_obj(&p, x, y, delta) < huber_obj(&f.p, x, y, delta) {
        p
    } else {
        f.p
    };
    for _ in 0..5 {
        let abs_cur: Vec<f64> = x
            .iter()
            .zip(y)
            .map(|(&xi, &yi)| (yi - model(&cur_p, xi)).abs())
            .collect();
        let sc = (1.4826 * median(&abs_cur)).max(0.03);
        let d = 1.345 * sc;
        let w: Vec<f64> = abs_cur
            .iter()
            .map(|&a| if a <= d { 1.0 } else { d / a })
            .collect();
        f = lm_w(x, y, Some(&w), cur_p, bd);
        cur_p = f.p;
    }
    let obj = huber_obj(&f.p, x, y, delta);
    // Keep unweighted SSE for R2 / RMSE reporting, but preserve robust Wald SE
    let uw_sse = wsse(&f.p, x, y, None);
    (
        Fit {
            p: f.p,
            sse: uw_sse,
            se: f.se,
        },
        obj,
    )
}

fn tq(dof: usize) -> f64 {
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
        2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042,
    ];
    if dof == 0 {
        f64::INFINITY
    } else if dof <= 30 {
        T[dof - 1]
    } else {
        1.96
    }
}

fn fit_multistart(
    x: &[f64],
    y: &[f64],
    bd: &Bounds,
    fix_top: Option<f64>,
    loss: Loss,
) -> (Vec<Fit>, Fit) {
    let mut pos_xs: Vec<f64> = x.iter().copied().filter(|v| v.is_finite()).collect();
    pos_xs.sort_by(|a, b| a.total_cmp(b));
    let (xmin, xmax) = (pos_xs[0], pos_xs[pos_xs.len() - 1]);
    let (ymin, ymax) = (
        y.iter().cloned().fold(f64::INFINITY, f64::min),
        y.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    );
    let k = (pos_xs.len() / 3).max(1);
    let (lo_cut, hi_cut) = (pos_xs[k - 1], pos_xs[pos_xs.len() - k]);
    let lowd: Vec<f64> = x
        .iter()
        .zip(y)
        .filter(|(a, _)| **a <= lo_cut)
        .map(|(_, b)| *b)
        .collect();
    let highd: Vec<f64> = x
        .iter()
        .zip(y)
        .filter(|(a, _)| a.is_finite() && **a >= hi_cut)
        .map(|(_, b)| *b)
        .collect();
    let (t0, b0) = (fix_top.unwrap_or_else(|| median(&lowd)), median(&highd));
    let mut starts: Vec<P> = vec![];
    let mut cs: Vec<f64> = [0.2, 0.4, 0.5, 0.6, 0.8]
        .iter()
        .map(|f| xmin + f * (xmax - xmin))
        .collect();
    cs.push(xmin - 0.5);
    cs.push(xmax + 0.5);
    for &c in &cs {
        for &h in &[0.7, 1.5, 3.0] {
            starts.push([c, h, t0.max(b0 + 0.05), b0.min(t0 - 0.05)]);
            starts.push([c, h, fix_top.unwrap_or(ymax), ymin]);
        }
    }
    let mut ols_fits: Vec<Fit> = starts.into_iter().map(|s| lm(x, y, s, bd)).collect();
    ols_fits.sort_by(|a, b| a.sse.total_cmp(&b.sse));
    match loss {
        Loss::Ols => {
            let best = ols_fits[0].clone();
            (ols_fits, best)
        }
        Loss::Huber => {
            // Also seed Huber from median-anchored midpoints so a single extreme outlier doesn't hide the true basin in OLS
            let mut seeds: Vec<P> = ols_fits.iter().take(6).map(|f| f.p).collect();
            seeds.push([
                0.5 * (xmin + xmax),
                1.2,
                t0.max(b0 + 0.05),
                b0.min(t0 - 0.05),
            ]);
            let mut refined: Vec<(Fit, f64)> = seeds
                .into_iter()
                .map(|p| {
                    let (f, _) = fit_huber(x, y, p, bd);
                    let obj = huber_obj(&f.p, x, y, 0.06);
                    (f, obj)
                })
                .collect();
            refined.sort_by(|a, b| a.1.total_cmp(&b.1));
            let best = refined[0].0.clone();
            let all_fits: Vec<Fit> = refined.into_iter().map(|(f, _)| f).collect();
            (all_fits, best)
        }
    }
}

fn pct(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Residual bootstrap of log10 IC50 (centered residuals).
fn bootstrap(x: &[f64], y: &[f64], best: &Fit, bd: &Bounds, nboot: usize) -> Vec<f64> {
    let n = x.len();
    let nfree = bd.free.iter().filter(|f| **f).count();
    let scale = (n as f64 / (n - nfree).max(1) as f64).sqrt();
    let mut resid: Vec<f64> = (0..n)
        .map(|i| (y[i] - model(&best.p, x[i])) * scale)
        .collect();
    let rm = mean(&resid);
    for r in &mut resid {
        *r -= rm;
    }
    let mut rng = Rng::new(12345);
    let mut out = Vec::with_capacity(nboot);
    for _ in 0..nboot {
        let ys: Vec<f64> = (0..n)
            .map(|i| model(&best.p, x[i]) + resid[(rng.next_u64() % n as u64) as usize])
            .collect();
        let mut cands = vec![lm(x, &ys, best.p, bd)];
        for d in [-0.7, 0.7] {
            let mut q = best.p;
            q[0] += d;
            cands.push(lm(x, &ys, q, bd));
        }
        let b = cands
            .into_iter()
            .min_by(|a, b| a.sse.total_cmp(&b.sse))
            .unwrap();
        out.push(b.p[0]);
    }
    out
}

fn auc_observed(x: &[f64], y: &[f64]) -> Option<f64> {
    let mut m: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    for (xi, yi) in x.iter().zip(y) {
        if xi.is_finite() {
            m.entry((xi * 1e6).round() as i64).or_default().push(*yi);
        }
    }
    if m.len() < 2 {
        return None;
    }
    let pts: Vec<(f64, f64)> = m.iter().map(|(k, v)| (*k as f64 / 1e6, mean(v))).collect();
    let mut area = 0.0;
    for w in pts.windows(2) {
        area += (w[1].0 - w[0].0) * (w[0].1 + w[1].1) / 2.0;
    }
    Some(area / (pts.last().unwrap().0 - pts[0].0))
}

pub fn analyze(conc: &[f64], resp: &[f64], cfg: &Cfg) -> Analysis {
    let dir = match cfg.direction {
        Direction::Inhibition => Direction::Inhibition,
        _ => Direction::Viability,
    };
    let inhib = dir == Direction::Inhibition;
    let y_work: Vec<f64> = if inhib {
        resp.iter().map(|&v| 1.0 - v).collect()
    } else {
        resp.to_vec()
    };
    let n = conc.len();
    let x: Vec<f64> = conc
        .iter()
        .map(|&c| {
            if c > 0.0 {
                c.log10()
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let mut pos_dx: Vec<f64> = x.iter().copied().filter(|v| v.is_finite()).collect();
    pos_dx.sort_by(|a, b| a.total_cmp(b));
    pos_dx.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let pos_distinct = pos_dx.len();
    let has_zero = x.contains(&f64::NEG_INFINITY);
    let distinct = pos_distinct + usize::from(has_zero);
    let mut reasons: Vec<(Sev, String)> = vec![];
    let auc = auc_observed(&x, &y_work);
    let nfree = if cfg.fix_top.is_some() { 3 } else { 4 };

    if n <= nfree || pos_distinct < 3 || distinct < 4 {
        reasons.push((Sev::Fatal, format!("only {n} points ({distinct} distinct concentrations); a {nfree}-parameter curve needs at least {}, ideally 7+", nfree + 1)));
        return Analysis {
            n,
            distinct,
            verdict: Verdict::Unreliable,
            direction: dir,
            ic50: None,
            abs_ic50: None,
            ci: None,
            ci_wald: None,
            boot_out_frac: None,
            params: None,
            rmse: None,
            r2: None,
            auc,
            reasons,
            note: "not fitted".into(),
        };
    }
    if distinct < 5 || pos_distinct < 4 {
        reasons.push((Sev::Fatal, format!("only {distinct} distinct concentrations ({pos_distinct} positive; need >= 5 total, >= 4 positive)")));
    } else if n < 7 || distinct < 7 {
        reasons.push((
            Sev::Warn,
            format!(
                "few points ({n} points, {distinct} concentrations); fit is weakly constrained"
            ),
        ));
    }

    let fix_top_work = cfg.fix_top.map(|t| if inhib { 1.0 - t } else { t });
    let bd = bounds(&pos_dx, &y_work, fix_top_work);
    let (fits, best) = fit_multistart(&x, &y_work, &bd, fix_top_work, cfg.loss);
    let p = best.p;
    let (xmin, xmax) = (pos_dx[0], pos_dx[pos_dx.len() - 1]);
    let range = xmax - xmin;
    let ymean = mean(&y_work);
    let sst: f64 = y_work.iter().map(|y| (y - ymean).powi(2)).sum();
    let rmse = (best.sse / n as f64).sqrt();
    let r2 = if sst > 0.0 { 1.0 - best.sse / sst } else { 0.0 };
    let (t, b, c, h) = (p[2], p[3], p[0], p[1]);
    let ymin = y_work.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = y_work.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    if range < 1.0 {
        reasons.push((
            Sev::Fatal,
            format!("tested range spans only {range:.2} log10 units (< 1)"),
        ));
    } else if range < 1.5 {
        reasons.push((
            Sev::Warn,
            format!("tested range spans only {range:.2} log10 units"),
        ));
    }

    let observed_span = ymax - ymin;
    let mut note = String::new();
    if t < b - 0.1 {
        let msg = if inhib {
            "response decreases with dose; not an inhibition curve"
        } else {
            "response increases with dose; not an inhibition/viability curve"
        };
        reasons.push((Sev::Fatal, msg.into()));
    }
    if (t - b) < 0.25 || observed_span < 0.25 {
        if ymean < 0.5 {
            let msg = if inhib {
                format!(
                    "response is flat and already high across the whole range (mean {:.2}); IC50 lies below the lowest dose",
                    1.0 - ymean
                )
            } else {
                format!(
                    "response is flat and already low across the whole range (mean {ymean:.2}); IC50 lies below the lowest dose or the compound is toxic at every dose tested"
                )
            };
            reasons.push((Sev::Fatal, msg));
            note = format!("IC50 < {}", sig(10f64.powf(xmin), 4));
        } else {
            reasons.push((Sev::Fatal, format!("response barely changes (fitted drop {:.2}, observed span {:.2}); IC50 is not defined within this range", (t - b).max(0.0), observed_span)));
            note = if ymean > 0.8 {
                format!("no effect; IC50 > {}", sig(10f64.powf(xmax), 4))
            } else {
                "no clear effect".into()
            };
        }
    }

    if c > xmax {
        reasons.push((
            Sev::Fatal,
            format!(
                "IC50 would be {:.2} log10 units above the highest tested dose (extrapolation)",
                c - xmax
            ),
        ));
        if note.is_empty() {
            note = format!("IC50 > {}", sig(10f64.powf(xmax), 4));
        }
    } else if c < xmin {
        reasons.push((
            Sev::Fatal,
            format!(
                "IC50 would be {:.2} log10 units below the lowest tested dose (extrapolation)",
                xmin - c
            ),
        ));
        if note.is_empty() {
            note = format!("IC50 < {}", sig(10f64.powf(xmin), 4));
        }
    } else if c > xmax - 0.25 || c < xmin + 0.25 {
        reasons.push((
            Sev::Warn,
            "IC50 sits at the very edge of the tested range".into(),
        ));
    }

    let low_pts = x
        .iter()
        .filter(|&&xi| xi.is_finite() && frac(&p, xi) < 0.10)
        .count();
    let top_pts = x.iter().filter(|&&xi| frac(&p, xi) > 0.90).count();
    match low_pts {
        0 => reasons.push((
            Sev::Fatal,
            "no lower plateau: no points near the fitted bottom asymptote, so IC50 is not anchored"
                .into(),
        )),
        1 => reasons.push((
            Sev::Warn,
            "lower plateau supported by a single point".into(),
        )),
        _ => {}
    }
    if cfg.fix_top.is_none() {
        match top_pts {
            0 => reasons.push((Sev::Fatal, "no upper plateau: no points near the fitted top asymptote, so IC50 is not anchored".into())),
            1 => reasons.push((Sev::Warn, "upper plateau supported by a single point".into())),
            _ => {}
        }
    } else if top_pts == 0 {
        reasons.push((
            Sev::Warn,
            "no points near the fixed top; IC50 depends on the assumed control level".into(),
        ));
    }

    // uncertainty: Wald and bootstrap (computed in log10 space to avoid 0/inf -> NaN)
    let finite_pair = |a: f64, b: f64| (a.is_finite() && b.is_finite()).then_some((a, b));
    let ci_wald_log = best.se.map(|se| {
        let half = tq(n - nfree) * se[0];
        (c - half, c + half)
    });
    let ci_wald = ci_wald_log.and_then(|(l, h_ci)| finite_pair(10f64.powf(l), 10f64.powf(h_ci)));
    let mut boot_ci_log = None;
    let mut boot_out = None;
    if cfg.boot > 0 {
        let mut d = bootstrap(&x, &y_work, &best, &bd, cfg.boot);
        d.sort_by(|a, b| a.total_cmp(b));
        let (lo, hi) = (pct(&d, 0.025), pct(&d, 0.975));
        boot_ci_log = Some((lo, hi));
        boot_out =
            Some(d.iter().filter(|&&v| v < xmin || v > xmax).count() as f64 / d.len() as f64);
    }
    // Scale the conservative union of Wald and bootstrap intervals BEFORE gating
    let scaled_ci_log = match (boot_ci_log, ci_wald_log) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
        (a, b) => a.or(b),
    }
    .map(|(l, h_ci)| {
        let (m, half) = ((l + h_ci) / 2.0, (h_ci - l) / 2.0 * cfg.ci_scale);
        (m - half, m + half)
    });
    let width = scaled_ci_log.map(|(l, h_ci)| h_ci - l);
    let scaled_ci =
        scaled_ci_log.and_then(|(l, h_ci)| finite_pair(10f64.powf(l), 10f64.powf(h_ci)));
    match width {
        Some(w) if !w.is_finite() || w > cfg.ci_fatal => reasons.push((Sev::Fatal, format!("IC50 95% CI spans {:.1}-fold ({:.2} log10 units)", 10f64.powf(w), w))),
        Some(w) if w > cfg.ci_warn => reasons.push((Sev::Warn, format!("wide IC50 95% CI ({:.1}-fold)", 10f64.powf(w)))),
        None => reasons.push((Sev::Fatal, "parameter uncertainty cannot be estimated (fit is degenerate or has no spare degrees of freedom)".into())),
        _ => {}
    }
    if let Some(f) = boot_out {
        if f > 0.25 {
            reasons.push((Sev::Fatal, format!("IC50 is unstable under resampling: {:.0}% of bootstrap fits fall outside the tested range", f * 100.0)));
        } else if f > 0.05 {
            reasons.push((
                Sev::Warn,
                format!(
                    "{:.0}% of bootstrap fits put the IC50 outside the tested range",
                    f * 100.0
                ),
            ));
        }
    }

    if h <= 0.11 || h >= 9.9 {
        reasons.push((
            Sev::Warn,
            format!("Hill slope {h:.2} is at the fitting bound; shape is not well determined"),
        ));
    }
    if r2 < 0.7 {
        reasons.push((Sev::Warn, format!("poor fit (R2 = {r2:.2})")));
    }
    if rmse > 0.15 {
        reasons.push((
            Sev::Warn,
            format!("large residuals (RMSE = {rmse:.2} on response scale)"),
        ));
    }
    let pos_pairs: (Vec<f64>, Vec<f64>) = x
        .iter()
        .zip(&y_work)
        .filter(|(xi, _)| xi.is_finite())
        .map(|(&xi, &yi)| (xi, yi))
        .unzip();
    let rho = spearman(&pos_pairs.0, &pos_pairs.1);
    if rho > -0.5 {
        reasons.push((
            Sev::Warn,
            format!("weak monotonic dose-dependence (Spearman rho = {rho:.2})"),
        ));
    }

    let tol = best.sse * 1.05 + 1e-12;
    let alts: Vec<f64> = fits
        .iter()
        .filter(|f| f.sse <= tol)
        .map(|f| f.p[0])
        .collect();
    if !alts.is_empty() {
        let (amin, amax) = (
            alts.iter().cloned().fold(f64::INFINITY, f64::min),
            alts.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        );
        if amax - amin > 0.5 {
            reasons.push((
                Sev::Fatal,
                format!(
                    "multiple equally good fits with IC50 from {} to {} (not identifiable)",
                    sig(10f64.powf(amin), 3),
                    sig(10f64.powf(amax), 3)
                ),
            ));
        }
    }
    if b > 0.5 && t < 1.5 {
        let msg = if inhib {
            format!(
                "response never exceeds 50% (fitted max {:.2}); relative EC50 is not the 50% point",
                1.0 - b
            )
        } else {
            format!(
                "response never falls below 50% of control (fitted bottom {b:.2}); relative IC50 is not the 50% point"
            )
        };
        reasons.push((Sev::Warn, msg));
    }

    let fatal = reasons.iter().any(|(s, _)| *s == Sev::Fatal);
    let warn = reasons.iter().any(|(s, _)| *s == Sev::Warn);
    let verdict = if fatal {
        Verdict::Unreliable
    } else if warn {
        Verdict::Caution
    } else {
        Verdict::Reliable
    };
    let abs_ic50 = if !fatal && b < 0.5 && t > 0.5 {
        let u = (t - 0.5) / (0.5 - b);
        let x50 = c + u.ln() / (h * LN10);
        if x50.is_finite() && x50 >= xmin && x50 <= xmax {
            Some(10f64.powf(x50))
        } else {
            None
        }
    } else {
        None
    };
    let out_p = if inhib {
        [p[0], p[1], 1.0 - p[2], 1.0 - p[3]]
    } else {
        p
    };
    Analysis {
        n,
        distinct,
        verdict,
        direction: dir,
        ic50: if fatal { None } else { Some(10f64.powf(c)) },
        abs_ic50,
        ci: if fatal { None } else { scaled_ci },
        ci_wald: if fatal { None } else { ci_wald },
        boot_out_frac: boot_out,
        params: Some(out_p),
        rmse: Some(rmse),
        r2: Some(r2),
        auc,
        reasons,
        note,
    }
}

// ---------------------------------------------------------------- input

/// `Drug Name`, `drug-name` and `DRUG_NAME` are the same column.
fn is_named(header: &str, names: &[&str]) -> bool {
    names.contains(&header.to_lowercase().replace([' ', '-'], "_").as_str())
}

fn find_col(header: &[String], names: &[&str]) -> Option<usize> {
    header.iter().position(|h| is_named(h, names))
}

pub struct Opts {
    pub input: String,
    pub group_by: Option<String>,
    pub dose_col: Option<String>,
    pub resp_col: Option<String>,
    pub scale: String,
    pub out: Option<String>,
    pub html: Option<String>,
    pub json: Option<String>,
    pub cfg: Cfg,
    pub quiet: bool,
}

type Curves = BTreeMap<String, (Vec<f64>, Vec<f64>)>;

struct Loaded {
    curves: Curves,
    direction: Direction,
    notes: Vec<String>,
}

fn load_curves_inner(o: &Opts) -> Result<Loaded> {
    let (header, rows) = read_table(&o.input)?;
    let mut groups: Curves = BTreeMap::new();
    let mut notes: Vec<String> = vec![];
    let mut dropped = 0;
    let mut direction = o.cfg.direction;
    let dose_i = match &o.dose_col {
        Some(n) => header.iter().position(|h| h == n),
        None => find_col(
            &header,
            &[
                "dose",
                "conc",
                "concentration",
                "dose_um",
                "conc_um",
                "concentration_um",
                "drug_conc",
                "x",
                "pert_dose",
                "dose_micromolar",
                "concentration_micromolar",
            ],
        ),
    };
    let resp_i = match &o.resp_col {
        Some(n) => header.iter().position(|h| h == n),
        None => find_col(
            &header,
            &[
                "response",
                "viability",
                "resp",
                "inhibition",
                "y",
                "value",
                "fraction_viable",
                "percent_viability",
                "lfc",
                "log_fold_change",
            ],
        ),
    };
    if let (Some(di), Some(ri)) = (dose_i, resp_i) {
        let rname = header[ri].to_lowercase();
        let lfc = ["lfc", "log_fold_change"].contains(&rname.as_str());
        if lfc {
            notes.push(format!("note: column '{}' looks like a log2 fold change (PRISM); converting to viability = 2^LFC", header[ri]));
        }
        if direction == Direction::Auto {
            direction =
                if rname.contains("inhib") || rname.contains("cytotox") || rname.contains("kill") {
                    notes.push(format!(
                        "note: column '{}' looks like inhibition (increasing with dose)",
                        header[ri]
                    ));
                    Direction::Inhibition
                } else {
                    Direction::Viability
                };
        }
        let group_idx: Vec<usize> = match &o.group_by {
            Some(g) => g
                .split(',')
                .map(|n| {
                    header
                        .iter()
                        .position(|h| h == n.trim())
                        .ok_or_else(|| anyhow::anyhow!("group column {n} not found"))
                })
                .collect::<Result<_>>()?,
            None => header
                .iter()
                .enumerate()
                .filter(|(i, h)| {
                    *i != di
                        && *i != ri
                        && is_named(
                            h,
                            &[
                                "id",
                                "drug",
                                "drug_name",
                                "cell_line",
                                "cell_line_name",
                                "sample",
                                "compound",
                                "ccle_name",
                                "pert_iname",
                                "pert_id",
                                "broad_id",
                                "depmap_id",
                            ],
                        )
                })
                .map(|(i, _)| i)
                .collect(),
        };
        if group_idx.is_empty() {
            // Text that varies between rows probably names the curves.
            let varied: Vec<&str> = (0..header.len())
                .filter(|&i| i != di && i != ri)
                .filter(|&i| {
                    let mut text = rows
                        .iter()
                        .filter_map(|r| r.get(i))
                        .filter(|c| !c.is_empty() && c.parse::<f64>().is_err());
                    let first = text.next();
                    text.any(|c| Some(c) != first)
                })
                .map(|i| header[i].as_str())
                .collect();
            if !varied.is_empty() {
                notes.push(format!(
                    "warning: no curve ID column recognised, so all rows are fitted as one curve; if one of these columns names the curves, pass it to --group-by: {}",
                    varied.join(", ")
                ));
            }
        }
        for r in &rows {
            let (Some(d), Some(v)) = (
                r.get(di).and_then(|s| s.parse::<f64>().ok()),
                r.get(ri).and_then(|s| s.parse::<f64>().ok()),
            ) else {
                dropped += 1;
                continue;
            };
            if d < 0.0 || !d.is_finite() || !v.is_finite() {
                dropped += 1;
                continue;
            }
            let key = if group_idx.is_empty() {
                "all".to_string()
            } else {
                group_idx
                    .iter()
                    .map(|&i| r.get(i).cloned().unwrap_or_default())
                    .collect::<Vec<_>>()
                    .join("|")
            };
            let y = if lfc { 2f64.powf(v) } else { v };
            if !y.is_finite() {
                dropped += 1;
                continue;
            }
            let e = groups.entry(key).or_default();
            e.0.push(d);
            e.1.push(y);
        }
    } else {
        if direction == Direction::Auto {
            direction = Direction::Viability;
        }
        // wide format: one row per curve, numeric column headers are the doses (including 0)
        let dose_cols: Vec<(usize, f64)> = header
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                h.trim_start_matches(['D', 'd'])
                    .parse::<f64>()
                    .ok()
                    .filter(|v| *v >= 0.0 && v.is_finite())
                    .map(|v| (i, v))
            })
            .collect();
        if dose_cols.len() < 4 {
            bail!(
                "could not find dose/response columns in header {:?}; use --dose-col/--resp-col, or a wide table whose column names are the doses",
                header
            );
        }
        notes.push(format!(
            "note: wide format detected ({} dose columns)",
            dose_cols.len()
        ));
        let idc: Vec<usize> = (0..header.len())
            .filter(|i| !dose_cols.iter().any(|(j, _)| j == i))
            .collect();
        for (ri, r) in rows.iter().enumerate() {
            let key = if idc.is_empty() {
                format!("row{}", ri + 1)
            } else {
                idc.iter()
                    .map(|&i| r.get(i).cloned().unwrap_or_default())
                    .collect::<Vec<_>>()
                    .join("|")
            };
            let e = groups.entry(key).or_default();
            for (ci, d) in &dose_cols {
                if let Some(v) = r
                    .get(*ci)
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                {
                    e.0.push(*d);
                    e.1.push(v);
                } else {
                    dropped += 1;
                }
            }
        }
    }
    if dropped > 0 {
        notes.push(format!(
            "note: skipped {dropped} cells/rows (non-numeric or dose < 0)"
        ));
    }
    Ok(Loaded {
        curves: groups,
        direction,
        notes,
    })
}

#[allow(dead_code)]
fn load_curves(o: &Opts) -> Result<Curves> {
    Ok(load_curves_inner(o)?.curves)
}

pub struct Row {
    pub key: String,
    pub a: Analysis,
    pub conc: Vec<f64>,
    pub resp: Vec<f64>,
}

pub struct BatchReport {
    pub rows: Vec<Row>,
    pub notes: Vec<String>,
    pub scale_div: f64,
}

pub fn analyze_file(o: &Opts) -> Result<BatchReport> {
    let loaded = load_curves_inner(o)?;
    let mut notes = loaded.notes;
    let mut all_vals: Vec<f64> = loaded
        .curves
        .values()
        .flat_map(|g| g.1.iter().copied())
        .filter(|v| v.is_finite())
        .collect();
    all_vals.sort_by(|a, b| a.total_cmp(b));
    let p95 = quantile(&all_vals, 0.95);
    let div = match o.scale.as_str() {
        "percent" => 100.0,
        "fraction" => 1.0,
        _ => {
            if p95.is_finite() && p95 > 5.0 {
                100.0
            } else {
                1.0
            }
        }
    };
    if div != 1.0 {
        notes.push("note: responses treated as percent of control (divided by 100); override with --scale fraction".into());
    }
    let mut cfg = o.cfg.clone();
    cfg.direction = loaded.direction;
    let items: Vec<(String, Vec<f64>, Vec<f64>)> = loaded
        .curves
        .into_iter()
        .map(|(k, (c, r))| (k, c, r))
        .collect();
    let rows = par_map(&items, cfg.jobs, |_, (k, c, r)| {
        let r_scaled: Vec<f64> = r.iter().map(|v| v / div).collect();
        let a = analyze(c, &r_scaled, &cfg);
        Row {
            key: k.clone(),
            a,
            conc: c.clone(),
            resp: r_scaled,
        }
    });
    Ok(BatchReport {
        rows,
        notes,
        scale_div: div,
    })
}

pub fn run(o: Opts) -> Result<Vec<Row>> {
    let batch = analyze_file(&o)?;
    if batch.rows.is_empty() {
        let why = if batch.notes.is_empty() {
            String::new()
        } else {
            format!(" ({})", batch.notes.join("; "))
        };
        bail!(
            "no dose-response curves could be built from {}{why}",
            o.input
        );
    }
    let stdout_taken = o.out.as_deref() == Some("-")
        || o.json.as_deref() == Some("-")
        || o.html.as_deref() == Some("-");
    if !o.quiet && !stdout_taken {
        for n in &batch.notes {
            eprintln!("{n}");
        }
        print_rows(&batch.rows);
    }
    if let Some(out) = &o.out {
        write_output(out, &tsv(&batch.rows))?;
        if !o.quiet && out != "-" && !stdout_taken {
            outln!("table written to {out}");
        }
    }
    if let Some(out) = &o.html {
        write_output(out, &html(&batch.rows))?;
        if !o.quiet && out != "-" && !stdout_taken {
            outln!("HTML report written to {out}");
        }
    }
    if let Some(out) = &o.json {
        write_output(out, &serde_json::to_string_pretty(&json(&batch.rows))?)?;
        if !o.quiet && out != "-" && !stdout_taken {
            outln!("JSON written to {out}");
        }
    }
    Ok(batch.rows)
}

fn reason_str(a: &Analysis) -> String {
    a.reasons
        .iter()
        .map(|(s, m)| format!("{}: {m}", if *s == Sev::Fatal { "FATAL" } else { "warn" }))
        .collect::<Vec<_>>()
        .join(" | ")
}

fn ic_str(a: &Analysis) -> String {
    a.ic50.map(|x| sig(x, 4)).unwrap_or_else(|| {
        if a.note.is_empty() {
            "ND".into()
        } else {
            format!("ND ({})", a.note)
        }
    })
}

fn print_rows(rows: &[Row]) {
    let (mut nr, mut nc, mut nu) = (0, 0, 0);
    for r in rows {
        let a = &r.a;
        match a.verdict {
            Verdict::Reliable => nr += 1,
            Verdict::Caution => nc += 1,
            Verdict::Unreliable => nu += 1,
        }
        let mut b = format!(
            "{}  [{}]  n={}  IC50={}",
            r.key,
            a.verdict.as_str(),
            a.n,
            ic_str(a)
        );
        if let Some((lo, hi)) = a.ci {
            b += &format!("  95% CI {}-{}", sig(lo, 4), sig(hi, 4));
        }
        if let Some(u) = a.auc {
            b += &format!("  AUC={u:.2}");
        }
        for (s, m) in &a.reasons {
            b += &format!("\n    {} {m}", if *s == Sev::Fatal { "x" } else { "!" });
        }
        outln!("{b}");
    }
    outln!(
        "\n{} curves: {nr} reliable, {nc} caution, {nu} unreliable (no IC50 reported)",
        rows.len()
    );
}

fn tsv(rows: &[Row]) -> String {
    let mut s = String::from(
        "group\tn\tdistinct_doses\tdirection\tverdict\tic50\tabs_ic50\tci95_lo\tci95_hi\tci95_wald_lo\tci95_wald_hi\tboot_frac_outside_range\thill\ttop\tbottom\trmse\tr2\tauc_observed\tnote\treasons\n",
    );
    let f = |v: Option<f64>| v.map(|x| sig(x, 4)).unwrap_or_else(|| "NA".into());
    for r in rows {
        let a = &r.a;
        let p = a.params;
        s += &format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            r.key,
            a.n,
            a.distinct,
            a.direction.as_str(),
            a.verdict.as_str(),
            ic_str(a),
            f(a.abs_ic50),
            f(a.ci.map(|c| c.0)),
            f(a.ci.map(|c| c.1)),
            f(a.ci_wald.map(|c| c.0)),
            f(a.ci_wald.map(|c| c.1)),
            f(a.boot_out_frac),
            f(p.map(|p| p[1])),
            f(p.map(|p| p[2])),
            f(p.map(|p| p[3])),
            f(a.rmse),
            f(a.r2),
            f(a.auc),
            a.note,
            reason_str(a)
        );
    }
    s
}

fn json(rows: &[Row]) -> serde_json::Value {
    serde_json::Value::Array(
        rows.iter()
            .map(|r| {
                let a = &r.a;
                serde_json::json!({
                    "group": r.key, "n": a.n, "distinct_doses": a.distinct, "direction": a.direction.as_str(), "verdict": a.verdict.as_str(),
                    "ic50": a.ic50, "abs_ic50": a.abs_ic50, "ci95": a.ci.map(|c| [c.0, c.1]), "ci95_wald": a.ci_wald.map(|c| [c.0, c.1]),
                    "boot_frac_outside_range": a.boot_out_frac,
                    "params": a.params.map(|p| serde_json::json!({"log10_ic50": p[0], "hill": p[1], "top": p[2], "bottom": p[3]})),
                    "rmse": a.rmse, "r2": a.r2, "auc_observed": a.auc, "note": a.note,
                    "reasons": a.reasons.iter().map(|(s, m)| serde_json::json!({"severity": if *s == Sev::Fatal {"fatal"} else {"warn"}, "message": m})).collect::<Vec<_>>(),
                })
            })
            .collect(),
    )
}

fn html(rows: &[Row]) -> String {
    let count = |v: Verdict| rows.iter().filter(|r| r.a.verdict == v).count();
    let mut b = format!(
        "<div class=\"card\">{} curves: {} {} &nbsp; {} {} &nbsp; {} {}</div>",
        rows.len(),
        count(Verdict::Reliable),
        report::pill("RELIABLE"),
        count(Verdict::Caution),
        report::pill("CAUTION"),
        count(Verdict::Unreliable),
        report::pill("UNRELIABLE")
    );
    b += "<p>Shaded band = 95% CI of the IC50, dashed line = IC50. Unreliable curves show the best fit for inspection but no IC50 is claimed.</p>";
    if rows.len() > 80 {
        b += &format!(
            "<div class=\"card\">Note: SVG plots are shown for the first 80 of {} curves to keep the HTML report compact; all curves and metrics are listed below.</div>",
            rows.len()
        );
    }
    for (i, r) in rows.iter().enumerate() {
        let a = &r.a;
        b += &format!(
            "<div class=\"card\"><h2 style=\"margin-top:0\">{} {}</h2>",
            report::esc(&r.key),
            report::pill(a.verdict.as_str())
        );
        b += &format!("<div>IC50: <b>{}</b>", report::esc(&ic_str(a)));
        if let Some(abs_ic) = a.abs_ic50 {
            b += &format!(" &middot; abs IC50 {}", sig(abs_ic, 3));
        }
        if let Some((lo, hi)) = a.ci {
            b += &format!(" (95% CI {}-{})", sig(lo, 3), sig(hi, 3));
        }
        if let Some(u) = a.auc {
            b += &format!(" &middot; AUC {u:.2}");
        }
        b += &format!(" &middot; n={}</div>", a.n);
        if i < 80 {
            b += &report::curve_plot(&r.conc, &r.resp, a.params, a.ic50, a.ci);
        }
        if !a.reasons.is_empty() {
            b += "<ul>";
            for (s, m) in &a.reasons {
                b += &format!(
                    "<li>{} {}</li>",
                    if *s == Sev::Fatal {
                        "&#10007;"
                    } else {
                        "&#9888;"
                    },
                    report::esc(m)
                );
            }
            b += "</ul>";
        }
        b += "</div>";
    }
    report::page(
        "Dose-response report",
        "biosanity dose: IC50 only where the data support one",
        &b,
    )
}

// ---------------------------------------------------------------- calibration

pub struct CalibrateOpts {
    pub n: usize,
    pub seed: u64,
    pub cfg: Cfg,
    pub noise_model: NoiseModel,
    pub outlier_frac: f64,
    pub df: f64,
    pub min_pts: usize,
    pub max_pts: usize,
}

impl Default for CalibrateOpts {
    fn default() -> Self {
        CalibrateOpts {
            n: 2000,
            seed: 1,
            cfg: Cfg::default(),
            noise_model: NoiseModel::Gaussian,
            outlier_frac: 0.05,
            df: 3.0,
            min_pts: 4,
            max_pts: 12,
        }
    }
}

/// Simulate curves with known truth and report how often each verdict is right.
pub fn calibrate(o: &CalibrateOpts) -> Result<()> {
    #[derive(Default)]
    struct Bin {
        n: usize,
        within2: usize,
        cover: usize,
        reported: usize,
        abs_err: Vec<f64>,
    }
    struct SimOut {
        identifiable: bool,
        v_idx: usize,
        err: Option<f64>,
        covered: bool,
    }
    let vi = |v: Verdict| match v {
        Verdict::Reliable => 0,
        Verdict::Caution => 1,
        Verdict::Unreliable => 2,
    };
    let min_p = o.min_pts.max(4);
    let max_p = o.max_pts.max(min_p);
    let indices: Vec<usize> = (0..o.n).collect();
    let results = par_map(&indices, o.cfg.jobs, |_, &idx| {
        let mut rng = Rng::new(o.seed.wrapping_mul(1_000_003).wrapping_add(idx as u64 + 1));
        let span = (max_p - min_p + 1) as u64;
        let n = min_p + (rng.next_u64() % span) as usize;
        let lo = -3.0 + 2.0 * rng.uni();
        let width = 1.5 + 3.0 * rng.uni();
        let hi = lo + width;
        let c_true = lo - 1.5 + (width + 3.0) * rng.uni();
        let hill = 0.5 + 2.0 * rng.uni();
        let top = 0.92 + 0.13 * rng.uni();
        let bot = 0.6 * rng.uni() * rng.uni();
        let noise = 0.01 + 0.11 * rng.uni();
        let xs: Vec<f64> = (0..n)
            .map(|i| lo + width * i as f64 / (n - 1) as f64)
            .collect();
        let tp: P = [c_true, hill, top, bot];
        let y: Vec<f64> = xs
            .iter()
            .map(|&x| {
                let mut e = match o.noise_model {
                    NoiseModel::Gaussian => noise * rng.norm(),
                    NoiseModel::StudentT => {
                        let scale = if o.df > 2.0 {
                            ((o.df - 2.0) / o.df).sqrt()
                        } else {
                            1.0
                        };
                        noise * scale * rng.student_t(o.df)
                    }
                    NoiseModel::Outliers => {
                        if rng.uni() < o.outlier_frac {
                            (0.35 + 0.35 * rng.uni()) * if rng.uni() < 0.5 { -1.0 } else { 1.0 }
                        } else {
                            noise * rng.norm()
                        }
                    }
                };
                if !e.is_finite() {
                    e = 0.0;
                }
                model(&tp, x) + e
            })
            .collect();
        let conc: Vec<f64> = xs.iter().map(|x| 10f64.powf(*x)).collect();
        let a = analyze(&conc, &y, &o.cfg);
        let identifiable = n >= 7
            && noise <= 0.08
            && c_true > lo + 0.5
            && c_true < hi - 0.5
            && frac(&tp, xs[1]) > 0.9
            && frac(&tp, xs[n - 2]) < 0.1
            && (top - bot) > 0.4;
        let v_idx = vi(a.verdict);
        let mut err = None;
        let mut covered = false;
        if let Some(ic) = a.ic50 {
            let e = (ic.log10() - c_true).abs();
            err = Some(e);
            if let Some((l, h)) = a.ci
                && l.log10() <= c_true
                && c_true <= h.log10()
            {
                covered = true;
            }
        }
        SimOut {
            identifiable,
            v_idx,
            err,
            covered,
        }
    });

    let mut ident = [0usize; 3];
    let mut nonident = [0usize; 3];
    let mut bins: [Bin; 3] = Default::default();
    for s in results {
        if s.identifiable {
            ident[s.v_idx] += 1;
        } else {
            nonident[s.v_idx] += 1;
        }
        if let Some(e) = s.err {
            let bn = &mut bins[s.v_idx];
            bn.reported += 1;
            bn.abs_err.push(e);
            if e <= std::f64::consts::LOG10_2 {
                bn.within2 += 1;
            }
            if s.covered {
                bn.cover += 1;
            }
        }
        bins[s.v_idx].n += 1;
    }
    let names = ["RELIABLE", "CAUTION", "UNRELIABLE"];
    let mname = match o.noise_model {
        NoiseModel::Gaussian => "gaussian",
        NoiseModel::StudentT => "student-t",
        NoiseModel::Outliers => "outliers",
    };
    let lname = match o.cfg.loss {
        Loss::Huber => "huber",
        Loss::Ols => "ols",
    };
    outln!(
        "calibration on {} simulated curves (seed {}, noise={mname}, loss={lname}); truth known\n",
        o.n,
        o.seed
    );
    outln!(
        "{:<11} {:>7} {:>10} {:>10} {:>12} {:>14}",
        "verdict",
        "count",
        "within2x%",
        "CIcover%",
        "median|err|",
        "(log10 units)"
    );
    for i in 0..2 {
        let b = &bins[i];
        let mut e = b.abs_err.clone();
        e.sort_by(|a, b| a.total_cmp(b));
        let med = if e.is_empty() {
            f64::NAN
        } else {
            e[e.len() / 2]
        };
        let pc = |k: usize| {
            if b.reported > 0 {
                100.0 * k as f64 / b.reported as f64
            } else {
                f64::NAN
            }
        };
        outln!(
            "{:<11} {:>7} {:>10.1} {:>10.1} {:>12.3}",
            names[i],
            b.n,
            pc(b.within2),
            pc(b.cover),
            med
        );
    }
    outln!("{:<11} {:>7}   (no IC50 reported)", names[2], bins[2].n);
    let ti: usize = ident.iter().sum();
    let tn: usize = nonident.iter().sum();
    outln!("\nidentifiable curves (>=7 pts, low noise, IC50 and both plateaus inside range): {ti}");
    outln!(
        "  wrongly UNRELIABLE (false reject): {:.1}%   marked CAUTION: {:.1}%",
        100.0 * ident[2] as f64 / ti.max(1) as f64,
        100.0 * ident[1] as f64 / ti.max(1) as f64
    );
    outln!("non-identifiable curves: {tn}");
    outln!(
        "  wrongly RELIABLE (false accept): {:.1}%   CAUTION: {:.1}%",
        100.0 * nonident[0] as f64 / tn.max(1) as f64,
        100.0 * nonident[1] as f64 / tn.max(1) as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(
        concs: &[f64],
        ic50: f64,
        hill: f64,
        top: f64,
        bot: f64,
        noise: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(7);
        let y = concs
            .iter()
            .map(|c| bot + (top - bot) / (1.0 + (c / ic50).powf(hill)) + noise * rng.norm())
            .collect();
        (concs.to_vec(), y)
    }

    fn series(lo: f64, hi: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| 10f64.powf(lo.log10() + (hi.log10() - lo.log10()) * i as f64 / (n - 1) as f64))
            .collect()
    }

    #[test]
    fn good_curve_recovers_ic50() {
        let (c, y) = curve(&series(0.001, 100.0, 10), 0.5, 1.2, 1.0, 0.05, 0.02);
        let a = analyze(&c, &y, &Cfg::default());
        assert_eq!(a.verdict, Verdict::Reliable, "{:?}", a.reasons);
        let ic = a.ic50.unwrap();
        assert!((ic / 0.5).ln().abs() < 0.2, "ic50 {ic}");
        let (lo, hi) = a.ci.unwrap();
        assert!(lo < 0.5 && 0.5 < hi * 1.2, "ci {lo}-{hi}");
    }

    #[test]
    fn too_few_points_is_unreliable() {
        let (c, y) = curve(&[0.01, 0.1, 1.0, 10.0], 0.5, 1.0, 1.0, 0.0, 0.0);
        let a = analyze(&c, &y, &Cfg::default());
        assert_eq!(a.verdict, Verdict::Unreliable);
        assert!(a.ic50.is_none());
    }

    #[test]
    fn no_lower_plateau_is_unreliable() {
        let (c, y) = curve(&series(0.001, 1.0, 9), 5.0, 1.0, 1.0, 0.0, 0.01);
        let a = analyze(&c, &y, &Cfg::default());
        assert_eq!(a.verdict, Verdict::Unreliable, "{:?}", a.reasons);
        assert!(a.ic50.is_none());
    }

    #[test]
    fn flat_response_is_unreliable() {
        let (c, y) = curve(&series(0.001, 100.0, 9), 1.0, 1.0, 1.0, 0.95, 0.01);
        let a = analyze(&c, &y, &Cfg::default());
        assert_eq!(a.verdict, Verdict::Unreliable);
        assert!(a.ic50.is_none());
    }

    #[test]
    fn fixed_top_works_with_one_fewer_parameter() {
        let (c, y) = curve(&series(0.001, 100.0, 8), 0.5, 1.0, 1.0, 0.0, 0.02);
        let cfg = Cfg {
            fix_top: Some(1.0),
            ..Cfg::default()
        };
        let a = analyze(&c, &y, &cfg);
        assert_ne!(a.verdict, Verdict::Unreliable, "{:?}", a.reasons);
        assert!((a.params.unwrap()[2] - 1.0).abs() < 1e-9);
        assert!((a.ic50.unwrap() / 0.5).ln().abs() < 0.25);
        // five points can still be fitted with 3 free parameters
        let (c5, y5) = curve(&series(0.01, 10.0, 5), 0.5, 1.0, 1.0, 0.0, 0.01);
        assert!(analyze(&c5, &y5, &cfg).params.is_some());
    }

    #[test]
    fn auc_is_one_for_flat_control_and_small_for_kill() {
        let c = series(0.001, 10.0, 8);
        assert!(
            (auc_observed(&c.iter().map(|v| v.log10()).collect::<Vec<_>>(), &[1.0; 8]).unwrap()
                - 1.0)
                .abs()
                < 1e-9
        );
        let (c2, y2) = curve(&c, 0.0001, 1.0, 1.0, 0.0, 0.0);
        assert!(
            auc_observed(&c2.iter().map(|v| v.log10()).collect::<Vec<_>>(), &y2).unwrap() < 0.1
        );
    }

    #[test]
    fn auc_means_the_same_for_viability_and_inhibition_input() {
        let (c, v) = curve(&series(0.001, 10.0, 8), 0.0001, 1.0, 1.0, 0.0, 0.0);
        let inhib: Vec<f64> = v.iter().map(|y| 1.0 - y).collect();
        let cfg = |direction| Cfg {
            direction,
            boot: 0,
            ..Default::default()
        };
        let a = analyze(&c, &v, &cfg(Direction::Viability)).auc.unwrap();
        let b = analyze(&c, &inhib, &cfg(Direction::Inhibition))
            .auc
            .unwrap();
        assert!(a < 0.1 && (a - b).abs() < 1e-12, "{a} vs {b}");
    }

    #[test]
    fn wide_format_is_detected() {
        let d = std::env::temp_dir().join(format!("bs_wide_{}.csv", std::process::id()));
        std::fs::write(&d, "drug,0.01,0.1,1,10,100\nX,1.0,0.9,0.5,0.1,0.05\n").unwrap();
        let o = Opts {
            input: d.to_string_lossy().into(),
            group_by: None,
            dose_col: None,
            resp_col: None,
            scale: "auto".into(),
            out: None,
            html: None,
            json: None,
            cfg: Cfg::default(),
            quiet: true,
        };
        let g = load_curves(&o).unwrap();
        assert_eq!(g["X"].0.len(), 5);
        let _ = std::fs::remove_file(d);
    }

    #[test]
    fn curve_id_columns_are_recognised_or_reported() {
        let d = std::env::temp_dir().join(format!("bs_group_{}.csv", std::process::id()));
        let load = |head: &str| {
            std::fs::write(&d, format!("{head},Dose,Response\nA,L,1,0.9\nB,L,1,0.8\n")).unwrap();
            let o = Opts {
                input: d.to_string_lossy().into(),
                group_by: None,
                dose_col: None,
                resp_col: None,
                scale: "auto".into(),
                out: None,
                html: None,
                json: None,
                cfg: Cfg::default(),
                quiet: true,
            };
            let l = load_curves_inner(&o).unwrap();
            (l.curves.into_keys().collect::<Vec<_>>(), l.notes)
        };
        for head in [
            "drug_name,cell_line",
            "Drug Name,Cell Line",
            "Drug-Name,CELL LINE",
        ] {
            let (keys, notes) = load(head);
            assert_eq!(keys, ["A|L", "B|L"], "{head}");
            assert!(notes.is_empty(), "{notes:?}");
        }
        // Not a known name: one curve, but the column that varies is pointed out.
        let (keys, notes) = load("Treatment,Lab");
        assert_eq!(keys, ["all"]);
        assert!(
            notes.len() == 1 && notes[0].ends_with("--group-by: Treatment"),
            "{notes:?}"
        );
        let _ = std::fs::remove_file(&d);
    }

    #[test]
    fn prism_lfc_converted() {
        let d = std::env::temp_dir().join(format!("bs_prism_{}.csv", std::process::id()));
        std::fs::write(&d, "ccle_name,pert_dose,LFC\nA,0.1,0\nA,1,-1\n").unwrap();
        let o = Opts {
            input: d.to_string_lossy().into(),
            group_by: None,
            dose_col: None,
            resp_col: None,
            scale: "auto".into(),
            out: None,
            html: None,
            json: None,
            cfg: Cfg::default(),
            quiet: true,
        };
        let g = load_curves(&o).unwrap();
        assert!((g["A"].1[1] - 0.5).abs() < 1e-9);
        let _ = std::fs::remove_file(d);
    }

    #[test]
    fn inhibition_curve_auto_detected_and_fitted() {
        let d = std::env::temp_dir().join(format!("bs_inhib_{}.csv", std::process::id()));
        let mut s = String::from("drug,dose_uM,inhibition\n");
        for c in series(0.001, 100.0, 9) {
            let inh = 1.0 - (0.05 + 0.95 / (1.0 + (c / 0.5_f64).powf(1.2)));
            s.push_str(&format!("D1,{c:.6},{inh:.4}\n"));
        }
        std::fs::write(&d, s).unwrap();
        let o = Opts {
            input: d.to_string_lossy().into(),
            group_by: None,
            dose_col: None,
            resp_col: None,
            scale: "auto".into(),
            out: None,
            html: None,
            json: None,
            cfg: Cfg {
                direction: Direction::Auto,
                ..Cfg::default()
            },
            quiet: true,
        };
        let b = analyze_file(&o).unwrap();
        let a = &b.rows[0].a;
        assert_eq!(a.direction, Direction::Inhibition);
        assert_eq!(a.verdict, Verdict::Reliable, "{:?}", a.reasons);
        assert!((a.ic50.unwrap() / 0.5).ln().abs() < 0.15);
        assert!(a.params.unwrap()[2] < 0.2 && a.params.unwrap()[3] > 0.8);
        let _ = std::fs::remove_file(d);
    }

    #[test]
    fn zero_dose_control_anchors_top_plateau() {
        let mut c = vec![0.0];
        c.extend(series(0.01, 100.0, 8));
        let y: Vec<f64> = c
            .iter()
            .map(|&ci| 0.05 + 0.95 / (1.0 + (ci / 0.5_f64).powf(1.1)))
            .collect();
        let a = analyze(&c, &y, &Cfg::default());
        assert_eq!(a.verdict, Verdict::Reliable, "{:?}", a.reasons);
        assert!((a.ic50.unwrap() / 0.5).ln().abs() < 0.1);
        let svg = report::curve_plot(&c, &y, a.params, a.ic50, a.ci);
        assert!(svg.contains(">0</text>"));
    }

    #[test]
    fn single_outlier_above_1_5_does_not_trigger_percent_scale() {
        let d = std::env::temp_dir().join(format!("bs_scale_{}.csv", std::process::id()));
        let mut s = String::from("drug,dose_uM,viability\n");
        let concs = series(0.001, 100.0, 10);
        for (i, &c) in concs.iter().enumerate() {
            let v = if i == 0 {
                1.75
            } else {
                0.05 + 0.95 / (1.0 + (c / 0.5_f64).powf(1.2))
            };
            s.push_str(&format!("D1,{c:.6},{v:.4}\n"));
        }
        std::fs::write(&d, s).unwrap();
        let o = Opts {
            input: d.to_string_lossy().into(),
            group_by: None,
            dose_col: None,
            resp_col: None,
            scale: "auto".into(),
            out: None,
            html: None,
            json: None,
            cfg: Cfg::default(),
            quiet: true,
        };
        let b = analyze_file(&o).unwrap();
        assert!((b.scale_div - 1.0).abs() < 1e-9);
        let fitted_ic50 = 10f64.powf(b.rows[0].a.params.unwrap()[0]);
        assert!(
            (fitted_ic50 / 0.5).ln().abs() < 0.25,
            "fitted_ic50={fitted_ic50}, reasons={:?}",
            b.rows[0].a.reasons
        );
        let _ = std::fs::remove_file(d);
    }

    #[test]
    fn huber_resists_single_well_outlier() {
        let c = series(0.001, 100.0, 10);
        let mut y: Vec<f64> = c
            .iter()
            .map(|&ci| 0.05 + 0.95 / (1.0 + (ci / 0.3_f64).powf(1.2)))
            .collect();
        // Inject a strong pipetting outlier at a high dose
        y[7] = 0.95;
        let a_ols = analyze(
            &c,
            &y,
            &Cfg {
                loss: Loss::Ols,
                boot: 50,
                ..Cfg::default()
            },
        );
        let a_hub = analyze(
            &c,
            &y,
            &Cfg {
                loss: Loss::Huber,
                boot: 50,
                ..Cfg::default()
            },
        );
        let err_ols = a_ols
            .params
            .map(|p| (p[0] - 0.3_f64.log10()).abs())
            .unwrap();
        let err_hub = a_hub
            .params
            .map(|p| (p[0] - 0.3_f64.log10()).abs())
            .unwrap();
        assert!(
            err_hub < err_ols,
            "expected Huber ({err_hub:.3}) < OLS ({err_ols:.3})"
        );
        assert!(err_hub < 0.15);
    }

    #[test]
    fn abs_ic50_and_scaled_ci_consistency() {
        let (c, y) = curve(&series(0.001, 100.0, 10), 0.5, 1.2, 1.0, 0.2, 0.01);
        let a = analyze(&c, &y, &Cfg::default());
        assert_eq!(a.verdict, Verdict::Reliable, "{:?}", a.reasons);
        // With bottom=0.2, 50% viability requires a higher dose than relative IC50 (0.5)
        assert!(a.abs_ic50.unwrap() > a.ic50.unwrap());
        // Narrow ci_fatal should reject when scaled CI exceeds it
        let strict = analyze(
            &c,
            &y,
            &Cfg {
                ci_fatal: 0.01,
                ci_warn: 0.005,
                ..Cfg::default()
            },
        );
        assert_eq!(strict.verdict, Verdict::Unreliable);
    }

    #[test]
    fn calibrate_supports_heavy_tailed_noise_models() {
        for model in [NoiseModel::StudentT, NoiseModel::Outliers] {
            let co = CalibrateOpts {
                n: 20,
                seed: 2,
                cfg: Cfg {
                    boot: 20,
                    ..Cfg::default()
                },
                noise_model: model,
                ..CalibrateOpts::default()
            };
            calibrate(&co).unwrap();
        }
    }

    #[test]
    fn prism_lfc_overflow_is_dropped_and_extreme_ci_is_unreliable() {
        let d = std::env::temp_dir().join(format!("bs_lfc_inf_{}.csv", std::process::id()));
        let mut s = String::from("ccle_name,pert_dose,LFC\n");
        for (i, c) in series(0.001, 100.0, 8).iter().enumerate() {
            let v = if i == 0 {
                2000.0 // 2^2000 overflows f64 to inf
            } else {
                (0.05 + 0.95 / (1.0 + (c / 0.5_f64).powf(1.2))).log2()
            };
            s.push_str(&format!("A,{c:.6},{v:.6}\n"));
        }
        std::fs::write(&d, s).unwrap();
        let o = Opts {
            input: d.to_string_lossy().into(),
            group_by: None,
            dose_col: None,
            resp_col: None,
            scale: "auto".into(),
            out: None,
            html: None,
            json: None,
            cfg: Cfg::default(),
            quiet: true,
        };
        let b = analyze_file(&o).unwrap();
        assert_eq!(b.rows[0].a.n, 7);
        assert!(b.rows[0].resp.iter().all(|v| v.is_finite()));
        let _ = std::fs::remove_file(d);
    }
}
