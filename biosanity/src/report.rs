//! Minimal self-contained HTML + inline-SVG reporting (no JS, no external assets).

pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

const CSS: &str = r#"
:root{--bg:#fff;--fg:#1d2330;--mut:#6b7385;--grid:#dfe3ea;--c0:#2a6fdb;--c1:#d9632b;--c2:#2e9d6a;--c3:#8a5cd0;--c4:#c2a21b;--c5:#1c9aa8;--c6:#d14b8f;--c7:#5b7a2f;--c8:#8b5a2b;--c9:#4b5cc4;--c10:#b83b3b;--c11:#888;--bad:#d62839;--warn:#e09f1f;--ok:#2e9d6a;--card:#f5f7fa}
@media (prefers-color-scheme:dark){:root{--bg:#14171f;--fg:#e6e9ef;--mut:#9aa3b5;--grid:#2c3240;--card:#1c2029;--c0:#6ea2ff;--c1:#ff9b63;--c2:#58d19a;--c3:#b79bff;--c4:#e6c84f;--c5:#4dd0e1;--c6:#f48fb1;--c7:#9ccc65;--c8:#d7a87e;--c9:#8c9eff;--c10:#ef7676;--c11:#9aa3b5}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:980px;padding:24px 16px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}
.sub{color:var(--mut);margin-bottom:16px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--mut);font-weight:600}
.card{background:var(--card);border-radius:8px;padding:12px 14px;margin:10px 0}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600;color:#fff}
.RELIABLE,.OK{background:var(--ok)}.CAUTION,.REVIEW,.MEDIUM{background:var(--warn)}
.UNRELIABLE,.LIKELY_SWAP,.HIGH{background:var(--bad)}.LOW{background:var(--c11)}
svg{max-width:100%;height:auto}svg text{fill:var(--fg);font-size:11px}svg .mut{fill:var(--mut)}
svg .ax{stroke:var(--grid);fill:none}svg .c0{fill:var(--c0)}svg .c1{fill:var(--c1)}svg .c2{fill:var(--c2)}
svg .c3{fill:var(--c3)}svg .c4{fill:var(--c4)}svg .c5{fill:var(--c5)}svg .c6{fill:var(--c6)}svg .c7{fill:var(--c7)}svg .c8{fill:var(--c8)}svg .c9{fill:var(--c9)}svg .c10{fill:var(--c10)}svg .c11{fill:var(--c11)}
svg .ring{fill:none;stroke:var(--bad);stroke-width:2}
svg .fit{fill:none;stroke:var(--c0);stroke-width:2}svg .ic{stroke:var(--c1);stroke-dasharray:4 3;stroke-width:1.5}
svg .band{fill:var(--c1);opacity:.15}
.legend span{margin-right:14px;font-size:12px}.dot{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:4px}
.dot.c0{background:var(--c0)}.dot.c1{background:var(--c1)}.dot.c2{background:var(--c2)}.dot.c3{background:var(--c3)}.dot.c4{background:var(--c4)}.dot.c5{background:var(--c5)}
.dot.c6{background:var(--c6)}.dot.c7{background:var(--c7)}.dot.c8{background:var(--c8)}.dot.c9{background:var(--c9)}.dot.c10{background:var(--c10)}.dot.c11{background:var(--c11)}
code{background:var(--card);padding:1px 5px;border-radius:4px}
"#;

pub fn page(title: &str, sub: &str, body: &str) -> String {
    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>{}</title><style>{CSS}</style></head><body><h1>{}</h1><div class=\"sub\">{}</div>{body}</body></html>",
        esc(title),
        esc(title),
        esc(sub)
    )
}

pub fn pill(s: &str) -> String {
    format!("<span class=\"pill {}\">{}</span>", esc(s), esc(s))
}

pub fn legend(items: &[(usize, String)]) -> String {
    let mut s = String::from("<div class=\"legend\">");
    for (c, l) in items {
        s += &format!("<span><i class=\"dot c{}\"></i>{}</span>", c % 12, esc(l));
    }
    s + "</div>"
}

fn nice_ticks(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if !lo.is_finite() || !hi.is_finite() || n == 0 {
        return vec![];
    }
    let span = (hi - lo).max(1e-12);
    let raw = span / n as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * mag)
        .find(|s| *s >= raw)
        .unwrap_or(raw);
    if !step.is_finite() || step <= 0.0 {
        return vec![];
    }
    let mut t = (lo / step).ceil() * step;
    let mut v = vec![];
    let limit = n.saturating_mul(4).saturating_add(16);
    while t <= hi + 1e-9 && v.len() < limit {
        v.push(t);
        let next = t + step;
        if next <= t {
            break;
        }
        t = next;
    }
    v
}

pub struct SPoint {
    pub x: f64,
    pub y: f64,
    pub class: usize,
    pub label: String,
    pub flagged: bool,
}

pub fn scatter(pts: &[SPoint], xlabel: &str, ylabel: &str) -> String {
    let (w, h, l, r, t, b) = (640.0, 380.0, 52.0, 14.0, 12.0, 40.0);
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in pts {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    if !x0.is_finite() || !x1.is_finite() || !y0.is_finite() || !y1.is_finite() {
        return String::new();
    }
    let (px, py) = ((x1 - x0).max(1e-9) * 0.06, (y1 - y0).max(1e-9) * 0.06);
    let (x0, x1, y0, y1) = (x0 - px, x1 + px, y0 - py, y1 + py);
    let sx = |x: f64| l + (x - x0) / (x1 - x0) * (w - l - r);
    let sy = |y: f64| h - b - (y - y0) / (y1 - y0) * (h - t - b);
    let mut s = format!(
        "<svg viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"{} vs {}\">",
        esc(ylabel),
        esc(xlabel)
    );
    for v in nice_ticks(x0, x1, 6) {
        s += &format!(
            "<line class=\"ax\" x1=\"{0:.1}\" x2=\"{0:.1}\" y1=\"{t}\" y2=\"{1}\"/><text class=\"mut\" x=\"{0:.1}\" y=\"{2}\" text-anchor=\"middle\">{3}</text>",
            sx(v),
            h - b,
            h - b + 14.0,
            crate::util::sig(v, 3)
        );
    }
    for v in nice_ticks(y0, y1, 6) {
        s += &format!(
            "<line class=\"ax\" y1=\"{0:.1}\" y2=\"{0:.1}\" x1=\"{l}\" x2=\"{1}\"/><text class=\"mut\" y=\"{0:.1}\" x=\"{2}\" text-anchor=\"end\" dy=\"3\">{3}</text>",
            sy(v),
            w - r,
            l - 5.0,
            crate::util::sig(v, 3)
        );
    }
    s += &format!(
        "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>",
        (l + w - r) / 2.0,
        h - 6.0,
        esc(xlabel)
    );
    s += &format!(
        "<text transform=\"rotate(-90)\" x=\"{}\" y=\"13\" text-anchor=\"middle\">{}</text>",
        -(t + h - b) / 2.0,
        esc(ylabel)
    );
    for p in pts {
        s += &format!(
            "<circle class=\"c{}\" cx=\"{:.1}\" cy=\"{:.1}\" r=\"4.5\"><title>{}</title></circle>",
            p.class % 12,
            sx(p.x),
            sy(p.y),
            esc(&p.label)
        );
    }
    for p in pts.iter().filter(|p| p.flagged) {
        let short = p.label.split(" (").next().unwrap_or(&p.label);
        let (anchor, dx) = if sx(p.x) > w * 0.7 {
            ("end", -10.0)
        } else {
            ("start", 10.0)
        };
        s += &format!(
            "<circle class=\"ring\" cx=\"{:.1}\" cy=\"{:.1}\" r=\"8\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"{anchor}\">{}</text>",
            sx(p.x),
            sy(p.y),
            sx(p.x) + dx,
            sy(p.y) - 8.0,
            esc(short)
        );
    }
    s + "</svg>"
}

/// Dose-response plot on a log10 x axis (with optional zero-dose control tick).
pub fn curve_plot(
    conc: &[f64],
    resp: &[f64],
    fit: Option<[f64; 4]>,
    ic50: Option<f64>,
    ci: Option<(f64, f64)>,
) -> String {
    let (w, h, l, r, t, b) = (420.0, 250.0, 44.0, 12.0, 10.0, 36.0);
    let pos_xs: Vec<f64> = conc
        .iter()
        .filter(|&&c| c > 0.0)
        .map(|c| c.log10())
        .collect();
    if pos_xs.is_empty() {
        return String::new();
    }
    let pos_min = pos_xs.iter().cloned().fold(f64::INFINITY, f64::min);
    let pos_max = pos_xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let has_zero = conc.iter().any(|&c| c <= 0.0);
    let x_zero = pos_min - 0.55;
    let xmin = if has_zero {
        x_zero - 0.2
    } else {
        pos_min - 0.25
    };
    let xmax = pos_max + 0.25;
    let curve_xmin = pos_min - 0.25;
    let ymax = resp.iter().cloned().fold(1.0f64, f64::max).max(1.1);
    let ymin = resp.iter().cloned().fold(0.0f64, f64::min).min(0.0);
    let sx = |x: f64| l + (x - xmin) / (xmax - xmin) * (w - l - r);
    let sy = |y: f64| h - b - (y - ymin) / (ymax - ymin) * (h - t - b);
    let mut s =
        format!("<svg viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"dose-response curve\">");
    if has_zero {
        s += &format!(
            "<line class=\"ax\" x1=\"{0:.1}\" x2=\"{0:.1}\" y1=\"{t}\" y2=\"{1}\" stroke-dasharray=\"2 2\"/><text class=\"mut\" x=\"{0:.1}\" y=\"{2}\" text-anchor=\"middle\">0</text>",
            sx(x_zero),
            h - b,
            h - b + 13.0
        );
    }
    for d in (curve_xmin.ceil() as i32)..=(xmax.floor() as i32) {
        s += &format!(
            "<line class=\"ax\" x1=\"{0:.1}\" x2=\"{0:.1}\" y1=\"{t}\" y2=\"{1}\"/><text class=\"mut\" x=\"{0:.1}\" y=\"{2}\" text-anchor=\"middle\">1e{d}</text>",
            sx(d as f64),
            h - b,
            h - b + 13.0
        );
    }
    for v in nice_ticks(ymin, ymax, 5) {
        s += &format!(
            "<line class=\"ax\" y1=\"{0:.1}\" y2=\"{0:.1}\" x1=\"{l}\" x2=\"{1}\"/><text class=\"mut\" y=\"{0:.1}\" x=\"{2}\" text-anchor=\"end\" dy=\"3\">{3}</text>",
            sy(v),
            w - r,
            l - 4.0,
            crate::util::sig(v, 2)
        );
    }
    s += &format!(
        "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">dose</text>",
        (l + w - r) / 2.0,
        h - 4.0
    );
    if let Some((lo, hi)) = ci {
        let (a, bb) = (
            sx(lo.log10().clamp(curve_xmin, xmax)),
            sx(hi.log10().clamp(curve_xmin, xmax)),
        );
        s += &format!(
            "<rect class=\"band\" x=\"{a:.1}\" y=\"{t}\" width=\"{:.1}\" height=\"{}\"/>",
            (bb - a).max(1.0),
            h - b - t
        );
    }
    if let Some(ic) = ic50 {
        s += &format!(
            "<line class=\"ic\" x1=\"{0:.1}\" x2=\"{0:.1}\" y1=\"{t}\" y2=\"{1}\"/>",
            sx(ic.log10().clamp(curve_xmin, xmax)),
            h - b
        );
    }
    if let Some(p) = fit {
        if has_zero {
            let zx = sx(x_zero);
            let zy = sy(p[2]);
            s += &format!(
                "<line class=\"fit\" x1=\"{:.1}\" x2=\"{:.1}\" y1=\"{zy:.1}\" y2=\"{zy:.1}\"/>",
                zx - 6.0,
                zx + 6.0
            );
        }
        let pts: Vec<String> = (0..=100)
            .map(|i| {
                let x = curve_xmin + (xmax - curve_xmin) * i as f64 / 100.0;
                let u = (p[1] * (x - p[0]) * std::f64::consts::LN_10)
                    .clamp(-50.0, 50.0)
                    .exp();
                format!("{:.1},{:.1}", sx(x), sy(p[3] + (p[2] - p[3]) / (1.0 + u)))
            })
            .collect();
        s += &format!("<polyline class=\"fit\" points=\"{}\"/>", pts.join(" "));
    }
    for (c, y) in conc.iter().zip(resp) {
        let x = if *c <= 0.0 { x_zero } else { c.log10() };
        s += &format!(
            "<circle class=\"c1\" cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.5\"><title>dose={}, resp={:.3}</title></circle>",
            sx(x),
            sy(*y),
            crate::util::sig(*c, 3),
            y
        );
    }
    s + "</svg>"
}

pub struct Tick {
    pub pos: i64,
    pub level: u8, // 1 low, 2 medium, 3 high
}

/// One horizontal strip per chain; taller, redder ticks for worse residues.
pub fn residue_strip(chains: &[(String, i64, i64, Vec<Tick>)]) -> String {
    let (w, l, r, rowh) = (900.0, 50.0, 20.0, 46.0);
    let h = 30.0 + rowh * chains.len() as f64;
    let mut s = format!(
        "<svg viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"flagged residues by chain\">"
    );
    for (i, (ch, lo, hi, ticks)) in chains.iter().enumerate() {
        let y = 22.0 + rowh * i as f64 + 24.0;
        let span = ((*hi as f64) - (*lo as f64)).max(1.0);
        let sx = |p: i64| l + (p as f64 - *lo as f64) / span * (w - l - r);
        s += &format!(
            "<text x=\"4\" y=\"{y}\">chain {}</text><line class=\"ax\" x1=\"{l}\" x2=\"{}\" y1=\"{y}\" y2=\"{y}\"/>",
            esc(ch),
            w - r
        );
        s += &format!(
            "<text class=\"mut\" x=\"{l}\" y=\"{}\">{lo}</text><text class=\"mut\" x=\"{}\" y=\"{}\" text-anchor=\"end\">{hi}</text>",
            y + 14.0,
            w - r,
            y + 14.0
        );
        for t in ticks {
            let (len, col) = match t.level {
                3 => (22.0, "var(--bad)"),
                2 => (14.0, "var(--warn)"),
                _ => (8.0, "var(--c5)"),
            };
            s += &format!(
                "<line x1=\"{0:.1}\" x2=\"{0:.1}\" y1=\"{y}\" y2=\"{1}\" stroke=\"{col}\" stroke-width=\"2\"><title>residue {2}</title></line>",
                sx(t.pos),
                y - len,
                t.pos
            );
        }
    }
    s + "</svg>"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_ticks_terminates_on_large_offset_and_non_finite() {
        let t1 = nice_ticks(1e16, 1e16 + 10.0, 6);
        assert!(t1.len() <= 40);
        assert!(nice_ticks(f64::NAN, 1.0, 5).is_empty());
        assert!(nice_ticks(0.0, f64::INFINITY, 5).is_empty());
    }
}
