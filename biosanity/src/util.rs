use anyhow::{Context, Result};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Read a text file, transparently gunzipping. bgzip files (most `.vcf.gz`) hold many gzip members.
pub fn read_text(path: &str) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {path}"))?;
    decode(bytes)
}

pub fn decode(bytes: Vec<u8>) -> Result<String> {
    if bytes.len() > 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut d = flate2::read::MultiGzDecoder::new(&bytes[..]);
        let mut s = String::new();
        d.read_to_string(&mut s)?;
        Ok(s)
    } else {
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Read a delimited table (tab, semicolon or comma auto-detected). Returns (header, rows).
pub fn read_table(path: &str) -> Result<(Vec<String>, Vec<Vec<String>>)> {
    let text = read_text(path)?;
    parse_table(&text)
}

/// Tab wins; otherwise whichever of `;` and `,` is more frequent outside double quotes
/// (ties go to comma). Semicolon-separated files are what many spreadsheet locales export.
fn sniff_delimiter(first_line: &str) -> u8 {
    if first_line.contains('\t') {
        return b'\t';
    }
    let (mut semi, mut comma, mut quoted) = (0usize, 0usize, false);
    for c in first_line.chars() {
        match c {
            '"' => quoted = !quoted,
            ';' if !quoted => semi += 1,
            ',' if !quoted => comma += 1,
            _ => {}
        }
    }
    if semi > comma { b';' } else { b',' }
}

/// In a `;`-separated file a cell like `0,25` or `-1,5e-3` is a number with a decimal comma.
fn decimal_comma_to_point(cell: &str) -> String {
    let body = cell.strip_prefix(['-', '+']).unwrap_or(cell);
    let mut parts = body.splitn(2, ',');
    let (int, rest) = (parts.next().unwrap_or(""), parts.next());
    let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
    match rest {
        Some(r) if digits(int) && r.split(['e', 'E']).next().is_some_and(digits) => {
            cell.replacen(',', ".", 1)
        }
        _ => cell.to_string(),
    }
}

pub fn parse_table(text: &str) -> Result<(Vec<String>, Vec<Vec<String>>)> {
    let first = text
        .lines()
        .find(|l| !l.trim().is_empty() && !l.starts_with('#')) // the reader skips comments too
        .unwrap_or("");
    let delim = sniff_delimiter(first);
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delim)
        .has_headers(false)
        .flexible(true)
        .comment(Some(b'#'))
        .from_reader(text.as_bytes());
    let mut rows: Vec<Vec<String>> = Vec::new();
    for rec in rdr.records() {
        let rec = rec?;
        if rec.iter().all(|c| c.trim().is_empty()) {
            continue;
        }
        rows.push(
            rec.iter()
                .map(|s| {
                    let s = s.trim();
                    if delim == b';' {
                        decimal_comma_to_point(s)
                    } else {
                        s.to_string()
                    }
                })
                .collect(),
        );
    }
    if rows.is_empty() {
        anyhow::bail!("table is empty");
    }
    let header = rows.remove(0);
    Ok((header, rows))
}

pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.iter().sum::<f64>() / v.len() as f64
}

pub fn sd(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return 0.0;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

/// Tiny deterministic RNG (xorshift) so demos are reproducible with no extra crates.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn uni(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn norm(&mut self) -> f64 {
        let u1 = self.uni().max(1e-12);
        let u2 = self.uni();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    /// Student-t variate with `df` degrees of freedom.
    pub fn student_t(&mut self, df: f64) -> f64 {
        let k = df.round().max(1.0) as usize;
        let chi2: f64 = (0..k).map(|_| self.norm().powi(2)).sum();
        self.norm() / (chi2 / k as f64).max(1e-12).sqrt()
    }
}

/// Average ranks (1-based) for Spearman.
pub fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma).powi(2);
        sbb += (b[i] - mb).powi(2);
    }
    if saa <= 0.0 || sbb <= 0.0 {
        return 0.0;
    }
    sab / (saa * sbb).sqrt()
}

pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&ranks(a), &ranks(b))
}

pub fn get(url: &str) -> Result<Vec<u8>> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(180)))
        .build()
        .into();
    let mut resp = agent
        .get(url)
        .call()
        .map_err(|e| anyhow::anyhow!("GET {url} failed: {e}"))?;
    let bytes = resp
        .body_mut()
        .with_config()
        .limit(1_000_000_000)
        .read_to_vec()?;
    Ok(bytes)
}

/// Writes one line to stdout. A closed pipe is not an error for a reporting tool: the reader
/// chose to stop, so the output is dropped and the run continues.
pub fn stdout_line(args: std::fmt::Arguments<'_>) {
    let mut out = std::io::stdout().lock();
    if let Err(e) = out.write_fmt(args).and_then(|()| out.write_all(b"\n"))
        && e.kind() != std::io::ErrorKind::BrokenPipe
    {
        eprintln!("error: writing to stdout: {e}");
    }
}

/// Write text to `path`, or to stdout when `path == "-"`.
pub fn write_output(path: &str, content: &str) -> Result<()> {
    if path == "-" {
        let mut out = std::io::stdout().lock();
        let res = out.write_all(content.as_bytes()).and_then(|()| out.flush());
        if let Err(e) = res
            && e.kind() != std::io::ErrorKind::BrokenPipe
        {
            return Err(e.into());
        }
    } else {
        std::fs::write(path, content).with_context(|| format!("writing {path}"))?;
    }
    Ok(())
}

/// Linearly interpolated quantile on a sorted slice of finite values (`q` in 0..=1).
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Median of finite values in `v`.
pub fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(|a, b| a.total_cmp(b));
    quantile(&s, 0.5)
}

/// Median and unscaled median absolute deviation (MAD) of finite values in `v`.
pub fn median_mad(v: &[f64]) -> (f64, f64) {
    let med = median(v);
    if !med.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let devs: Vec<f64> = v
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .map(|x| (x - med).abs())
        .collect();
    (med, median(&devs))
}

/// Zero-dependency parallel map over `items`, preserving input order.
/// `jobs == 0` uses available hardware parallelism.
pub fn par_map<T: Sync, U: Send>(
    items: &[T],
    jobs: usize,
    f: impl Fn(usize, &T) -> U + Sync,
) -> Vec<U> {
    if items.len() <= 1 || jobs == 1 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let nthreads = if jobs == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        jobs
    }
    .min(items.len())
    .max(1);
    if nthreads <= 1 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let next = AtomicUsize::new(0);
    let mut chunks: Vec<Vec<(usize, U)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nthreads);
        for _ in 0..nthreads {
            handles.push(s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    local.push((idx, f(idx, &items[idx])));
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut flat: Vec<(usize, U)> = Vec::with_capacity(items.len());
    for c in &mut chunks {
        flat.append(c);
    }
    flat.sort_by_key(|(idx, _)| *idx);
    flat.into_iter().map(|(_, u)| u).collect()
}

/// Format with `n` significant digits (like C's %g, without trailing-zero trimming).
pub fn sig(x: f64, n: usize) -> String {
    if !x.is_finite() {
        return "NA".into();
    }
    if x == 0.0 {
        return "0".into();
    }
    let mag = x.abs().log10().floor() as i32;
    if !(-3..5).contains(&mag) {
        format!("{:.*e}", n.saturating_sub(1), x)
    } else {
        format!("{:.*}", (n as i32 - 1 - mag).max(0) as usize, x)
    }
}

/// Platform IDs (`GPL570`, ...) of the per-platform series matrices in an NCBI directory listing
/// for series `acc`. Only names of the exact form `<acc>-GPL<digits>_series_matrix.txt.gz` are
/// accepted, so nothing else in the listing can influence the file names written locally.
pub fn geo_platform_matrices(listing_html: &str, acc: &str) -> Vec<String> {
    let prefix = format!("{acc}-");
    let mut out: Vec<String> = listing_html
        .split("href=\"")
        .skip(1)
        .filter_map(|rest| rest.split('"').next())
        .filter_map(|href| href.strip_prefix(prefix.as_str()))
        .filter_map(|name| name.strip_suffix("_series_matrix.txt.gz"))
        .filter(|gpl| {
            gpl.strip_prefix("GPL")
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        })
        .map(str::to_string)
        .collect();
    out.sort();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::{decode, geo_platform_matrices, parse_table};
    use std::io::Write;

    #[test]
    fn all_members_of_a_gzip_file_are_read() {
        let mut bytes = vec![];
        for part in ["a\tb\n", "1\t2\n", ""] {
            let mut e = flate2::write::GzEncoder::new(vec![], flate2::Compression::default());
            e.write_all(part.as_bytes()).unwrap();
            bytes.extend(e.finish().unwrap());
        }
        assert_eq!(decode(bytes).unwrap(), "a\tb\n1\t2\n");
    }

    #[test]
    fn delimiter_is_sniffed_and_decimal_commas_converted() {
        let semi = "drug;dose;response\r\nA;0,001;0,95\r\nA;0,01;-1,5e-1\r\nA;1;x,y\r\n";
        let (h, rows) = parse_table(semi).unwrap();
        assert_eq!(h, ["drug", "dose", "response"]);
        assert_eq!(rows[0], ["A", "0.001", "0.95"]);
        assert_eq!(rows[1], ["A", "0.01", "-1.5e-1"]);
        assert_eq!(
            rows[2],
            ["A", "1", "x,y"],
            "non-numeric cells are left alone"
        );

        // Commas stay commas, including a semicolon inside a quoted header name.
        let (h, rows) = parse_table("\"drug; batch\",dose\nA,1,5\n").unwrap();
        assert_eq!(h, ["drug; batch", "dose"]);
        assert_eq!(rows[0], ["A", "1", "5"]);
        let (h, _) = parse_table("a\tb;c\n1\t2\n").unwrap();
        assert_eq!(h, ["a", "b;c"]);
    }

    #[test]
    fn platform_listing_is_parsed_strictly() {
        let html = r#"<a href="/geo/series/GSE10nnn/GSE10000/">Parent Directory</a>
<a href="GSE10000-GPL8321_series_matrix.txt.gz">x</a>
<a href="GSE10000-GPL1261_series_matrix.txt.gz">x</a>
<a href="GSE10000-GPL1261_series_matrix.txt.gz">dup</a>
<a href="GSE10000-GPL_series_matrix.txt.gz">no digits</a>
<a href="GSE10000-../evil_series_matrix.txt.gz">traversal</a>
<a href="GSE10000-GPL12/x_series_matrix.txt.gz">slash</a>
<a href="GSE10001-GPL5_series_matrix.txt.gz">other series</a>"#;
        assert_eq!(
            geo_platform_matrices(html, "GSE10000"),
            ["GPL1261", "GPL8321"]
        );
        assert!(geo_platform_matrices("<html></html>", "GSE10000").is_empty());
    }
}
