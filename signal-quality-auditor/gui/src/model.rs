//! Data returned by the bridge, plus the threshold form and value formatting.


use serde::Deserialize;
use serde_json::{Map, Value};

#[derive(Debug, Clone, Deserialize)]
pub struct Preset {
    pub pn_dir: String,
    pub kind: String,
    pub records: Vec<String>,
    #[serde(default)]
    pub channel: Option<String>,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RecordingInfo {
    pub label: String,
    pub fs: f64,
    pub kind: String,
    pub samples: u64,
    pub duration_s: f64,
    pub has_accel: bool,
    pub has_ground_truth: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DriftTrend {
    #[serde(default)]
    pub flagged: bool,
    #[serde(default)]
    pub evaluated: bool,
    #[serde(default)]
    pub baseline_shift_amplitudes: Option<f64>,
    #[serde(default)]
    pub baseline_slope_per_min: Option<f64>,
    #[serde(default)]
    pub gain_change_frac: Option<f64>,
    #[serde(default)]
    pub p_baseline: Option<f64>,
    #[serde(default)]
    pub p_gain: Option<f64>,
    #[serde(default)]
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Summary {
    pub verdict: String,
    pub duration_s: f64,
    #[serde(default)]
    pub usable_fraction: Option<f64>,
    #[serde(default)]
    pub longest_clean_s: Option<f64>,
    #[serde(default)]
    pub drift_trend: DriftTrend,
    #[serde(default)]
    pub accelerometer: Option<Map<String, Value>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Segment {
    pub kind: String,
    #[serde(default)]
    pub detail: Value,
    pub start_s: f64,
    pub end_s: f64,
    pub duration_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Stretch {
    pub start_s: f64,
    pub end_s: f64,
    pub duration_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Windows {
    pub t: Vec<f64>,
    pub beat_corr: Vec<Option<f64>>,
    pub periodicity: Vec<Option<f64>>,
    pub amp_z: Vec<Option<f64>>,
    pub hf_ratio: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Bins {
    pub t: Vec<f64>,
    pub baseline: Vec<Option<f64>>,
    pub amp: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Limits {
    pub beat_corr: Option<f64>,
    pub periodicity: Option<f64>,
    pub amp_z: Option<f64>,
    pub amp_z_low: Option<f64>,
    pub hf_ratio: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Truth {
    pub injected: String,
    #[serde(default)]
    pub detail: Value,
    pub start_s: f64,
    pub end_s: f64,
    pub flagged_as_same_kind: Option<f64>,
    pub excluded_from_usable: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Audit {
    pub label: String,
    pub summary: Summary,
    pub segments: Vec<Segment>,
    pub clean: Vec<Stretch>,
    pub windows: Option<Windows>,
    pub thresholds: Limits,
    pub bins: Option<Bins>,
    pub ground_truth: Vec<Truth>,
    pub masked_export: String,
}

impl Audit {
    /// Segments that are not "the whole record drifts".
    pub fn artefact_segments(&self) -> usize {
        self.segments.iter().filter(|s| s.duration_s < self.summary.duration_s - 1e-6).count()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Line {
    pub t: Vec<f64>,
    pub y: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Trace {
    pub t: Vec<f64>,
    pub x: Vec<Option<f64>>,
    pub baseline: Option<Line>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct BatchRow {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub verdict: String,
    pub duration_s: Option<f64>,
    pub fs: Option<f64>,
    pub usable_fraction: Option<f64>,
    pub analysable_fraction: Option<f64>,
    pub longest_clean_s: Option<f64>,
    pub dropout: Option<f64>,
    pub clipping: Option<f64>,
    pub motion: Option<f64>,
    pub drift: Option<f64>,
    pub slow_drift: Option<Value>,
    pub error: Option<String>,
}

pub fn display(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.as_f64().map_or_else(|| n.to_string(), |f| num(Some(f), 3)),
        other => other.to_string(),
    }
}

/// Fixed decimals with trailing zeros trimmed; blank for missing values.
pub fn num(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(v) if v.is_finite() => {
            let s = format!("{v:.decimals$}");
            if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
        }
        _ => String::new(),
    }
}

pub fn pct(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(v) if v.is_finite() => format!("{:.decimals$}%", v * 100.0),
        _ => "n/a".into(),
    }
}

pub fn signed_pct(v: Option<f64>) -> String {
    v.filter(|v| v.is_finite()).map_or_else(|| "n/a".into(), |v| format!("{:+.0}%", v * 100.0))
}

pub fn general(v: Option<f64>, sig: usize) -> String {
    match v {
        Some(v) if v.is_finite() => {
            if v != 0.0 && !(1e-3..1e4).contains(&v.abs()) {
                format!("{v:.prec$e}", prec = sig.saturating_sub(1))
            } else {
                let decimals = (sig as i32 - 1 - v.abs().max(1e-12).log10().floor() as i32).max(0) as usize;
                num(Some(v), decimals)
            }
        }
        _ => "n/a".into(),
    }
}

pub fn verdict_icon(verdict: &str) -> &'static str {
    match verdict {
        "PASS" => "✅",
        "REVIEW" => "⚠️",
        "FAIL" => "⛔",
        "ERROR" => "❗",
        _ => "",
    }
}

/// Trace window choices, as the Streamlit app offered them.
pub fn window_options(duration_s: f64) -> Vec<u32> {
    let mut opts: Vec<u32> = [10u32, 20, 30, 60, 120].into_iter().filter(|v| f64::from(*v) < duration_s).collect();
    let whole = (duration_s.floor() as u32).max(1);
    if !opts.contains(&whole) {
        opts.push(whole);
    }
    opts.sort_unstable();
    opts
}

pub fn default_window(opts: &[u32]) -> u32 {
    if opts.contains(&30) { 30 } else { opts[1.min(opts.len().saturating_sub(1))] }
}

// --- Thresholds ------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Thresholds {
    /// Full `Config.to_dict()`; fields the form doesn't show pass through.
    pub base: Map<String, Value>,
    pub source: String,
    pub use_beat_sqi: bool,
    pub min_beat_corr: f64,
    pub min_periodicity: f64,
    pub amp_z_high: f64,
    /// `None` = the per-kind default (ECG 0.25, PPG 0.15).
    pub max_hf_ratio: Option<f64>,
    pub flat_min_s: f64,
    pub wander_rel: f64,
    pub min_clean_s: f64,
    pub sentinels: String,
    pub accel_mode: String,
}

fn get(map: &Map<String, Value>, key: &str, default: f64) -> f64 {
    map.get(key).and_then(Value::as_f64).unwrap_or(default)
}

pub fn default_hf(kind: &str) -> f64 {
    if kind == "ecg" { 0.25 } else { 0.15 }
}

impl Thresholds {
    pub fn from_config(base: Map<String, Value>, source: impl Into<String>) -> Self {
        let sentinels = base
            .get("sentinel_values")
            .and_then(Value::as_array)
            .map(|vs| vs.iter().filter_map(Value::as_f64).map(|v| num(Some(v), 6)).collect::<Vec<_>>().join(", "))
            .unwrap_or_default();
        Self {
            source: source.into(),
            use_beat_sqi: base.get("use_beat_sqi").and_then(Value::as_bool).unwrap_or(true),
            min_beat_corr: get(&base, "min_beat_corr", 0.8),
            min_periodicity: get(&base, "min_periodicity", 0.35),
            amp_z_high: get(&base, "amp_z_high", 3.5),
            max_hf_ratio: base.get("max_hf_ratio").and_then(Value::as_f64),
            flat_min_s: get(&base, "flat_min_s", 0.25),
            wander_rel: get(&base, "wander_rel", 0.5),
            min_clean_s: get(&base, "min_clean_s", 10.0),
            accel_mode: base.get("accel_mode").and_then(Value::as_str).unwrap_or("flag").to_string(),
            sentinels,
            base,
        }
    }

    pub fn sentinel_values(&self) -> Result<Vec<f64>, String> {
        self.sentinels
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("'No data' values must be finite numbers (got '{s}')"))
            })
            .collect()
    }

    pub fn to_config(&self) -> Result<Value, String> {
        let mut map = self.base.clone();
        let mut set = |k: &str, v: Value| {
            map.insert(k.to_string(), v);
        };
        set("use_beat_sqi", self.use_beat_sqi.into());
        set("min_beat_corr", self.min_beat_corr.into());
        set("min_periodicity", self.min_periodicity.into());
        set("amp_z_high", self.amp_z_high.into());
        set("max_hf_ratio", self.max_hf_ratio.map_or(Value::Null, Value::from));
        set("flat_min_s", self.flat_min_s.into());
        set("wander_rel", self.wander_rel.into());
        set("min_clean_s", self.min_clean_s.into());
        set("sentinel_values", self.sentinel_values()?.into());
        set("accel_mode", self.accel_mode.clone().into());
        Ok(Value::Object(map))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn defaults() -> Map<String, Value> {
        json!({"min_beat_corr": 0.8, "max_hf_ratio": null, "sentinel_values": [0.0, -32768.0],
               "use_beat_sqi": true, "accel_mode": "flag", "win_s": 4.0})
        .as_object()
        .cloned()
        .unwrap()
    }

    #[test]
    fn thresholds_round_trip_and_keep_hidden_fields() {
        let mut t = Thresholds::from_config(defaults(), "default");
        assert_eq!(t.sentinels, "0, -32768");
        assert_eq!(t.max_hf_ratio, None);
        t.min_beat_corr = 0.6;
        t.max_hf_ratio = Some(0.3);
        let cfg = t.to_config().unwrap();
        assert_eq!(cfg["min_beat_corr"], 0.6);
        assert_eq!(cfg["max_hf_ratio"], 0.3);
        assert_eq!(cfg["win_s"], 4.0);
        assert_eq!(cfg["sentinel_values"], json!([0.0, -32768.0]));
        t.sentinels = "0, x".into();
        assert!(t.to_config().unwrap_err().contains("'x'"));
        t.sentinels = "0, NaN".into();
        assert!(t.to_config().is_err());
        t.sentinels = "inf".into();
        assert!(t.to_config().is_err());
    }

    #[test]
    fn window_options_match_the_old_app() {
        assert_eq!(window_options(240.0), vec![10, 20, 30, 60, 120, 240]);
        assert_eq!(default_window(&window_options(240.0)), 30);
        assert_eq!(window_options(25.5), vec![10, 20, 25]);
        assert_eq!(default_window(&window_options(25.5)), 20);
        assert_eq!(window_options(0.5), vec![1]);
        assert_eq!(default_window(&[1]), 1);
    }

    #[test]
    fn formatting() {
        assert_eq!(num(Some(12.5), 2), "12.5");
        assert_eq!(num(Some(3.0), 2), "3");
        assert_eq!(num(None, 2), "");
        assert_eq!(pct(Some(0.9123), 1), "91.2%");
        assert_eq!(signed_pct(Some(-0.12)), "-12%");
        assert_eq!(general(Some(0.000123), 2), "1.2e-4");
        assert_eq!(general(Some(0.0123), 2), "0.012");
        assert_eq!(display(&json!("hold")), "hold");
        assert_eq!(display(&json!(1.23456)), "1.235");
    }

    #[test]
    fn audit_json_parses() {
        let audit: Audit = serde_json::from_value(json!({
            "label": "x", "masked_export": "ok", "ground_truth": [], "bins": null, "windows": null,
            "summary": {"verdict": "PASS", "duration_s": 60.0, "usable_fraction": 0.95, "longest_clean_s": null,
                        "drift_trend": {"evaluated": false}},
            "segments": [{"kind": "drift", "detail": null, "start_s": 0.0, "end_s": 60.0, "duration_s": 60.0},
                         {"kind": "motion", "detail": "noise", "start_s": 1.0, "end_s": 3.0, "duration_s": 2.0}],
            "clean": [],
            "thresholds": {"beat_corr": 0.8, "periodicity": 0.35, "amp_z": 3.5, "amp_z_low": -4.0, "hf_ratio": 0.25}
        }))
        .unwrap();
        assert_eq!(audit.artefact_segments(), 1);
        let row: BatchRow = serde_json::from_value(json!({"name": "b.csv", "verdict": "ERROR", "error": "bad"})).unwrap();
        assert_eq!(row.error.as_deref(), Some("bad"));
    }
}
