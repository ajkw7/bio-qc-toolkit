//! Desktop app for the signal quality auditor (replaces the
//! Streamlit dashboard). The signal processing stays in the Python `sqa`
//! package; this app drives it through `python -m sqa gui-bridge`.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod bridge;
mod model;
mod plots;
mod win11;

use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;

use iced::widget::{
    Column, Row, button, canvas, checkbox, column, container, pick_list, progress_bar, row, rule, scrollable, slider,
    space, text, text_input,
};
use iced::{Alignment, Color, Element, Fill, Length, Task, Theme};
use serde_json::{Map, Value, json};

use bridge::Bridge;
use model::{
    Audit, BatchRow, Preset, RecordingInfo, Thresholds, Trace, default_hf, default_window, display, general, num,
    pct, signed_pct, verdict_icon, window_options,
};
use plots::{HLine, KINDS, Plot, Series, Span, StackedBars, Style, Timeline};

const CUSTOM: &str = "Custom";
const SIDEBAR_WIDTH: f32 = 340.0;

// --- Small enums ------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Single,
    Batch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Synthetic,
    PhysioNet,
    Csv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ecg,
    Ppg,
}

impl Kind {
    fn key(self) -> &'static str {
        match self {
            Kind::Ecg => "ecg",
            Kind::Ppg => "ppg",
        }
    }

    fn from_key(key: &str) -> Self {
        if key == "ppg" { Kind::Ppg } else { Kind::Ecg }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Timing {
    Rate,
    Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchSource {
    Csv,
    PhysioNet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ThemeChoice {
    #[default]
    System,
    Light,
    Dark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Job {
    Load,
    Audit,
    Batch,
    Export,
    Columns,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportKind {
    Thresholds,
    Segments,
    Clean,
    Epochs,
    Report,
    Masked,
    Batch,
}

impl ExportKind {
    fn file(self) -> (&'static str, &'static str, &'static str) {
        match self {
            ExportKind::Thresholds => ("thresholds", "thresholds.json", "json"),
            ExportKind::Segments => ("segments", "segments.csv", "csv"),
            ExportKind::Clean => ("clean", "clean_segments.csv", "csv"),
            ExportKind::Epochs => ("epochs", "usable_epochs.csv", "csv"),
            ExportKind::Report => ("report", "sqa_report.json", "json"),
            ExportKind::Masked => ("masked", "signal_masked.csv", "csv"),
            ExportKind::Batch => ("batch", "batch_summary.csv", "csv"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ThField {
    BeatCorr,
    Periodicity,
    AmpZ,
    HfRatio,
    Flat,
    Wander,
    MinClean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PnField {
    Dir,
    Record,
    Channel,
    Accel,
    Start,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchField {
    Fs,
    Column,
    TimeCol,
}

/// What the trace plot shows: (audit generation, start, window, baseline).
type TraceKey = (u64, f64, u32, bool);
type EpochKey = (u64, String, f64);

// --- Forms ------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SynthForm {
    kind: Kind,
    fs: u32,
    duration: f64,
    seed: String,
    counts: [String; 3],
    drift: bool,
    arrhythmia: bool,
    accel: bool,
}

impl Default for SynthForm {
    fn default() -> Self {
        Self {
            kind: Kind::Ecg,
            fs: 250,
            duration: 240.0,
            seed: "7".into(),
            counts: ["3".into(), "2".into(), "4".into()],
            drift: true,
            arrhythmia: false,
            accel: false,
        }
    }
}

impl SynthForm {
    fn args(&self) -> Result<Value, String> {
        let seed: u32 = self.seed.trim().parse().ok().filter(|s| *s <= 9999).ok_or("Seed must be 0-9999")?;
        let mut counts = [0u32; 3];
        for (slot, (raw, name)) in counts.iter_mut().zip(self.counts.iter().zip(["Dropouts", "Clips", "Motion"])) {
            *slot = raw.trim().parse().ok().filter(|n| *n <= 8).ok_or(format!("{name} must be 0-8"))?;
        }
        Ok(json!({
            "kind": self.kind.key(), "fs": self.fs, "duration": self.duration, "seed": seed,
            "n_drop": counts[0], "n_clip": counts[1], "n_motion": counts[2],
            "drift": self.drift, "arrhythmia": self.arrhythmia, "accel": self.accel,
        }))
    }
}

#[derive(Debug, Clone)]
struct PnForm {
    preset: String,
    pn_dir: String,
    record: String,
    channel: String,
    kind: Kind,
    accel: String,
    start: String,
    length: f64,
}

impl Default for PnForm {
    fn default() -> Self {
        Self {
            preset: CUSTOM.into(),
            pn_dir: "bidmc".into(),
            record: "bidmc01".into(),
            channel: "PLETH".into(),
            kind: Kind::Ppg,
            accel: String::new(),
            start: "0".into(),
            length: 300.0,
        }
    }
}

#[derive(Debug, Clone)]
struct CsvForm {
    kind: Kind,
    path: Option<PathBuf>,
    columns: Vec<String>,
    column: Option<String>,
    accel: Vec<String>,
    timing: Timing,
    fs: String,
    time_col: Option<String>,
    unit: String,
}

impl Default for CsvForm {
    fn default() -> Self {
        Self {
            kind: Kind::Ecg,
            path: None,
            columns: vec![],
            column: None,
            accel: vec![],
            timing: Timing::Rate,
            fs: "125".into(),
            time_col: None,
            unit: "s".into(),
        }
    }
}

impl CsvForm {
    fn other_columns(&self) -> Vec<String> {
        self.columns
            .iter()
            .filter(|c| Some(*c) != self.column.as_ref() && !self.accel.contains(c))
            .cloned()
            .collect()
    }

    fn args(&self) -> Result<Value, String> {
        let path = self.path.as_ref().ok_or("Choose a CSV file first")?;
        let column = self.column.as_ref().ok_or("Pick the signal column")?;
        let mut args = json!({
            "path": path.to_string_lossy(), "column": column, "kind": self.kind.key(), "accel_cols": self.accel,
        });
        match self.timing {
            Timing::Rate => {
                let fs: f64 = self
                    .fs
                    .trim()
                    .parse()
                    .ok()
                    .filter(|f: &f64| (1.0..=5000.0).contains(f))
                    .ok_or("Sampling rate must be 1-5000 Hz")?;
                args["fs"] = json!(fs);
            }
            Timing::Timestamp => {
                let tcol = self.time_col.as_ref().ok_or("Pick the timestamp column")?;
                args["time_col"] = json!(tcol);
                args["unit"] = json!(self.unit);
            }
        }
        Ok(args)
    }
}

#[derive(Debug, Clone)]
struct BatchForm {
    source: BatchSource,
    kind: Kind,
    files: Vec<PathBuf>,
    fs: String,
    column: String,
    time_col: String,
    unit: String,
    preset: Option<String>,
    records: BTreeSet<String>,
    length: f64,
    rows: Option<Vec<BatchRow>>,
}

impl Default for BatchForm {
    fn default() -> Self {
        Self {
            source: BatchSource::Csv,
            kind: Kind::Ecg,
            files: vec![],
            fs: "125".into(),
            column: String::new(),
            time_col: String::new(),
            unit: "s".into(),
            preset: None,
            records: BTreeSet::new(),
            length: 300.0,
            rows: None,
        }
    }
}

#[derive(Debug, Clone)]
struct TraceView {
    start: f64,
    window: u32,
    baseline: bool,
    data: Option<(TraceKey, Trace)>,
    inflight: bool,
}

impl Default for TraceView {
    fn default() -> Self {
        Self { start: 0.0, window: 30, baseline: false, data: None, inflight: false }
    }
}

// --- App ---------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Message {
    Init(Result<Value, String>),
    Tab(Tab),
    Source(Source),
    CycleTheme,
    DismissStatus,

    SynthKind(Kind),
    SynthFs(u32),
    SynthDuration(f64),
    SynthSeed(String),
    SynthCount(usize, String),
    SynthDrift(bool),
    SynthArrhythmia(bool),
    SynthAccel(bool),
    Reload,

    PnPreset(String),
    PnText(PnField, String),
    PnKind(Kind),
    PnLength(f64),
    PnLoad,

    CsvKind(Kind),
    CsvBrowse,
    CsvPicked(Option<PathBuf>),
    CsvColumns(PathBuf, Result<Value, String>),
    CsvColumn(String),
    CsvAccel(String, bool),
    CsvTiming(Timing),
    CsvFs(String),
    CsvTimeCol(String),
    CsvUnit(String),
    CsvLoad,

    Loaded(u64, Result<(RecordingInfo, Audit), String>),

    ToggleThresholds,
    Th(ThField, f64),
    ThBeat(bool),
    ThSentinels(String),
    ThAccelMode(String),
    ThCommit,
    ThLoad,
    ThPicked(Option<PathBuf>),
    ThLoaded(String, Result<Value, String>),
    ThReset,
    Audited(u64, Result<Audit, String>),

    TraceStart(f64),
    TraceWindow(u32),
    TraceBaseline(bool),
    TraceLoaded(TraceKey, Result<Trace, String>),
    ToggleDiagnostics,
    ToggleDrift,
    ToggleTruth,
    EpochLength(String),
    MinUsable(f64),
    Epochs(EpochKey, Result<Value, String>),

    Export(ExportKind),
    ExportTo(ExportKind, Option<PathBuf>),
    Exported(Result<Value, String>),

    BatchSource(BatchSource),
    BatchKind(Kind),
    BatchPick,
    BatchPicked(Vec<PathBuf>),
    BatchText(BatchField, String),
    BatchUnit(String),
    BatchPreset(String),
    BatchRecord(String, bool),
    BatchAllRecords(bool),
    BatchLength(f64),
    BatchRun,
    BatchDone(Result<Vec<BatchRow>, String>),
}

#[derive(Debug)]
struct App {
    bridge: Bridge,
    theme: ThemeChoice,
    tab: Tab,
    source: Source,
    presets: Vec<(String, Preset)>,
    default_config: Map<String, Value>,

    synth: SynthForm,
    pn: PnForm,
    csv: CsvForm,
    batch: BatchForm,

    thresholds: Thresholds,
    show_thresholds: bool,
    /// Config of the audit on screen, to skip re-auditing with identical settings.
    audited_config: Option<Value>,

    recording: Option<RecordingInfo>,
    audit: Option<Audit>,
    hint: String,
    status: Option<(bool, String)>,
    busy: HashSet<Job>,
    load_gen: u64,
    audit_gen: u64,

    trace: TraceView,
    show_diagnostics: bool,
    show_drift: bool,
    show_truth: bool,
    epoch_length: String,
    min_usable: f64,
    epochs: Option<(EpochKey, u64, u64)>,
}

fn kind_toggle<'a>(current: Kind, on: impl Fn(Kind) -> Message) -> Element<'a, Message> {
    row![choice("ECG", current == Kind::Ecg, on(Kind::Ecg)), choice("PPG", current == Kind::Ppg, on(Kind::Ppg))]
        .spacing(4)
        .into()
}

fn choice<'a>(label: &'a str, selected: bool, message: Message) -> Element<'a, Message> {
    button(text(label).size(13))
        .padding([4, 10])
        .style(if selected { button::primary } else { button::secondary })
        .on_press(message)
        .into()
}

fn caption<'a>(content: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(content).size(12).style(|theme: &Theme| text::Style {
        color: Some(Color { a: 0.7, ..theme.palette().text }),
    })
}

fn heading<'a>(content: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(content).size(18)
}

fn field<'a>(label: &'a str, input: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    column![text(label).size(13), input.into()].spacing(3).into()
}

fn metric<'a>(label: String, value: String) -> Element<'a, Message> {
    container(column![caption(label), text(value).size(22)].spacing(2))
        .padding([8, 12])
        .width(Fill)
        .style(container::bordered_box)
        .into()
}

fn expander<'a>(title: &'a str, open: bool, message: Message) -> Element<'a, Message> {
    button(text(format!("{} {title}", if open { "▾" } else { "▸" })).size(14))
        .style(button::text)
        .padding([4, 0])
        .on_press(message)
        .into()
}

fn notice<'a>(content: String, color: Color) -> Element<'a, Message> {
    container(text(content).size(13))
        .padding(10)
        .width(Fill)
        .style(move |theme: &Theme| container::Style {
            background: Some(Color { a: 0.15, ..color }.into()),
            border: iced::Border { color, width: 1.0, radius: 6.0.into() },
            text_color: Some(theme.palette().text),
            ..container::Style::default()
        })
        .into()
}

const WARN: Color = Color::from_rgb(0.85, 0.6, 0.0);
const INFO: Color = Color::from_rgb(0.2, 0.5, 0.85);
const ERROR: Color = Color::from_rgb(0.8, 0.25, 0.25);
const SUCCESS: Color = Color::from_rgb(0.2, 0.6, 0.35);

/// A simple table: header row, rule, rows; cells share the width by `weights`.
fn table<'a>(headers: &[&'a str], weights: &[u16], rows: Vec<Vec<Element<'a, Message>>>, max_height: f32) -> Element<'a, Message> {
    let head = Row::with_children(
        headers
            .iter()
            .zip(weights)
            .map(|(h, w)| text(*h).size(13).width(Length::FillPortion(*w)).into()),
    )
    .spacing(8);
    let body = Column::with_children(rows.into_iter().map(|cells| {
        Row::with_children(
            cells
                .into_iter()
                .zip(weights)
                .map(|(c, w)| container(c).width(Length::FillPortion(*w)).clip(true).into()),
        )
        .spacing(8)
        .into()
    }))
    .spacing(4);
    container(column![head, rule::horizontal(1), scrollable(body).height(Length::Shrink)].spacing(6))
        .padding(10)
        .width(Fill)
        .max_height(max_height)
        .style(container::bordered_box)
        .into()
}

fn cell<'a>(content: String) -> Element<'a, Message> {
    text(content).size(13).wrapping(text::Wrapping::WordOrGlyph).into()
}

async fn save_dialog(kind: ExportKind) -> Option<PathBuf> {
    let (_, file, ext) = kind.file();
    rfd::AsyncFileDialog::new()
        .set_title("Export")
        .set_file_name(file)
        .add_filter(ext.to_uppercase(), &[ext])
        .save_file()
        .await
        .map(|h| h.path().to_path_buf())
}

impl App {
    fn new() -> (Self, Task<Message>) {
        let bridge = Bridge::default();
        let app = Self {
            bridge: bridge.clone(),
            theme: ThemeChoice::System,
            tab: Tab::Single,
            source: Source::Synthetic,
            presets: vec![],
            default_config: Map::new(),
            synth: SynthForm::default(),
            pn: PnForm::default(),
            csv: CsvForm::default(),
            batch: BatchForm::default(),
            thresholds: Thresholds::from_config(Map::new(), "default"),
            show_thresholds: false,
            audited_config: None,
            recording: None,
            audit: None,
            hint: "Starting the sqa bridge…".into(),
            status: None,
            busy: HashSet::from([Job::Load]),
            load_gen: 0,
            audit_gen: 0,
            trace: TraceView::default(),
            show_diagnostics: false,
            show_drift: false,
            show_truth: false,
            epoch_length: "30".into(),
            min_usable: 0.9,
            epochs: None,
        };
        (app, Task::perform(bridge.request("init", json!({})), Message::Init))
    }

    fn kind(&self) -> &str {
        match (&self.recording, self.source) {
            (Some(r), _) => &r.kind,
            (None, Source::Synthetic) => self.synth.kind.key(),
            (None, Source::PhysioNet) => self.pn.kind.key(),
            (None, Source::Csv) => self.csv.kind.key(),
        }
    }

    fn preset(&self, name: &str) -> Option<&Preset> {
        self.presets.iter().find(|(n, _)| n == name).map(|(_, p)| p)
    }

    fn fail(&mut self, message: impl Into<String>) {
        self.status = Some((true, message.into()));
    }

    // --- loading and auditing ---

    fn load(&mut self, op: &'static str, args: Value) -> Task<Message> {
        let config = match self.thresholds.to_config() {
            Ok(c) => c,
            Err(e) => {
                self.fail(e);
                return Task::none();
            }
        };
        self.load_gen += 1;
        let generation = self.load_gen;
        self.busy.insert(Job::Load);
        self.audited_config = Some(config.clone());
        let requests = vec![(op, args), ("audit", json!({ "config": config }))];
        Task::perform(self.bridge.clone().run(requests), move |result| {
            Message::Loaded(
                generation,
                result.and_then(|values| {
                    let info = serde_json::from_value(values[0].clone()).map_err(|e| e.to_string())?;
                    let audit = serde_json::from_value(values[1].clone()).map_err(|e| e.to_string())?;
                    Ok((info, audit))
                }),
            )
        })
    }

    fn reload_synthetic(&mut self) -> Task<Message> {
        match self.synth.args() {
            Ok(args) => {
                self.hint = "Generating…".into();
                self.load("load_synthetic", args)
            }
            Err(e) => {
                self.fail(e);
                Task::none()
            }
        }
    }

    fn reaudit(&mut self) -> Task<Message> {
        if self.recording.is_none() {
            return Task::none();
        }
        let config = match self.thresholds.to_config() {
            Ok(c) => c,
            Err(e) => {
                self.fail(e);
                return Task::none();
            }
        };
        if self.audited_config.as_ref() == Some(&config) {
            return Task::none();
        }
        self.audited_config = Some(config.clone());
        self.audit_gen += 1;
        let generation = self.audit_gen;
        self.busy.insert(Job::Audit);
        Task::perform(self.bridge.clone().request("audit", json!({ "config": config })), move |r| {
            Message::Audited(generation, r.and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string())))
        })
    }

    /// New audit on screen: reset the trace and per-epoch counts.
    fn show_audit(&mut self, audit: Audit) -> Task<Message> {
        self.audit_gen += 1;
        self.busy.remove(&Job::Audit);
        let opts = window_options(audit.summary.duration_s);
        if !opts.contains(&self.trace.window) {
            self.trace.window = default_window(&opts);
        }
        self.trace.start = self.trace.start.clamp(0.0, self.max_start(&audit));
        self.trace.data = None;
        self.trace.inflight = false;
        self.audit = Some(audit);
        Task::batch([self.request_trace(), self.request_epochs()])
    }

    fn max_start(&self, audit: &Audit) -> f64 {
        (audit.summary.duration_s - f64::from(self.trace.window)).max(0.0)
    }

    fn trace_key(&self) -> TraceKey {
        (self.audit_gen, self.trace.start, self.trace.window, self.trace.baseline)
    }

    /// Coalesces rapid slider moves: one request in flight, the latest wins.
    fn request_trace(&mut self) -> Task<Message> {
        if self.audit.is_none() || self.trace.inflight {
            return Task::none();
        }
        let key = self.trace_key();
        if self.trace.data.as_ref().is_some_and(|(k, _)| *k == key) {
            return Task::none();
        }
        self.trace.inflight = true;
        let args = json!({"start": key.1, "window": key.2, "baseline": key.3});
        Task::perform(self.bridge.clone().request("trace", args), move |r| {
            Message::TraceLoaded(key, r.and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string())))
        })
    }

    fn request_epochs(&mut self) -> Task<Message> {
        let Ok(length) = self.epoch_length.trim().parse::<f64>() else {
            return Task::none();
        };
        if self.audit.is_none() || !(5.0..=600.0).contains(&length) {
            return Task::none();
        }
        let key = (self.audit_gen, self.epoch_length.clone(), self.min_usable);
        let args = json!({"window_s": length, "min_usable": self.min_usable});
        Task::perform(self.bridge.clone().request("epochs", args), move |r| Message::Epochs(key.clone(), r))
    }

    fn export_args(&self, kind: ExportKind, path: &std::path::Path) -> Result<Value, String> {
        let mut args = json!({"what": kind.file().0, "path": path.to_string_lossy()});
        match kind {
            ExportKind::Thresholds => args["config"] = self.thresholds.to_config()?,
            ExportKind::Epochs => {
                let len: f64 = self
                    .epoch_length
                    .trim()
                    .parse()
                    .ok()
                    .filter(|l: &f64| (5.0..=600.0).contains(l))
                    .ok_or("Epoch length must be 5-600 s")?;
                args["window_s"] = json!(len);
                args["min_usable"] = json!(self.min_usable);
            }
            _ => {}
        }
        Ok(args)
    }

    fn batch_request(&self) -> Result<(&'static str, Value), String> {
        let config = self.thresholds.to_config()?;
        let b = &self.batch;
        match b.source {
            BatchSource::Csv => {
                if b.files.is_empty() {
                    return Err("Choose some CSV files first".into());
                }
                let time_col = b.time_col.trim();
                let fs = if time_col.is_empty() {
                    Some(
                        b.fs.trim()
                            .parse::<f64>()
                            .ok()
                            .filter(|f| (1.0..=5000.0).contains(f))
                            .ok_or("Sampling rate must be 1-5000 Hz")?,
                    )
                } else {
                    None
                };
                Ok((
                    "batch_csv",
                    json!({
                        "paths": b.files.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>(),
                        "kind": b.kind.key(), "fs": fs, "column": b.column.trim(),
                        "time_col": time_col, "unit": b.unit, "config": config,
                    }),
                ))
            }
            BatchSource::PhysioNet => {
                let preset = b.preset.clone().ok_or("Pick a database")?;
                if b.records.is_empty() {
                    return Err("Pick at least one record".into());
                }
                Ok((
                    "batch_physionet",
                    json!({"preset": preset, "records": b.records, "duration_s": b.length, "config": config}),
                ))
            }
        }
    }

    fn select_batch_preset(&mut self, name: String) {
        self.batch.records = self.preset(&name).map(|p| p.records.iter().take(5).cloned().collect()).unwrap_or_default();
        self.batch.preset = Some(name);
    }

    fn select_pn_preset(&mut self, name: String) {
        if let Some(p) = self.preset(&name).cloned() {
            self.pn.pn_dir = p.pn_dir;
            self.pn.kind = Kind::from_key(&p.kind);
            self.pn.record = p.records.first().cloned().unwrap_or_default();
            self.pn.channel = p.channel.unwrap_or_default();
        }
        self.pn.preset = name;
    }

    fn clear_recording(&mut self, hint: &str) {
        self.load_gen += 1;
        self.audit_gen += 1;
        self.busy.remove(&Job::Load);
        self.busy.remove(&Job::Audit);
        self.recording = None;
        self.audit = None;
        self.audited_config = None;
        self.hint = hint.into();
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Init(result) => {
                self.busy.remove(&Job::Load);
                match result {
                    Ok(value) => {
                        if let Some(presets) = value["presets"].as_object() {
                            self.presets = presets
                                .iter()
                                .filter_map(|(k, v)| Some((k.clone(), serde_json::from_value(v.clone()).ok()?)))
                                .collect();
                        }
                        self.default_config = value["config"].as_object().cloned().unwrap_or_default();
                        self.thresholds = Thresholds::from_config(self.default_config.clone(), "default");
                        if let Some(first) = self.presets.first().map(|(n, _)| n.clone()) {
                            self.select_batch_preset(first);
                        }
                        return self.reload_synthetic();
                    }
                    Err(e) => {
                        self.hint = e;
                    }
                }
            }
            Message::Tab(tab) => self.tab = tab,
            Message::Source(source) => {
                if source == self.source {
                    return Task::none();
                }
                self.source = source;
                match source {
                    Source::Synthetic => return self.reload_synthetic(),
                    Source::PhysioNet => {
                        self.clear_recording("Pick a database and record in the sidebar, then press Load record.");
                    }
                    Source::Csv => self.clear_recording(
                        "Choose a CSV with one column per channel. Give a sampling rate or a timestamp column \
                         (timestamp gaps are then reported as dropouts). Optional accelerometer columns improve \
                         motion detection.",
                    ),
                }
            }
            Message::CycleTheme => {
                self.theme = match self.theme {
                    ThemeChoice::System => ThemeChoice::Light,
                    ThemeChoice::Light => ThemeChoice::Dark,
                    ThemeChoice::Dark => ThemeChoice::System,
                };
            }
            Message::DismissStatus => self.status = None,

            Message::SynthKind(kind) => {
                self.synth.kind = kind;
                return self.reload_synthetic();
            }
            Message::SynthFs(fs) => {
                self.synth.fs = fs;
                return self.reload_synthetic();
            }
            Message::SynthDuration(d) => self.synth.duration = d,
            Message::SynthSeed(s) => {
                self.synth.seed = s;
                return if self.synth.args().is_ok() { self.reload_synthetic() } else { Task::none() };
            }
            Message::SynthCount(i, s) => {
                self.synth.counts[i] = s;
                return if self.synth.args().is_ok() { self.reload_synthetic() } else { Task::none() };
            }
            Message::SynthDrift(v) => {
                self.synth.drift = v;
                return self.reload_synthetic();
            }
            Message::SynthArrhythmia(v) => {
                self.synth.arrhythmia = v;
                return self.reload_synthetic();
            }
            Message::SynthAccel(v) => {
                self.synth.accel = v;
                return self.reload_synthetic();
            }
            Message::Reload => return self.reload_synthetic(),

            Message::PnPreset(name) => self.select_pn_preset(name),
            Message::PnText(f, v) => match f {
                PnField::Dir => self.pn.pn_dir = v,
                PnField::Record => self.pn.record = v,
                PnField::Channel => self.pn.channel = v,
                PnField::Accel => self.pn.accel = v,
                PnField::Start => self.pn.start = v,
            },
            Message::PnKind(k) => self.pn.kind = k,
            Message::PnLength(l) => self.pn.length = l,
            Message::PnLoad => {
                let Some(start) = self.pn.start.trim().parse::<f64>().ok().filter(|s| s.is_finite()) else {
                    self.fail("Start must be a number of seconds");
                    return Task::none();
                };
                self.hint = format!("Downloading {}/{} from PhysioNet…", self.pn.pn_dir, self.pn.record);
                self.recording = None;
                self.audit = None;
                let args = json!({
                    "pn_dir": self.pn.pn_dir.trim(), "record": self.pn.record.trim(), "channel": self.pn.channel.trim(),
                    "kind": self.pn.kind.key(), "accel": self.pn.accel, "start_s": start.max(0.0),
                    "duration_s": self.pn.length,
                });
                return self.load("load_physionet", args);
            }

            Message::CsvKind(k) => self.csv.kind = k,
            Message::CsvBrowse => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Open recording")
                            .add_filter("CSV", &["csv", "txt"])
                            .pick_file()
                            .await
                            .map(|h| h.path().to_path_buf())
                    },
                    Message::CsvPicked,
                );
            }
            Message::CsvPicked(None) => {}
            Message::CsvPicked(Some(path)) => {
                self.busy.insert(Job::Columns);
                let args = json!({"path": path.to_string_lossy()});
                return Task::perform(self.bridge.clone().request("csv_columns", args), move |r| {
                    Message::CsvColumns(path.clone(), r)
                });
            }
            Message::CsvColumns(path, result) => {
                self.busy.remove(&Job::Columns);
                match result {
                    Ok(v) => {
                        let columns: Vec<String> = v["columns"]
                            .as_array()
                            .map(|a| a.iter().map(display).collect())
                            .unwrap_or_default();
                        self.csv.column = columns.get(1.min(columns.len().saturating_sub(1))).cloned();
                        self.csv.columns = columns;
                        self.csv.accel.clear();
                        self.csv.time_col = None;
                        self.csv.timing = Timing::Rate;
                        self.csv.path = Some(path);
                    }
                    Err(e) => self.fail(format!("Could not read the file: {e}")),
                }
            }
            Message::CsvColumn(c) => {
                self.csv.accel.retain(|a| *a != c);
                self.csv.column = Some(c);
                self.csv.time_col = None;
            }
            Message::CsvAccel(c, on) => {
                if on && self.csv.accel.len() < 3 {
                    self.csv.accel.push(c);
                } else if !on {
                    self.csv.accel.retain(|a| *a != c);
                }
                if self.csv.time_col.as_ref().is_some_and(|t| self.csv.accel.contains(t)) {
                    self.csv.time_col = None;
                }
            }
            Message::CsvTiming(t) => {
                self.csv.timing = t;
                if t == Timing::Timestamp && self.csv.time_col.is_none() {
                    self.csv.time_col = self.csv.other_columns().first().cloned();
                }
            }
            Message::CsvFs(v) => self.csv.fs = v,
            Message::CsvTimeCol(c) => self.csv.time_col = Some(c),
            Message::CsvUnit(u) => self.csv.unit = u,
            Message::CsvLoad => match self.csv.args() {
                Ok(args) => {
                    self.hint = "Loading…".into();
                    return self.load("load_csv", args);
                }
                Err(e) => self.fail(e),
            },

            Message::Loaded(generation, result) => {
                if generation != self.load_gen {
                    return Task::none();
                }
                self.busy.remove(&Job::Load);
                match result {
                    Ok((info, audit)) => {
                        self.status = self.status.take().filter(|(error, _)| !error);
                        self.recording = Some(info);
                        return self.show_audit(audit);
                    }
                    Err(e) => {
                        self.recording = None;
                        self.audit = None;
                        self.audited_config = None;
                        self.hint = match self.source {
                            Source::PhysioNet => format!(
                                "Could not load {}/{}: {e}\n\nPhysioNet needs outbound access to physionet.org. \
                                 Otherwise download the record yourself and use Upload CSV.",
                                self.pn.pn_dir, self.pn.record
                            ),
                            Source::Csv => format!("Could not read the file: {e}"),
                            Source::Synthetic => e,
                        };
                    }
                }
            }

            Message::ToggleThresholds => self.show_thresholds = !self.show_thresholds,
            Message::Th(f, v) => {
                let t = &mut self.thresholds;
                match f {
                    ThField::BeatCorr => t.min_beat_corr = v,
                    ThField::Periodicity => t.min_periodicity = v,
                    ThField::AmpZ => t.amp_z_high = v,
                    ThField::HfRatio => t.max_hf_ratio = Some(v),
                    ThField::Flat => t.flat_min_s = v,
                    ThField::Wander => t.wander_rel = v,
                    ThField::MinClean => t.min_clean_s = v,
                }
            }
            Message::ThBeat(v) => {
                self.thresholds.use_beat_sqi = v;
                return self.reaudit();
            }
            Message::ThSentinels(s) => {
                self.thresholds.sentinels = s;
                if self.thresholds.sentinel_values().is_ok() {
                    return self.reaudit();
                }
            }
            Message::ThAccelMode(m) => {
                self.thresholds.accel_mode = m;
                return self.reaudit();
            }
            Message::ThCommit => return self.reaudit(),
            Message::ThLoad => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Load thresholds")
                            .add_filter("JSON", &["json"])
                            .pick_file()
                            .await
                            .map(|h| h.path().to_path_buf())
                    },
                    Message::ThPicked,
                );
            }
            Message::ThPicked(None) => {}
            Message::ThPicked(Some(path)) => {
                let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                let args = json!({"path": path.to_string_lossy()});
                return Task::perform(self.bridge.clone().request("config_load", args), move |r| {
                    Message::ThLoaded(name.clone(), r)
                });
            }
            Message::ThLoaded(name, result) => match result {
                Ok(v) => {
                    self.thresholds = Thresholds::from_config(v["config"].as_object().cloned().unwrap_or_default(), name);
                    return self.reaudit();
                }
                Err(e) => self.fail(format!("Bad thresholds file: {e}")),
            },
            Message::ThReset => {
                self.thresholds = Thresholds::from_config(self.default_config.clone(), "default");
                return self.reaudit();
            }
            Message::Audited(generation, result) => {
                if generation != self.audit_gen {
                    return Task::none();
                }
                self.busy.remove(&Job::Audit);
                match result {
                    Ok(audit) => return self.show_audit(audit),
                    Err(e) => {
                        self.audited_config = None;
                        self.fail(e);
                    }
                }
            }

            Message::TraceStart(s) => {
                self.trace.start = s;
                return self.request_trace();
            }
            Message::TraceWindow(w) => {
                self.trace.window = w;
                if let Some(audit) = &self.audit {
                    self.trace.start = self.trace.start.min(self.max_start(audit));
                }
                return self.request_trace();
            }
            Message::TraceBaseline(b) => {
                self.trace.baseline = b;
                return self.request_trace();
            }
            Message::TraceLoaded(key, result) => {
                self.trace.inflight = false;
                if key.0 == self.audit_gen {
                    match result {
                        Ok(trace) => self.trace.data = Some((key, trace)),
                        Err(e) => {
                            self.fail(e);
                            return Task::none();
                        }
                    }
                }
                return self.request_trace();
            }
            Message::ToggleDiagnostics => self.show_diagnostics = !self.show_diagnostics,
            Message::ToggleDrift => self.show_drift = !self.show_drift,
            Message::ToggleTruth => self.show_truth = !self.show_truth,
            Message::EpochLength(v) => {
                self.epoch_length = v;
                return self.request_epochs();
            }
            Message::MinUsable(v) => {
                self.min_usable = v;
                return self.request_epochs();
            }
            Message::Epochs(key, result) => {
                if key == (self.audit_gen, self.epoch_length.clone(), self.min_usable)
                    && let Ok(v) = result {
                        self.epochs = Some((key, v["ok"].as_u64().unwrap_or(0), v["total"].as_u64().unwrap_or(0)));
                    }
            }

            Message::Export(kind) => {
                return Task::perform(save_dialog(kind), move |path| Message::ExportTo(kind, path));
            }
            Message::ExportTo(_, None) => {}
            Message::ExportTo(kind, Some(path)) => match self.export_args(kind, &path) {
                Ok(args) => {
                    self.busy.insert(Job::Export);
                    return Task::perform(self.bridge.clone().request("export", args), Message::Exported);
                }
                Err(e) => self.fail(e),
            },
            Message::Exported(result) => {
                self.busy.remove(&Job::Export);
                self.status = Some(match result {
                    Ok(v) => (false, format!("Saved {}", v["path"].as_str().unwrap_or(""))),
                    Err(e) => (true, format!("Export failed: {e}")),
                });
            }

            Message::BatchSource(s) => self.batch.source = s,
            Message::BatchKind(k) => self.batch.kind = k,
            Message::BatchPick => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("CSV files (same layout)")
                            .add_filter("CSV", &["csv"])
                            .pick_files()
                            .await
                            .map(|hs| hs.iter().map(|h| h.path().to_path_buf()).collect())
                            .unwrap_or_default()
                    },
                    Message::BatchPicked,
                );
            }
            Message::BatchPicked(files) => {
                if !files.is_empty() {
                    self.batch.files = files;
                }
            }
            Message::BatchText(f, v) => match f {
                BatchField::Fs => self.batch.fs = v,
                BatchField::Column => self.batch.column = v,
                BatchField::TimeCol => self.batch.time_col = v,
            },
            Message::BatchUnit(u) => self.batch.unit = u,
            Message::BatchPreset(p) => self.select_batch_preset(p),
            Message::BatchRecord(r, on) => {
                if on {
                    self.batch.records.insert(r);
                } else {
                    self.batch.records.remove(&r);
                }
            }
            Message::BatchAllRecords(all) => {
                self.batch.records = if all {
                    self.batch
                        .preset
                        .as_deref()
                        .and_then(|p| self.preset(p))
                        .map(|p| p.records.iter().cloned().collect())
                        .unwrap_or_default()
                } else {
                    BTreeSet::new()
                };
            }
            Message::BatchLength(l) => self.batch.length = l,
            Message::BatchRun => match self.batch_request() {
                Ok((op, args)) => {
                    self.busy.insert(Job::Batch);
                    return Task::perform(self.bridge.clone().request(op, args), |r| {
                        Message::BatchDone(r.and_then(|v| {
                            serde_json::from_value(v["rows"].clone()).map_err(|e| e.to_string())
                        }))
                    });
                }
                Err(e) => self.fail(e),
            },
            Message::BatchDone(result) => {
                self.busy.remove(&Job::Batch);
                match result {
                    Ok(rows) => self.batch.rows = Some(rows),
                    Err(e) => self.fail(format!("Batch failed: {e}")),
                }
            }
        }
        Task::none()
    }

    // --- views ---

    fn view(&self) -> Element<'_, Message> {
        let busy_label = if self.busy.contains(&Job::Batch) {
            "Auditing batch…"
        } else if self.busy.contains(&Job::Load) {
            "Loading…"
        } else if self.busy.contains(&Job::Audit) {
            "Auditing…"
        } else if self.busy.contains(&Job::Export) {
            "Saving…"
        } else {
            ""
        };
        let theme_label = match self.theme {
            ThemeChoice::System => "Theme: system",
            ThemeChoice::Light => "Theme: light",
            ThemeChoice::Dark => "Theme: dark",
        };
        let header = row![
            text("Signal quality auditor").size(24),
            space::horizontal(),
            caption(busy_label),
            choice("Single recording", self.tab == Tab::Single, Message::Tab(Tab::Single)),
            choice("Batch", self.tab == Tab::Batch, Message::Tab(Tab::Batch)),
            button(text(theme_label).size(13)).padding([4, 10]).style(button::text).on_press(Message::CycleTheme),
        ]
        .spacing(10)
        .align_y(Alignment::Center);

        let mut main = column![header].spacing(14);
        if let Some((error, message)) = &self.status {
            main = main.push(
                row![
                    container(notice(message.clone(), if *error { ERROR } else { SUCCESS })).width(Fill),
                    button(text("×")).style(button::text).on_press(Message::DismissStatus)
                ]
                .align_y(Alignment::Center),
            );
        }
        main = main.push(match self.tab {
            Tab::Single => self.single_view(),
            Tab::Batch => self.batch_view(),
        });

        row![
            container(scrollable(self.sidebar().padding(16)).height(Fill))
                .width(SIDEBAR_WIDTH)
                .height(Fill)
                .style(container::rounded_box),
            scrollable(container(main).padding([16, 24])).height(Fill).width(Fill),
        ]
        .into()
    }

    fn sidebar(&self) -> Column<'_, Message> {
        let mut col = column![
            heading("Signal quality auditor"),
            text("Data source").size(13),
            row![
                choice("Synthetic demo", self.source == Source::Synthetic, Message::Source(Source::Synthetic)),
                choice("PhysioNet", self.source == Source::PhysioNet, Message::Source(Source::PhysioNet)),
                choice("CSV", self.source == Source::Csv, Message::Source(Source::Csv)),
            ]
            .spacing(4),
        ]
        .spacing(10);
        col = col.push(match self.source {
            Source::Synthetic => self.synth_form(),
            Source::PhysioNet => self.pn_form(),
            Source::Csv => self.csv_form(),
        });
        col.push(rule::horizontal(1)).push(self.threshold_form())
    }

    fn synth_form(&self) -> Element<'_, Message> {
        let s = &self.synth;
        let count = |i: usize, label: &'static str| {
            field(label, text_input("0-8", &s.counts[i]).on_input(move |v| Message::SynthCount(i, v)).width(Fill))
        };
        column![
            field("Signal", kind_toggle(s.kind, Message::SynthKind)),
            field("Sampling rate (Hz)", pick_list([64u32, 125, 250, 360], Some(s.fs), Message::SynthFs).width(Fill)),
            field(
                "Duration (s)",
                row![
                    slider(60.0..=600.0, s.duration, Message::SynthDuration).step(30.0).on_release(Message::Reload),
                    text(format!("{:.0}", s.duration)).size(13).width(36),
                ]
                .spacing(8)
                .align_y(Alignment::Center)
            ),
            field("Seed", text_input("0-9999", &s.seed).on_input(Message::SynthSeed)),
            row![count(0, "Dropouts"), count(1, "Clips"), count(2, "Motion")].spacing(6),
            checkbox(s.drift).label("Slow sensor drift (gain decay + baseline ramp)").on_toggle(Message::SynthDrift).size(16).text_size(13),
            checkbox(s.arrhythmia).label("Arrhythmia (irregular rhythm, ectopic beats)").on_toggle(Message::SynthArrhythmia).size(16).text_size(13),
            caption("Clean-looking but irregular: should NOT be flagged as motion."),
            checkbox(s.accel).label("Include accelerometer").on_toggle(Message::SynthAccel).size(16).text_size(13),
        ]
        .spacing(10)
        .into()
    }

    fn pn_form(&self) -> Element<'_, Message> {
        let p = &self.pn;
        let mut names: Vec<String> = self.presets.iter().map(|(n, _)| n.clone()).collect();
        names.push(CUSTOM.into());
        let mut col = column![field("Database", pick_list(names, Some(p.preset.clone()), Message::PnPreset).width(Fill))].spacing(10);
        match self.preset(&p.preset) {
            Some(preset) => {
                col = col
                    .push(field("Record", pick_list(preset.records.clone(), Some(p.record.clone()), |r| Message::PnText(PnField::Record, r)).width(Fill)))
                    .push(field("Channel contains (blank = first)", text_input("", &p.channel).on_input(|v| Message::PnText(PnField::Channel, v))))
                    .push(caption(preset.note.as_str()));
            }
            None => {
                col = col
                    .push(field("Database (pn_dir)", text_input("bidmc", &p.pn_dir).on_input(|v| Message::PnText(PnField::Dir, v))))
                    .push(field("Record", text_input("bidmc01", &p.record).on_input(|v| Message::PnText(PnField::Record, v))))
                    .push(field("Channel contains", text_input("PLETH", &p.channel).on_input(|v| Message::PnText(PnField::Channel, v))))
                    .push(field("Signal", kind_toggle(p.kind, Message::PnKind)));
            }
        }
        col.push(field(
            "Accelerometer channels contain (optional)",
            text_input("e.g. acc", &p.accel).on_input(|v| Message::PnText(PnField::Accel, v)),
        ))
        .push(field("Start (s)", text_input("0", &p.start).on_input(|v| Message::PnText(PnField::Start, v))))
        .push(field(
            "Length to load (s)",
            row![
                slider(30.0..=600.0, p.length, Message::PnLength).step(30.0),
                text(format!("{:.0}", p.length)).size(13).width(36)
            ]
            .spacing(8)
            .align_y(Alignment::Center),
        ))
        .push(
            button(text("Load record"))
                .style(button::primary)
                .on_press_maybe((!self.busy.contains(&Job::Load)).then_some(Message::PnLoad)),
        )
        .into()
    }

    fn csv_form(&self) -> Element<'_, Message> {
        let c = &self.csv;
        let file = c
            .path
            .as_ref()
            .and_then(|p| p.file_name())
            .map_or_else(|| "No file chosen".to_string(), |n| n.to_string_lossy().into_owned());
        let mut col = column![
            field("Signal", kind_toggle(c.kind, Message::CsvKind)),
            row![
                button(text("Choose CSV…").size(13)).style(button::secondary).on_press_maybe((!self.busy.contains(&Job::Columns)).then_some(Message::CsvBrowse)),
                caption(file).wrapping(text::Wrapping::WordOrGlyph),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
        ]
        .spacing(10);
        if c.columns.is_empty() {
            return col.into();
        }
        col = col.push(field("Signal column", pick_list(c.columns.clone(), c.column.clone(), Message::CsvColumn).width(Fill)));
        let accel_candidates: Vec<&String> = c.columns.iter().filter(|x| Some(*x) != c.column.as_ref()).collect();
        if !accel_candidates.is_empty() {
            let boxes = Column::with_children(accel_candidates.into_iter().map(|name| {
                let on = c.accel.contains(name);
                let toggle = (on || c.accel.len() < 3).then(|| {
                    let name = name.clone();
                    move |v| Message::CsvAccel(name.clone(), v)
                });
                checkbox(on).label(name.as_str()).on_toggle_maybe(toggle).size(16).text_size(13).into()
            }))
            .spacing(4);
            col = col.push(field("Accelerometer column(s) (optional, up to 3)", boxes));
        }
        let others = c.other_columns();
        let mut timing = row![choice("Sampling rate", c.timing == Timing::Rate, Message::CsvTiming(Timing::Rate))].spacing(4);
        if !others.is_empty() {
            timing = timing.push(choice("Timestamp column", c.timing == Timing::Timestamp, Message::CsvTiming(Timing::Timestamp)));
        }
        col = col.push(field("Timing", timing));
        col = match c.timing {
            Timing::Rate => col.push(field("Sampling rate (Hz)", text_input("125", &c.fs).on_input(Message::CsvFs))),
            Timing::Timestamp => col.push(
                row![
                    field("Timestamp column", pick_list(others, c.time_col.clone(), Message::CsvTimeCol).width(Fill)),
                    field("Unit", pick_list(["s", "ms", "us"].map(String::from), Some(c.unit.clone()), Message::CsvUnit)),
                ]
                .spacing(6),
            ),
        };
        col.push(
            button(text("Load and audit"))
                .style(button::primary)
                .on_press_maybe((!self.busy.contains(&Job::Load)).then_some(Message::CsvLoad)),
        )
        .into()
    }

    fn threshold_form(&self) -> Element<'_, Message> {
        let mut col = column![expander("Detection thresholds", self.show_thresholds, Message::ToggleThresholds)].spacing(10);
        if !self.show_thresholds {
            return col.into();
        }
        let t = &self.thresholds;
        let hf = t.max_hf_ratio.unwrap_or_else(|| default_hf(self.kind()));
        let tuning = |label: &'static str, range: std::ops::RangeInclusive<f64>, step: f64, value: f64, f: ThField, fmt: fn(f64) -> String| {
            field(
                label,
                row![
                    slider(range, value, move |v| Message::Th(f, v)).step(step).on_release(Message::ThCommit),
                    text(fmt(value)).size(13).width(40),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            )
        };
        let two = |v: f64| format!("{v:.2}");
        let one = |v: f64| format!("{v:.1}");
        let whole = |v: f64| format!("{v:.0}");
        col = col
            .push(caption(
                "Defaults were tuned on synthetic data only. Tune them for your device \
                 (python -m sqa validate --tune), then load the JSON here.",
            ))
            .push(
                row![
                    button(text("Load JSON…").size(13)).style(button::secondary).on_press(Message::ThLoad),
                    button(text("Save JSON…").size(13)).style(button::secondary).on_press(Message::Export(ExportKind::Thresholds)),
                    button(text("Reset").size(13)).style(button::text).on_press(Message::ThReset),
                ]
                .spacing(6),
            )
            .push(caption(format!("Loaded from: {}", t.source)))
            .push(checkbox(t.use_beat_sqi).label("Beat-shape scoring (robust to arrhythmia)").on_toggle(Message::ThBeat).size(16).text_size(13))
            .push(tuning("Min. beat-to-template correlation", 0.3..=0.95, 0.05, t.min_beat_corr, ThField::BeatCorr, two))
            .push(tuning("Min. periodicity", 0.05..=0.9, 0.05, t.min_periodicity, ThField::Periodicity, two))
            .push(tuning("Large-amplitude z-score", 2.0..=10.0, 0.5, t.amp_z_high, ThField::AmpZ, one))
            .push(tuning("Max. high-frequency power ratio", 0.05..=0.9, 0.05, hf, ThField::HfRatio, two))
            .push(tuning("Flatline length (s)", 0.1..=2.0, 0.05, t.flat_min_s, ThField::Flat, two))
            .push(tuning("Baseline wander (× amplitude)", 0.2..=1.5, 0.1, t.wander_rel, ThField::Wander, one))
            .push(tuning("Shortest clean stretch to keep (s)", 2.0..=60.0, 1.0, t.min_clean_s, ThField::MinClean, whole))
            .push(field("Device 'no data' values (comma separated)", text_input("0", &t.sentinels).on_input(Message::ThSentinels)))
            .push(caption("A constant run at one of these levels is dropout, never clipping."));
        if let Err(e) = t.sentinel_values() {
            col = col.push(text(e).size(12).style(text::danger));
        }
        if self.recording.as_ref().is_some_and(|r| r.has_accel) {
            col = col
                .push(field(
                    "Accelerometer",
                    pick_list(["flag", "annotate"].map(String::from), Some(t.accel_mode.clone()), Message::ThAccelMode).width(Fill),
                ))
                .push(caption("flag = accelerometer activity counts as motion; annotate = report only"));
        }
        col.into()
    }

    fn single_view(&self) -> Element<'_, Message> {
        let (Some(rec), Some(audit)) = (&self.recording, &self.audit) else {
            return notice(self.hint.clone(), INFO);
        };
        let s = &audit.summary;
        let mut col = column![caption(format!("{} · {:.0} s · {} Hz", audit.label, s.duration_s, num(Some(rec.fs), 2)))].spacing(14);

        col = col.push(
            row![
                metric("Verdict".into(), format!("{} {}", verdict_icon(&s.verdict), s.verdict)),
                metric("Usable signal".into(), pct(s.usable_fraction, 1)),
                metric("Longest clean run".into(), format!("{} s", num(s.longest_clean_s.map(f64::round), 0))),
                metric("Clean stretches".into(), audit.clean.len().to_string()),
                metric("Artefact segments".into(), audit.artefact_segments().to_string()),
            ]
            .spacing(10),
        );

        let dt = &s.drift_trend;
        if dt.flagged {
            col = col.push(notice(
                format!(
                    "Slow sensor drift detected ({}): baseline moved {}× the typical amplitude and gain changed {} \
                     across the record. Detrend or normalise per window before comparing amplitudes across the recording.",
                    dt.reasons.join(" + "),
                    dt.baseline_shift_amplitudes.map_or("n/a".into(), |v| format!("{v:+.2}")),
                    signed_pct(dt.gain_change_frac),
                ),
                WARN,
            ));
        } else if !dt.evaluated {
            col = col.push(caption("Slow-drift trend not evaluated (not enough clean data)."));
        }
        if let Some(a) = s.accelerometer.as_ref().filter(|a| a.get("evaluated").and_then(Value::as_bool) == Some(true)) {
            let mut line = format!(
                "Accelerometer active {} of the record ({} mode)",
                pct(a.get("active_fraction").and_then(Value::as_f64), 1),
                self.thresholds.accel_mode
            );
            if let Some(v) = a.get("signal_motion_given_accel").and_then(Value::as_f64) {
                line += &format!(
                    " · of accelerometer-active time, {:.0}% also shows signal distortion (the rest: movement the sensor tolerated)",
                    v * 100.0
                );
            }
            col = col.push(caption(line));
        }

        let timeline = Timeline {
            spans: audit
                .segments
                .iter()
                .map(|g| Span { kind: g.kind.clone(), detail: display(&g.detail), start_s: g.start_s, end_s: g.end_s })
                .collect(),
            duration_s: s.duration_s,
        };
        col = col
            .push(text("Where the problems are").size(15))
            .push(canvas(timeline).width(Fill).height(190))
            .push(heading("Trace"))
            .push(self.trace_controls(audit))
            .push(canvas(self.trace_plot(audit)).width(Fill).height(330));

        col = col.push(expander("Why was a window flagged? (per-window features)", self.show_diagnostics, Message::ToggleDiagnostics));
        if self.show_diagnostics {
            col = col.push(self.diagnostics(audit));
        }
        if dt.evaluated {
            col = col.push(expander("Slow drift: baseline and gain over the record", self.show_drift, Message::ToggleDrift));
            if self.show_drift {
                col = col.push(self.drift_view(audit));
            }
        }

        col = col
            .push(heading("Segments"))
            .push(table(
                &["kind", "detail", "start_s", "end_s", "duration_s"],
                &[2, 4, 2, 2, 2],
                audit
                    .segments
                    .iter()
                    .map(|g| {
                        vec![
                            cell(g.kind.clone()),
                            cell(display(&g.detail)),
                            cell(num(Some(g.start_s), 2)),
                            cell(num(Some(g.end_s), 2)),
                            cell(num(Some(g.duration_s), 2)),
                        ]
                    })
                    .collect(),
                300.0,
            ))
            .push(heading("Clean stretches safe to analyse"))
            .push(table(
                &["start_s", "end_s", "duration_s"],
                &[1, 1, 1],
                audit
                    .clean
                    .iter()
                    .map(|c| vec![cell(num(Some(c.start_s), 2)), cell(num(Some(c.end_s), 2)), cell(num(Some(c.duration_s), 2))])
                    .collect(),
                260.0,
            ))
            .push(self.export_view(audit));

        if !audit.ground_truth.is_empty() {
            col = col.push(expander("Demo ground truth: what was injected vs. what was found", self.show_truth, Message::ToggleTruth));
            if self.show_truth {
                col = col
                    .push(table(
                        &["injected", "detail", "start_s", "end_s", "flagged as same kind", "excluded from usable"],
                        &[2, 4, 1, 1, 2, 2],
                        audit
                            .ground_truth
                            .iter()
                            .map(|g| {
                                vec![
                                    cell(g.injected.clone()),
                                    cell(display(&g.detail)),
                                    cell(num(Some(g.start_s), 1)),
                                    cell(num(Some(g.end_s), 1)),
                                    cell(pct(g.flagged_as_same_kind, 0)),
                                    cell(pct(g.excluded_from_usable, 0)),
                                ]
                            })
                            .collect(),
                        400.0,
                    ))
                    .push(caption("'Excluded' is the share of the injected span kept out of analysis."));
            }
        }
        col.into()
    }

    fn trace_controls(&self, audit: &Audit) -> Element<'_, Message> {
        let max_start = self.max_start(audit);
        let start: Element<'_, Message> = if max_start > 0.0 {
            field(
                "Start (s)",
                row![
                    slider(0.0..=max_start, self.trace.start.min(max_start), Message::TraceStart).step(1.0),
                    text(format!("{:.0}", self.trace.start)).size(13).width(44),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            )
        } else {
            caption("Showing full recording.").into()
        };
        let opts = window_options(audit.summary.duration_s);
        let window: Element<'_, Message> = if opts.len() == 1 {
            caption(format!("Window: {} s", opts[0])).into()
        } else {
            field("Window (s)", pick_list(opts, Some(self.trace.window), Message::TraceWindow))
        };
        row![
            container(start).width(Length::FillPortion(3)),
            container(window).width(Length::FillPortion(1)),
            container(checkbox(self.trace.baseline).label("Show baseline").on_toggle(Message::TraceBaseline).size(16).text_size(13))
                .width(Length::FillPortion(1)),
        ]
        .spacing(16)
        .align_y(Alignment::End)
        .into()
    }

    fn trace_plot(&self, audit: &Audit) -> Plot {
        let (start, end) = (self.trace.start, self.trace.start + f64::from(self.trace.window));
        let full = audit.summary.duration_s - 1e-6;
        let shades = audit
            .segments
            .iter()
            .filter(|g| g.end_s > start && g.start_s < end && !(g.kind == "drift" && g.duration_s >= full))
            .map(|g| (g.start_s, g.end_s, plots::kind_color(&g.kind)))
            .collect();
        let mut series = vec![];
        if let Some((_, trace)) = &self.trace.data {
            series.push(Series { name: "signal".into(), color: None, style: Style::Line, width: 1.2, x: trace.t.clone(), y: trace.x.clone() });
            if let Some(b) = &trace.baseline {
                series.push(Series { name: "baseline".into(), color: Some(plots::DRIFT), style: Style::Line, width: 2.0, x: b.t.clone(), y: b.y.clone() });
            }
        }
        Plot {
            x_label: "Time (s)".into(),
            x_range: Some((start, end)),
            series,
            shades,
            legend: KINDS.iter().map(|(_, name, c)| ((*name).to_string(), *c)).collect(),
            empty_message: "Loading trace…".into(),
            ..Plot::default()
        }
    }

    fn diagnostics(&self, audit: &Audit) -> Element<'_, Message> {
        let Some(w) = &audit.windows else {
            return caption("No windows scored (record too short or dominated by dropout).").into();
        };
        let lim = &audit.thresholds;
        let x_range = Some((0.0, audit.summary.duration_s));
        let plot = |title: &str, y: &Vec<Option<f64>>, lines: Vec<HLine>| {
            canvas(Plot {
                title: title.into(),
                x_range,
                series: vec![Series { name: String::new(), color: Some(plots::MOTION), style: Style::Line, width: 1.4, x: w.t.clone(), y: y.clone() }],
                hlines: lines,
                ..Plot::default()
            })
            .width(Fill)
            .height(160)
        };
        let dash = |v: Option<f64>| v.map(|y| HLine { y, dotted: false });
        column![
            plot("Beat-to-template correlation (distorted beats score low)", &w.beat_corr, dash(lim.beat_corr).into_iter().collect()),
            plot("Periodicity (autocorrelation peak)", &w.periodicity, dash(lim.periodicity).into_iter().collect()),
            plot(
                "Amplitude z-score",
                &w.amp_z,
                dash(lim.amp_z).into_iter().chain(lim.amp_z_low.map(|y| HLine { y, dotted: true })).collect()
            ),
            plot("High-frequency power ratio", &w.hf_ratio, dash(lim.hf_ratio).into_iter().collect()),
            caption("Time (s)"),
        ]
        .spacing(4)
        .into()
    }

    fn drift_view(&self, audit: &Audit) -> Element<'_, Message> {
        let Some(b) = &audit.bins else {
            return caption("No drift bins.").into();
        };
        let dt = &audit.summary.drift_trend;
        let plot = |title: &str, y: &Vec<Option<f64>>| {
            canvas(Plot {
                title: title.into(),
                x_range: Some((0.0, audit.summary.duration_s)),
                series: vec![Series { name: String::new(), color: Some(plots::DRIFT), style: Style::Markers, width: 1.0, x: b.t.clone(), y: y.clone() }],
                ..Plot::default()
            })
            .width(Fill)
            .height(180)
        };
        column![
            plot("Baseline (per-bin median)", &b.baseline),
            plot("Peak-to-peak amplitude", &b.amp),
            caption(format!(
                "Theil–Sen trend on clean bins only: baseline {} units/min (p={}), gain {} over the record (p={}).",
                dt.baseline_slope_per_min.map_or("n/a".into(), |v| format!("{}{}", if v >= 0.0 { "+" } else { "" }, general(Some(v), 3))),
                general(dt.p_baseline, 2),
                signed_pct(dt.gain_change_frac),
                general(dt.p_gain, 2),
            )),
        ]
        .spacing(6)
        .into()
    }

    fn export_view(&self, audit: &Audit) -> Element<'_, Message> {
        let epochs = match &self.epochs {
            Some((key, ok, total)) if key.0 == self.audit_gen => format!("{ok} of {total} epochs are usable."),
            _ => String::new(),
        };
        let exporting = self.busy.contains(&Job::Export);
        let export = |label: &'static str, kind: ExportKind| {
            button(text(label).size(13)).style(button::secondary).on_press_maybe((!exporting).then_some(Message::Export(kind)))
        };
        let masked: Element<'_, Message> = if audit.masked_export == "ok" {
            export("Signal with artefacts set to NaN (CSV)", ExportKind::Masked).into()
        } else {
            caption("Masked-signal CSV is skipped for very long records; use AuditResult.apply_mask in Python.").into()
        };
        column![
            heading("Export for downstream analysis"),
            row![
                field("Epoch length (s)", text_input("30", &self.epoch_length).on_input(Message::EpochLength).width(120)),
                field(
                    "Min. usable fraction per epoch",
                    row![
                        slider(0.5..=1.0, self.min_usable, Message::MinUsable).step(0.05).width(240),
                        text(format!("{:.2}", self.min_usable)).size(13),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center)
                ),
            ]
            .spacing(24),
            caption(epochs),
            row![
                export("Segments (CSV)", ExportKind::Segments),
                export("Clean stretches (CSV)", ExportKind::Clean),
                export("Usable epochs (CSV)", ExportKind::Epochs),
                export("Full report (JSON)", ExportKind::Report),
            ]
            .spacing(8),
            masked,
        ]
        .spacing(10)
        .into()
    }

    fn batch_view(&self) -> Element<'_, Message> {
        let b = &self.batch;
        let running = self.busy.contains(&Job::Batch);
        let mut col = column![
            text("Screen many recordings at once; the worst come first. Uses the thresholds from the sidebar.").size(14),
            row![
                choice("CSV files", b.source == BatchSource::Csv, Message::BatchSource(BatchSource::Csv)),
                choice("PhysioNet records", b.source == BatchSource::PhysioNet, Message::BatchSource(BatchSource::PhysioNet)),
            ]
            .spacing(4),
        ]
        .spacing(14);
        match b.source {
            BatchSource::Csv => {
                col = col
                    .push(field("Signal", kind_toggle(b.kind, Message::BatchKind)))
                    .push(
                        row![
                            button(text("Choose CSV files…").size(13)).style(button::secondary).on_press(Message::BatchPick),
                            caption(match b.files.len() {
                                0 => "No files chosen".to_string(),
                                1 => "1 file".to_string(),
                                n => format!("{n} files"),
                            }),
                        ]
                        .spacing(8)
                        .align_y(Alignment::Center),
                    )
                    .push(
                        row![
                            field("Sampling rate (Hz)", text_input("125", &b.fs).on_input(|v| Message::BatchText(BatchField::Fs, v))),
                            field("Signal column (blank = first numeric)", text_input("", &b.column).on_input(|v| Message::BatchText(BatchField::Column, v))),
                            field("Timestamp column (optional)", text_input("", &b.time_col).on_input(|v| Message::BatchText(BatchField::TimeCol, v))),
                            field("Timestamp unit", pick_list(["s", "ms", "us"].map(String::from), Some(b.unit.clone()), Message::BatchUnit).width(Fill)),
                        ]
                        .spacing(10),
                    )
                    .push(
                        button(text("Audit all"))
                            .style(button::primary)
                            .on_press_maybe((!running && !b.files.is_empty()).then_some(Message::BatchRun)),
                    );
            }
            BatchSource::PhysioNet => {
                let names: Vec<String> = self.presets.iter().map(|(n, _)| n.clone()).collect();
                col = col.push(field("Database", pick_list(names, b.preset.clone(), Message::BatchPreset).width(480)));
                if let Some(preset) = b.preset.as_deref().and_then(|p| self.preset(p)) {
                    let boxes = Row::with_children(preset.records.iter().map(|r| {
                        let name = r.clone();
                        container(
                            checkbox(b.records.contains(r))
                                .label(r.as_str())
                                .on_toggle(move |on| Message::BatchRecord(name.clone(), on))
                                .size(15)
                                .text_size(13),
                        )
                        .width(100)
                        .into()
                    }))
                    .spacing(6)
                    .wrap();
                    col = col.push(
                        column![
                            row![
                                text(format!("Records ({} selected)", b.records.len())).size(13),
                                button(text("All").size(12)).style(button::text).on_press(Message::BatchAllRecords(true)),
                                button(text("None").size(12)).style(button::text).on_press(Message::BatchAllRecords(false)),
                            ]
                            .spacing(6)
                            .align_y(Alignment::Center),
                            boxes,
                        ]
                        .spacing(6),
                    );
                }
                col = col
                    .push(field(
                        "Length per record (s)",
                        row![
                            slider(30.0..=600.0, b.length, Message::BatchLength).step(30.0).width(300),
                            text(format!("{:.0}", b.length)).size(13)
                        ]
                        .spacing(8)
                        .align_y(Alignment::Center),
                    ))
                    .push(
                        button(text("Download and audit"))
                            .style(button::primary)
                            .on_press_maybe((!running && !b.records.is_empty()).then_some(Message::BatchRun)),
                    );
            }
        }
        if running {
            col = col.push(notice("Auditing… PhysioNet records are downloaded one by one, so this can take a while.".into(), INFO));
        }
        if let Some(rows) = &b.rows {
            col = col.push(self.batch_results(rows));
        }
        col.into()
    }

    fn batch_results<'a>(&self, rows: &'a [BatchRow]) -> Element<'a, Message> {
        let count = |v: &str| rows.iter().filter(|r| r.verdict == v).count();
        let cards = Row::with_children(
            ["PASS", "REVIEW", "FAIL", "ERROR"]
                .into_iter()
                .map(|v| metric(format!("{} {v}", verdict_icon(v)), count(v).to_string())),
        )
        .spacing(10);
        let bar = |v: Option<f64>| -> Element<'a, Message> {
            match v {
                Some(f) if f.is_finite() => row![
                    progress_bar(0.0..=100.0, (f * 100.0) as f32).length(Fill).girth(8),
                    text(format!("{:.0}", f * 100.0)).size(12).width(28)
                ]
                .spacing(6)
                .align_y(Alignment::Center)
                .into(),
                _ => cell(String::new()),
            }
        };
        let frac = |v: Option<f64>| cell(num(v, 3));
        let body: Vec<Vec<Element<'a, Message>>> = rows
            .iter()
            .map(|r| {
                vec![
                    cell(r.name.clone()),
                    cell(format!("{} {}", verdict_icon(&r.verdict), r.verdict)),
                    cell(num(r.duration_s, 1)),
                    cell(num(r.fs, 1)),
                    bar(r.usable_fraction),
                    bar(r.analysable_fraction),
                    cell(num(r.longest_clean_s, 1)),
                    frac(r.dropout),
                    frac(r.clipping),
                    frac(r.motion),
                    frac(r.drift),
                    cell(r.slow_drift.as_ref().map(display).unwrap_or_default()),
                    cell(r.error.clone().unwrap_or_default()),
                ]
            })
            .collect();
        let chart = StackedBars {
            bars: rows
                .iter()
                .filter(|r| r.verdict != "ERROR")
                .map(|r| {
                    let f = |v: Option<f64>| v.filter(|v| v.is_finite()).unwrap_or(0.0);
                    (r.name.clone(), [f(r.dropout), f(r.clipping), f(r.motion), f(r.drift)])
                })
                .collect(),
        };
        column![
            cards,
            table(
                &["name", "status", "duration_s", "fs", "usable %", "analysable %", "longest clean", "dropout", "clipping", "motion", "drift", "slow drift", "error"],
                &[3, 2, 2, 1, 3, 3, 2, 2, 2, 2, 2, 2, 3],
                body,
                420.0,
            ),
            canvas(chart).width(Fill).height(320),
            button(text("Export summary (CSV)").size(13))
                .style(button::secondary)
                .on_press_maybe((!self.busy.contains(&Job::Export)).then_some(Message::Export(ExportKind::Batch))),
        ]
        .spacing(14)
        .into()
    }

    fn theme(&self) -> Option<Theme> {
        match self.theme {
            ThemeChoice::System => Some(win11::theme(win11::system_is_dark())),
            ThemeChoice::Light => Some(win11::theme(false)),
            ThemeChoice::Dark => Some(win11::theme(true)),
        }
    }
}

fn main() -> iced::Result {
    iced::application(App::new, App::update, App::view)
        .title("Signal quality auditor")
        .theme(App::theme)
        .default_font(win11::FONT)
        .window_size((1440.0, 920.0))
        .run()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> App {
        App::new().0
    }

    #[test]
    fn synthetic_form_validates_counts_and_seed() {
        let mut form = SynthForm::default();
        let args = form.args().unwrap();
        assert_eq!(args["n_motion"], 4);
        assert_eq!(args["kind"], "ecg");
        form.counts[1] = "9".into();
        assert_eq!(form.args().unwrap_err(), "Clips must be 0-8");
        form.counts[1] = "1".into();
        form.seed = "x".into();
        assert!(form.args().is_err());
    }

    #[test]
    fn csv_form_needs_file_column_and_timing() {
        let mut form = CsvForm::default();
        assert!(form.args().is_err());
        form.path = Some(PathBuf::from("rec.csv"));
        form.columns = vec!["t".into(), "ppg".into(), "ax".into()];
        form.column = Some("ppg".into());
        form.accel = vec!["ax".into()];
        assert_eq!(form.args().unwrap()["fs"], 125.0);
        assert_eq!(form.other_columns(), vec!["t".to_string()]);
        form.timing = Timing::Timestamp;
        assert!(form.args().is_err());
        form.time_col = Some("t".into());
        let args = form.args().unwrap();
        assert_eq!(args["time_col"], "t");
        assert_eq!(args["accel_cols"], json!(["ax"]));
    }

    #[test]
    fn source_switch_clears_the_recording_with_a_hint() {
        let mut app = app();
        let old_gen = app.load_gen;
        app.busy.insert(Job::Load);
        let _ = app.update(Message::Source(Source::PhysioNet));
        assert!(app.recording.is_none());
        assert!(app.hint.contains("Load record"));
        assert!(app.load_gen > old_gen);
        assert!(!app.busy.contains(&Job::Load));
    }

    #[test]
    fn stale_load_results_are_ignored() {
        let mut app = app();
        app.load_gen = 3;
        app.busy.insert(Job::Load);
        let _ = app.update(Message::Loaded(2, Err("old".into())));
        assert!(app.busy.contains(&Job::Load));
        let _ = app.update(Message::Loaded(3, Err("boom".into())));
        assert!(!app.busy.contains(&Job::Load));
        assert!(app.hint.contains("boom"));
    }

    #[test]
    fn batch_requests_are_validated() {
        let mut app = app();
        app.thresholds = Thresholds::from_config(json!({"sentinel_values": [0.0]}).as_object().cloned().unwrap(), "t");
        assert!(app.batch_request().unwrap_err().contains("CSV"));
        app.batch.files = vec![PathBuf::from("a.csv")];
        let (op, args) = app.batch_request().unwrap();
        assert_eq!(op, "batch_csv");
        assert_eq!(args["paths"], json!(["a.csv"]));
        app.batch.fs = "NaN".into();
        assert!(app.batch_request().is_err());
        app.batch.time_col = "t".into();
        let (op, args) = app.batch_request().unwrap();
        assert_eq!(op, "batch_csv");
        assert!(args["fs"].is_null());
        app.batch.fs = "125".into();
        app.batch.time_col.clear();
        app.batch.source = BatchSource::PhysioNet;
        assert!(app.batch_request().is_err());
        app.presets = vec![(
            "DB".into(),
            Preset { pn_dir: "db".into(), kind: "ppg".into(), records: (1..=7).map(|i| format!("r{i}")).collect(), channel: None, note: String::new() },
        )];
        let _ = app.update(Message::BatchPreset("DB".into()));
        assert_eq!(app.batch.records.len(), 5);
        let _ = app.update(Message::BatchAllRecords(true));
        assert_eq!(app.batch.records.len(), 7);
        assert_eq!(app.batch_request().unwrap().0, "batch_physionet");
    }

    #[test]
    fn export_kinds_have_distinct_files() {
        let kinds = [
            ExportKind::Thresholds,
            ExportKind::Segments,
            ExportKind::Clean,
            ExportKind::Epochs,
            ExportKind::Report,
            ExportKind::Masked,
            ExportKind::Batch,
        ];
        let files: HashSet<_> = kinds.iter().map(|k| k.file().1).collect();
        assert_eq!(files.len(), kinds.len());
    }
}
