//! Canvas charts that replace the Plotly figures of the old Streamlit app:
//! the artefact timeline, line/scatter plots (trace, per-window features,
//! drift) and the stacked artefact bars of the batch view.

use iced::alignment::{Horizontal, Vertical};
use iced::widget::canvas::{self, Event, Frame, Geometry, LineDash, Path, Stroke, Text};
use iced::{Color, Point, Rectangle, Renderer, Size, Theme, mouse};

/// Okabe-Ito colour-blind-safe palette, one colour per artefact family.
pub const KINDS: [(&str, &str, Color); 4] = [
    ("dropout", "Dropout", rgb(0x7F, 0x7F, 0x7F)),
    ("clipping", "Clipping", rgb(0xE6, 0x9F, 0x00)),
    ("motion", "Motion / noise", rgb(0xD5, 0x5E, 0x00)),
    ("drift", "Drift", rgb(0x00, 0x72, 0xB2)),
];

pub const MOTION: Color = KINDS[2].2;
pub const DRIFT: Color = KINDS[3].2;

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgb(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0)
}

pub fn kind_color(kind: &str) -> Color {
    KINDS
        .iter()
        .find(|(k, _, _)| *k == kind)
        .map_or(Color::from_rgb(0.5, 0.5, 0.5), |(_, _, c)| *c)
}

fn fg(theme: &Theme) -> Color {
    theme.palette().text
}

fn faded(color: Color, alpha: f32) -> Color {
    Color { a: alpha, ..color }
}

fn label(frame: &mut Frame, content: impl Into<String>, at: Point, size: f32, color: Color, h: Horizontal, v: Vertical) {
    frame.fill_text(Text {
        content: content.into(),
        position: at,
        color,
        size: size.into(),
        align_x: h.into(),
        align_y: v,
        ..Text::default()
    });
}

fn line(frame: &mut Frame, a: Point, b: Point, color: Color, width: f32) {
    frame.stroke(&Path::line(a, b), Stroke::default().with_color(color).with_width(width));
}

fn dashed(frame: &mut Frame, a: Point, b: Point, color: Color, pattern: &'static [f32]) {
    frame.stroke(
        &Path::line(a, b),
        Stroke {
            line_dash: LineDash { segments: pattern, offset: 0 },
            ..Stroke::default().with_color(color).with_width(1.2)
        },
    );
}

fn empty(frame: &mut Frame, theme: &Theme, size: Size, message: &str) {
    label(
        frame,
        message,
        Point::new(size.width / 2.0, size.height / 2.0),
        14.0,
        faded(fg(theme), 0.6),
        Horizontal::Center,
        Vertical::Center,
    );
}

/// Tick positions at a "nice" step (1, 2 or 5 x 10^k), about `target` of them.
pub fn ticks(lo: f64, hi: f64, target: usize) -> Vec<f64> {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return vec![];
    }
    let raw = (hi - lo) / target.max(1) as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * mag)
        .find(|s| *s >= raw)
        .unwrap_or(10.0 * mag);
    let mut v = (lo / step).ceil() * step;
    let mut out = vec![];
    while v <= hi + step * 1e-9 {
        out.push(if v.abs() < step * 1e-9 { 0.0 } else { v });
        v += step;
    }
    out
}

pub fn tick_label(v: f64) -> String {
    let a = v.abs();
    if a != 0.0 && !(1e-3..1e5).contains(&a) {
        format!("{v:.1e}")
    } else if (v - v.round()).abs() < 1e-9 {
        format!("{v:.0}")
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Redraw on mouse movement so hover read-outs follow the cursor.
fn hover_update<Message>(was_over: &mut bool, event: &Event, bounds: Rectangle, cursor: mouse::Cursor) -> Option<canvas::Action<Message>> {
    if let Event::Mouse(mouse::Event::CursorMoved { .. } | mouse::Event::CursorLeft) = event {
        let over = cursor.is_over(bounds);
        if over || *was_over {
            *was_over = over;
            return Some(canvas::Action::request_redraw());
        }
    }
    None
}

fn tooltip(frame: &mut Frame, theme: &Theme, at: Point, text: &str, bounds: Size) {
    let width = 7.0 * text.chars().count() as f32 + 16.0;
    let x = (at.x + 12.0).min(bounds.width - width - 2.0).max(2.0);
    let y = (at.y - 30.0).max(2.0);
    let palette = theme.extended_palette();
    frame.fill(&Path::rectangle(Point::new(x, y), Size::new(width, 22.0)), palette.background.strong.color);
    label(frame, text, Point::new(x + 8.0, y + 11.0), 12.0, fg(theme), Horizontal::Left, Vertical::Center);
}

// --- Timeline -------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Span {
    pub kind: String,
    pub detail: String,
    pub start_s: f64,
    pub end_s: f64,
}

/// "Where the problems are": one row per artefact family over the record.
#[derive(Debug, Clone, Default)]
pub struct Timeline {
    pub spans: Vec<Span>,
    pub duration_s: f64,
}

const TIMELINE_LABEL_W: f32 = 110.0;

impl Timeline {
    fn area(size: Size) -> Rectangle {
        Rectangle::new(
            Point::new(TIMELINE_LABEL_W, 6.0),
            Size::new((size.width - TIMELINE_LABEL_W - 16.0).max(10.0), (size.height - 32.0).max(10.0)),
        )
    }

    fn full_length(&self, s: &Span) -> bool {
        s.kind == "drift" && s.end_s - s.start_s >= self.duration_s - 1e-6
    }
}

impl<Message> canvas::Program<Message> for Timeline {
    type State = bool;

    fn update(&self, state: &mut bool, event: &Event, bounds: Rectangle, cursor: mouse::Cursor) -> Option<canvas::Action<Message>> {
        hover_update(state, event, bounds, cursor)
    }

    fn draw(&self, _state: &bool, renderer: &Renderer, theme: &Theme, bounds: Rectangle, cursor: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text = fg(theme);
        if !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            empty(&mut frame, theme, bounds.size(), "No recording");
            return vec![frame.into_geometry()];
        }
        let area = Self::area(bounds.size());
        let row_h = area.height / KINDS.len() as f32;
        let x_of = |t: f64| area.x + (t / self.duration_s).clamp(0.0, 1.0) as f32 * area.width;
        for (i, (key, name, color)) in KINDS.iter().enumerate() {
            let y = area.y + i as f32 * row_h;
            if i % 2 == 0 {
                frame.fill(&Path::rectangle(Point::new(area.x, y), Size::new(area.width, row_h)), faded(text, 0.04));
            }
            label(&mut frame, *name, Point::new(area.x - 8.0, y + row_h / 2.0), 12.0, text, Horizontal::Right, Vertical::Center);
            for s in self.spans.iter().filter(|s| s.kind == *key) {
                let (top, bottom, alpha) = if self.full_length(s) { (0.38, 0.5, 0.55) } else { (0.1, 0.9, 0.95) };
                let (x0, x1) = (x_of(s.start_s), x_of(s.end_s));
                frame.fill(
                    &Path::rectangle(Point::new(x0, y + top * row_h), Size::new((x1 - x0).max(1.5), (bottom - top) * row_h)),
                    faded(*color, alpha),
                );
            }
        }
        let base = area.y + area.height;
        line(&mut frame, Point::new(area.x, base), Point::new(area.x + area.width, base), faded(text, 0.5), 1.0);
        for t in ticks(0.0, self.duration_s, 8) {
            let x = x_of(t);
            line(&mut frame, Point::new(x, base), Point::new(x, base + 4.0), faded(text, 0.5), 1.0);
            label(&mut frame, tick_label(t), Point::new(x, base + 6.0), 11.0, text, Horizontal::Center, Vertical::Top);
        }
        label(&mut frame, "s", Point::new(area.x + area.width + 4.0, base + 6.0), 11.0, faded(text, 0.7), Horizontal::Left, Vertical::Top);

        if let Some(p) = cursor.position_in(bounds)
            && area.contains(p) {
                let row = (((p.y - area.y) / row_h) as usize).min(KINDS.len() - 1);
                let t = (p.x - area.x) as f64 / area.width as f64 * self.duration_s;
                let pad = self.duration_s * 2.0 / area.width as f64;
                if let Some(s) = self
                    .spans
                    .iter()
                    .filter(|s| s.kind == KINDS[row].0 && s.start_s - pad <= t && t <= s.end_s + pad)
                    .min_by(|a, b| (a.end_s - a.start_s).total_cmp(&(b.end_s - b.start_s)))
                {
                    tooltip(&mut frame, theme, p, &format!("{}: {}  {:.1}-{:.1} s", s.kind, s.detail, s.start_s, s.end_s), bounds.size());
                }
            }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(&self, _state: &bool, bounds: Rectangle, cursor: mouse::Cursor) -> mouse::Interaction {
        if cursor.is_over(bounds) { mouse::Interaction::Crosshair } else { mouse::Interaction::default() }
    }
}

// --- Line / scatter plot ---------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    Line,
    Markers,
}

#[derive(Debug, Clone)]
pub struct Series {
    pub name: String,
    pub color: Option<Color>,
    pub style: Style,
    pub width: f32,
    pub x: Vec<f64>,
    pub y: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Copy)]
pub struct HLine {
    pub y: f64,
    pub dotted: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Plot {
    pub title: String,
    pub x_label: String,
    pub x_range: Option<(f64, f64)>,
    pub series: Vec<Series>,
    pub hlines: Vec<HLine>,
    /// Shaded x-intervals drawn under the data (artefacts on the trace).
    pub shades: Vec<(f64, f64, Color)>,
    /// Extra legend entries (colour squares), e.g. the artefact families.
    pub legend: Vec<(String, Color)>,
    pub empty_message: String,
}

impl Plot {
    fn y_range(&self) -> Option<(f64, f64)> {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for v in self.series.iter().flat_map(|s| s.y.iter().flatten()).chain(self.hlines.iter().map(|h| &h.y)) {
            if v.is_finite() {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        if !lo.is_finite() {
            return None;
        }
        let pad = if hi > lo { (hi - lo) * 0.06 } else { lo.abs().max(1.0) * 0.1 };
        Some((lo - pad, hi + pad))
    }

    fn x_bounds(&self) -> Option<(f64, f64)> {
        if let Some(r) = self.x_range {
            return (r.0.is_finite() && r.1.is_finite() && r.1 > r.0).then_some(r);
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for v in self.series.iter().flat_map(|s| s.x.iter()) {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
        (hi > lo).then_some((lo, hi))
    }
}

impl<Message> canvas::Program<Message> for Plot {
    type State = bool;

    fn update(&self, state: &mut bool, event: &Event, bounds: Rectangle, cursor: mouse::Cursor) -> Option<canvas::Action<Message>> {
        hover_update(state, event, bounds, cursor)
    }

    fn draw(&self, _state: &bool, renderer: &Renderer, theme: &Theme, bounds: Rectangle, cursor: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text = fg(theme);
        let top = if self.title.is_empty() && self.legend.is_empty() && self.series.len() < 2 { 8.0 } else { 26.0 };
        let bottom = if self.x_label.is_empty() { 24.0 } else { 40.0 };
        let area = Rectangle::new(
            Point::new(62.0, top),
            Size::new((bounds.width - 76.0).max(10.0), (bounds.height - top - bottom).max(10.0)),
        );
        if !self.title.is_empty() {
            label(&mut frame, &self.title, Point::new(area.x, 4.0), 13.0, text, Horizontal::Left, Vertical::Top);
        }
        let (Some((x0, x1)), Some((y0, y1))) = (self.x_bounds(), self.y_range()) else {
            empty(&mut frame, theme, bounds.size(), if self.empty_message.is_empty() { "No data" } else { &self.empty_message });
            return vec![frame.into_geometry()];
        };
        let sx = |x: f64| area.x + ((x - x0) / (x1 - x0)) as f32 * area.width;
        let sy = |y: f64| area.y + (1.0 - ((y - y0) / (y1 - y0)) as f32) * area.height;

        for (a, b, color) in &self.shades {
            let (a, b) = (a.max(x0), b.min(x1));
            if b > a {
                frame.fill(&Path::rectangle(Point::new(sx(a), area.y), Size::new((sx(b) - sx(a)).max(1.0), area.height)), faded(*color, 0.28));
            }
        }
        let grid = faded(text, 0.1);
        for t in ticks(x0, x1, 8) {
            let x = sx(t);
            line(&mut frame, Point::new(x, area.y), Point::new(x, area.y + area.height), grid, 1.0);
            label(&mut frame, tick_label(t), Point::new(x, area.y + area.height + 5.0), 11.0, text, Horizontal::Center, Vertical::Top);
        }
        for t in ticks(y0, y1, 4) {
            let y = sy(t);
            line(&mut frame, Point::new(area.x, y), Point::new(area.x + area.width, y), grid, 1.0);
            label(&mut frame, tick_label(t), Point::new(area.x - 6.0, y), 11.0, text, Horizontal::Right, Vertical::Center);
        }
        frame.stroke(
            &Path::rectangle(area.position(), area.size()),
            Stroke::default().with_color(faded(text, 0.35)).with_width(1.0),
        );
        if !self.x_label.is_empty() {
            label(&mut frame, &self.x_label, Point::new(area.x + area.width / 2.0, bounds.height - 4.0), 12.0, text, Horizontal::Center, Vertical::Bottom);
        }

        let default_color = faded(text, 0.75);
        for s in &self.series {
            let color = s.color.unwrap_or(default_color);
            match s.style {
                Style::Markers => {
                    for (x, y) in s.x.iter().zip(&s.y) {
                        if let Some(y) = y.filter(|y| y.is_finite())
                            && (x0..=x1).contains(x) {
                                frame.fill(&Path::circle(Point::new(sx(*x), sy(y)), 2.2), color);
                            }
                    }
                }
                Style::Line => {
                    // NaN/None breaks the line (masked or missing samples).
                    let path = Path::new(|b| {
                        let mut pen_down = false;
                        for (x, y) in s.x.iter().zip(&s.y) {
                            match y.filter(|y| y.is_finite()) {
                                Some(y) => {
                                    let p = Point::new(sx(*x), sy(y));
                                    if pen_down { b.line_to(p) } else { b.move_to(p) }
                                    pen_down = true;
                                }
                                None => pen_down = false,
                            }
                        }
                    });
                    frame.with_clip(area, |f| {
                        f.translate(iced::Vector::new(-area.x, -area.y));
                        f.stroke(&path, Stroke::default().with_color(color).with_width(s.width));
                    });
                }
            }
        }
        for h in &self.hlines {
            if (y0..=y1).contains(&h.y) {
                let y = sy(h.y);
                let pattern: &'static [f32] = if h.dotted { &[2.0, 3.0] } else { &[6.0, 4.0] };
                dashed(&mut frame, Point::new(area.x, y), Point::new(area.x + area.width, y), faded(text, 0.7), pattern);
            }
        }

        // Legend: named series first, then the extra colour squares.
        let mut x = area.x + area.width;
        let entries: Vec<(&str, Color)> = self
            .series
            .iter()
            .filter(|_| self.series.len() > 1 || !self.legend.is_empty())
            .map(|s| (s.name.as_str(), s.color.unwrap_or(default_color)))
            .chain(self.legend.iter().map(|(n, c)| (n.as_str(), *c)))
            .collect();
        for (name, color) in entries.iter().rev() {
            let w = 7.0 * name.chars().count() as f32 + 20.0;
            x -= w;
            frame.fill(&Path::rectangle(Point::new(x, 7.0), Size::new(10.0, 10.0)), *color);
            label(&mut frame, *name, Point::new(x + 14.0, 12.0), 11.0, text, Horizontal::Left, Vertical::Center);
        }

        if let Some(p) = cursor.position_in(bounds)
            && area.contains(p) {
                let xv = x0 + (p.x - area.x) as f64 / area.width as f64 * (x1 - x0);
                let yv = y0 + (1.0 - (p.y - area.y) as f64 / area.height as f64) * (y1 - y0);
                line(&mut frame, Point::new(p.x, area.y), Point::new(p.x, area.y + area.height), faded(text, 0.3), 1.0);
                tooltip(&mut frame, theme, p, &format!("t = {}  y = {}", tick_label((xv * 100.0).round() / 100.0), tick_label(round_sig(yv, 4))), bounds.size());
            }
        vec![frame.into_geometry()]
    }
}

fn round_sig(v: f64, digits: i32) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    let mag = 10f64.powi(digits - 1 - v.abs().log10().floor() as i32);
    (v * mag).round() / mag
}

// --- Stacked bars (batch) ------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct StackedBars {
    /// (record name, [dropout, clipping, motion, drift] as fractions of the record)
    pub bars: Vec<(String, [f64; 4])>,
}

impl<Message> canvas::Program<Message> for StackedBars {
    type State = bool;

    fn update(&self, state: &mut bool, event: &Event, bounds: Rectangle, cursor: mouse::Cursor) -> Option<canvas::Action<Message>> {
        hover_update(state, event, bounds, cursor)
    }

    fn draw(&self, _state: &bool, renderer: &Renderer, theme: &Theme, bounds: Rectangle, cursor: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text = fg(theme);
        if self.bars.is_empty() {
            empty(&mut frame, theme, bounds.size(), "No successful audits to chart");
            return vec![frame.into_geometry()];
        }
        let area = Rectangle::new(Point::new(56.0, 28.0), Size::new((bounds.width - 70.0).max(10.0), (bounds.height - 90.0).max(10.0)));
        let top = self.bars.iter().map(|(_, v)| v.iter().sum::<f64>() * 100.0).fold(0.0, f64::max).max(1.0) * 1.05;
        let sy = |v: f64| area.y + area.height * (1.0 - (v / top) as f32);
        for t in ticks(0.0, top, 5) {
            let y = sy(t);
            line(&mut frame, Point::new(area.x, y), Point::new(area.x + area.width, y), faded(text, 0.1), 1.0);
            label(&mut frame, tick_label(t), Point::new(area.x - 6.0, y), 11.0, text, Horizontal::Right, Vertical::Center);
        }
        label(&mut frame, "% of record", Point::new(4.0, 6.0), 12.0, text, Horizontal::Left, Vertical::Top);
        let slot = area.width / self.bars.len() as f32;
        let bar_w = (slot * 0.7).min(60.0);
        let every = ((self.bars.len() as f32 * 60.0 / area.width).ceil() as usize).max(1);
        let mut hovered = None;
        for (i, (name, parts)) in self.bars.iter().enumerate() {
            let x = area.x + slot * i as f32 + (slot - bar_w) / 2.0;
            let mut acc = 0.0;
            for (k, part) in parts.iter().enumerate() {
                let v = part * 100.0;
                if v > 0.0 {
                    let (ya, yb) = (sy(acc + v), sy(acc));
                    frame.fill(&Path::rectangle(Point::new(x, ya), Size::new(bar_w, (yb - ya).max(0.5))), KINDS[k].2);
                }
                acc += v;
            }
            if i % every == 0 {
                let shown: String = if name.chars().count() > 10 { name.chars().take(9).chain(['…']).collect() } else { name.clone() };
                label(&mut frame, shown, Point::new(x + bar_w / 2.0, area.y + area.height + 6.0), 11.0, text, Horizontal::Center, Vertical::Top);
            }
            if let Some(p) = cursor.position_in(bounds)
                && p.x >= area.x + slot * i as f32 && p.x < area.x + slot * (i + 1) as f32 && area.contains(p) {
                    hovered = Some((p, i));
                }
        }
        line(&mut frame, Point::new(area.x, area.y + area.height), Point::new(area.x + area.width, area.y + area.height), faded(text, 0.5), 1.0);
        let mut x = area.x + area.width;
        for (_, name, color) in KINDS.iter().rev() {
            x -= 7.0 * name.chars().count() as f32 + 22.0;
            frame.fill(&Path::rectangle(Point::new(x, 6.0), Size::new(10.0, 10.0)), *color);
            label(&mut frame, *name, Point::new(x + 14.0, 11.0), 11.0, text, Horizontal::Left, Vertical::Center);
        }
        if let Some((p, i)) = hovered {
            let (name, v) = &self.bars[i];
            let s = format!(
                "{name}: dropout {:.1}%, clipping {:.1}%, motion {:.1}%, drift {:.1}%",
                v[0] * 100.0, v[1] * 100.0, v[2] * 100.0, v[3] * 100.0
            );
            tooltip(&mut frame, theme, p, &s, bounds.size());
        }
        vec![frame.into_geometry()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_nice_and_cover_the_range() {
        assert_eq!(ticks(0.0, 240.0, 8), vec![0.0, 50.0, 100.0, 150.0, 200.0]);
        assert_eq!(ticks(0.2, 0.9, 4), vec![0.2, 0.4, 0.6000000000000001, 0.8]);
        assert!(ticks(1.0, 1.0, 5).is_empty());
        assert!(ticks(f64::NAN, 1.0, 5).is_empty());
    }

    #[test]
    fn tick_labels_are_compact() {
        assert_eq!(tick_label(150.0), "150");
        assert_eq!(tick_label(0.25), "0.25");
        assert_eq!(tick_label(0.6000000000000001), "0.6");
        assert_eq!(tick_label(2.0e6), "2.0e6");
        assert_eq!(round_sig(0.123456, 3), 0.123);
    }

    #[test]
    fn plot_ranges_ignore_gaps_and_include_thresholds() {
        let plot = Plot {
            series: vec![Series {
                name: "s".into(),
                color: None,
                style: Style::Line,
                width: 1.0,
                x: vec![0.0, 1.0, 2.0],
                y: vec![Some(1.0), None, Some(f64::NAN)],
            }],
            hlines: vec![HLine { y: 3.0, dotted: false }],
            ..Plot::default()
        };
        let (lo, hi) = plot.y_range().unwrap();
        assert!(lo < 1.0 && hi > 3.0);
        assert_eq!(plot.x_bounds(), Some((0.0, 2.0)));
    }

    #[test]
    fn kind_colors_match_the_palette() {
        assert_eq!(kind_color("drift"), DRIFT);
        assert_eq!(kind_color("unknown"), Color::from_rgb(0.5, 0.5, 0.5));
    }
}
