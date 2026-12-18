"""Diagnostic figures (matplotlib). Palette: blue sequential, blue<->red diverging with a grey midpoint."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .geometry import PlateFormat, row_letters
from .io import canonical_role

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#c9c9c9"
STATUS_COL = {"pass": "#006c10", "warn": "#9a6a00", "fail": "#dc3c3d", "info": INK2, "skip": INK2}

SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_bluered", ["#1757ac", "#84b9f3", "#efefef", "#f59a9b", "#c42f30"])
ROLE_COL = {"sample": GREY, "neg": BLUE, "pos": ORANGE, "blank": AQUA, "standard": "#6a4ce2", "buffer": "#f4f4f4", "control": "#8c6bb1"}

_RC_PARAMS = {
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.titlecolor": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
}


def _matrix(d: pd.DataFrame, col: str, fmt: PlateFormat) -> np.ndarray:
    m = np.full((fmt.n_rows, fmt.n_cols), np.nan)
    m[d["row"].to_numpy(), d["col"].to_numpy()] = d[col].to_numpy()
    return m


def _plate_axes(ax, fmt: PlateFormat):
    ax.set_xticks(np.arange(0, fmt.n_cols, 1 if fmt.n_cols <= 12 else 2))
    ax.set_xticklabels([str(i + 1) for i in range(0, fmt.n_cols, 1 if fmt.n_cols <= 12 else 2)], fontsize=7)
    ax.set_yticks(np.arange(fmt.n_rows))
    ax.set_yticklabels([row_letters(i) for i in range(fmt.n_rows)], fontsize=7)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # hairline around the outer ring so the edge wells are visible at a glance
    ax.add_patch(Rectangle((-0.5, -0.5), fmt.n_cols, fmt.n_rows, fill=False, ec="#8a8a8a", lw=0.8))
    ax.add_patch(Rectangle((0.5, 0.5), fmt.n_cols - 2, fmt.n_rows - 2, fill=False, ec="#8a8a8a", lw=0.5, ls=(0, (3, 3))))


def heatmap(ax, d: pd.DataFrame, col: str, fmt: PlateFormat, title: str, diverging: bool = False,
            label: str = "", pct: bool = False):
    m = _matrix(d, col, fmt)
    if pct:
        m = 100.0 * np.expm1(m)
    if diverging:
        finite_abs = np.abs(m[np.isfinite(m)])
        lim = float(np.percentile(finite_abs, 98)) if finite_abs.size else 1.0
        if lim <= 0:
            lim = 1.0
        im = ax.imshow(m, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
    else:
        im = ax.imshow(m, cmap=SEQ)
    _plate_axes(ax, fmt)
    ax.set_title(title, loc="left", fontsize=10, pad=14)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=0)
    if label:
        cb.set_label(label, fontsize=7)


def layout_map(ax, d: pd.DataFrame, fmt: PlateFormat, title: str = "Layout"):
    """Wells coloured by role (neg/pos/sample/blank); samples are grey so the controls stand out."""
    if "role" in d.columns:
        roles = canonical_role(d["role"])
    else:
        roles = pd.Series("sample", index=d.index)
    order = ["sample", "neg", "pos", "blank", "standard", "buffer", "control"]
    codes = roles.map({r: i for i, r in enumerate(order)}).fillna(0).astype(int)
    m = np.full((fmt.n_rows, fmt.n_cols), np.nan)
    m[d["row"].to_numpy(), d["col"].to_numpy()] = codes.to_numpy()
    ax.imshow(m, cmap=ListedColormap([ROLE_COL[r] for r in order]), vmin=-0.5, vmax=len(order) - 0.5)
    _plate_axes(ax, fmt)
    ax.set_title(title, loc="left", fontsize=10, pad=14)
    present = [r for r in order if r in set(roles)]
    handles = [Rectangle((0, 0), 1, 1, fc=ROLE_COL[r], ec="#8a8a8a", lw=0.4) for r in present]
    ax.legend(handles, present, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(present),
              frameon=False, fontsize=7, handlelength=1, columnspacing=1)


def _profile(ax, used: pd.DataFrame, by: str, title: str, pct: bool, xticklabels=None):
    vals = 100.0 * np.expm1(used["resid"]) if pct else used["resid"]
    g = vals.groupby(used[by])
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    x = med.index.to_numpy()
    ax.axhline(0, color="#c2c2c2", lw=0.8)
    ax.fill_between(x, q1, q3, color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, med, color=BLUE, lw=2, marker="o", ms=4, mfc=BLUE, mec=SURFACE, mew=1)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel("% vs condition median" if pct else "residual", fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if xticklabels is not None:
        ax.set_xticks(x)
        ax.set_xticklabels(xticklabels(x), fontsize=7)


def diagnostic_figure(report, path: str | None = None):
    """Six-panel diagnostic figure for one PlateReport."""
    with plt.rc_context(_RC_PARAMS):
        d, fmt = report.data, report.fmt
        used, meta = report.context["used"], report.context["meta"]
        pct = meta["ratio"]
        fig = Figure(figsize=(13, 8.2))
        FigureCanvasAgg(fig)
        gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.28, left=0.06, right=0.97, top=0.84, bottom=0.07)
        ax = fig.add_subplot(gs[0, 0]); heatmap(ax, d, "value", fmt, "Raw signal", label="signal")
        ax = fig.add_subplot(gs[0, 1])
        if len(used):
            heatmap(ax, used, "resid", fmt, "Residual after removing condition effect", diverging=True,
                    label="% vs condition median" if pct else "residual", pct=pct)
        else:
            ax.axis("off"); ax.text(0.5, 0.5, "no replicated conditions", ha="center", color=INK2)
        ax = fig.add_subplot(gs[0, 2]); layout_map(ax, d, fmt, "Layout (controls coloured)")
        if len(used):
            ring = used.assign(ringc=used["ring"].clip(upper=4))
            _profile(fig.add_subplot(gs[1, 0]), ring, "ringc", "Distance from edge (0 = outer ring)", pct,
                     lambda x: [("4+" if v == 4 else str(int(v))) for v in x])
            _profile(fig.add_subplot(gs[1, 1]), used, "row", "By row", pct, lambda x: [row_letters(int(v)) for v in x])
            _profile(fig.add_subplot(gs[1, 2]), used, "col", "By column", pct,
                     lambda x: [str(int(v) + 1) if (int(v) % (1 if fmt.n_cols <= 12 else 2) == 0) else "" for v in x])
        fig.text(0.05, 0.945, f"Plate {report.plate_id}  -  {fmt.n_wells}-well", fontsize=15, color=INK, weight="bold")
        flagged = [r for r in report.results if r.status in ("warn", "fail")]
        verdict = report.verdict.upper()
        fig.text(0.05, 0.915, f"Verdict: {verdict}", fontsize=11, color=STATUS_COL[report.verdict], weight="bold")
        msg = "   |   ".join(f"{r.name}" for r in flagged) if flagged else "no problems detected"
        fig.text(0.05, 0.885, msg, fontsize=9, color=INK2)
        conf = report.get("confounding")
        if conf is not None or any(r.status == "fail" and r.name.startswith("randomisation") for r in report.results):
            fig.text(0.06, 0.012, "Layout is confounded with position: the residual and profile panels subtract each condition's own median, "
                     "so any positional effect that lines up with the conditions is hidden by construction.",
                     fontsize=8, color=INK2)
        if path:
            fig.savefig(path, dpi=150, facecolor=SURFACE)
        return fig


def layout_figure(layout: pd.DataFrame, fmt: PlateFormat, path: str | None = None, title: str = "Suggested layout"):
    """Single-plate layout map with condition index labels."""
    with plt.rc_context(_RC_PARAMS):
        fig = Figure(figsize=(7.0, 5.0 if fmt.n_wells <= 96 else 5.6))
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 1)
        fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.16)
        layout_map(ax, layout, fmt, title)
        names = sorted(layout["condition"].astype(str).unique()) if "condition" in layout.columns else []
        codes = {c: i for i, c in enumerate(names)}
        if fmt.n_wells <= 96 and codes:
            for _, r in layout.iterrows():
                ax.text(r["col"], r["row"], str(codes[str(r["condition"])]), ha="center", va="center", fontsize=6.5, color=INK)
        if fmt.n_wells <= 96 and 0 < len(names) <= 14:
            key = "Number in each well = condition:  " + "   ".join(f"{i} {c}" for c, i in codes.items())
            fig.text(0.06, 0.02, key, fontsize=7.5, color=INK2)
        if path:
            fig.savefig(path, dpi=150, facecolor=SURFACE)
        return fig


def compare_layouts(before: pd.DataFrame, after: pd.DataFrame, fmt: PlateFormat, path: str | None = None,
                    titles=("Current layout", "Suggested layout")):
    """Side-by-side layout maps, with the condition index written in each well for <= 96-well plates."""
    with plt.rc_context(_RC_PARAMS):
        fig = Figure(figsize=(13, 5.0 if fmt.n_wells <= 96 else 5.6))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.03, right=0.99, top=0.86, bottom=0.16, wspace=0.06)
        names = sorted(pd.concat([before, after])["condition"].astype(str).unique()) if "condition" in before.columns else []
        codes = {c: i for i, c in enumerate(names)}
        for ax, d, t in zip(axes, (before, after), titles):
            layout_map(ax, d, fmt, t)
            if fmt.n_wells <= 96 and codes:
                for _, r in d.iterrows():
                    ax.text(r["col"], r["row"], str(codes[str(r["condition"])]), ha="center", va="center", fontsize=6.5, color=INK)
        if fmt.n_wells <= 96 and 0 < len(names) <= 14:
            key = "Number in each well = condition:  " + "   ".join(f"{i} {c}" for c, i in codes.items())
            fig.text(0.03, 0.02, key, fontsize=7.5, color=INK2)
        if path:
            fig.savefig(path, dpi=150, facecolor=SURFACE)
        return fig
