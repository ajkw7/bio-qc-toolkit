"""Benchmark: false-alarm and detection rates on simulated plates with known ground truth."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .checks import POSITIONAL, Thresholds
from .layout import optimise_layout
from .report import validate
from .simulate import SCENARIOS, make_layout, simulate_plate, design

# which check should react to which simulated artefact
TARGET = {"edge_evaporation": "edge_effect", "row_gradient": "gradient", "col_gradient": "gradient",
          "interleave": "interleave", "hotspot": "hot_spot"}
LAYOUT_NAMES = ("random", "optimised", "rowblock", "colblock", "edge_controls")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def run_benchmark(out: Path, n: int = 40, sizes=(96, 384), n_perm: int = 199, seed: int = 2026) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    th = Thresholds(n_perm=n_perm)
    rows = []
    for size in sizes:
        opt_cache = [optimise_layout(design(size), size=size, seed=s, iterations=8000 if size == 96 else 16000) for s in range(n)]
        for li, lay in enumerate(LAYOUT_NAMES):
            for si, (scen, eff) in enumerate(SCENARIOS.items()):
                for i in range(n):
                    s = seed + 1000 * i + size + 10_000_000 * li + 100_000 * si      # every cell gets its own plates
                    if lay == "optimised":
                        layout = opt_cache[i].copy()
                    else:
                        layout = make_layout(size, lay, rng=np.random.default_rng(s))
                    df = simulate_plate(size, layout, eff, seed=s)
                    rep = validate(df, thresholds=th).plates[0]
                    st = {r.name: r.status for r in rep.results}
                    rec = {"size": size, "layout": lay, "scenario": scen, "rep": i}
                    for name in POSITIONAL + ("randomisation_position", "randomisation_clustering", "control_placement", "confounding"):
                        rec[name] = st.get(name, "skip") in ("warn", "fail")
                    rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(out / "benchmark_raw.csv", index=False)

    summ = []
    for (size, lay, scen), g in res.groupby(["size", "layout", "scenario"]):
        row = {"size": size, "layout": lay, "scenario": scen, "n": len(g)}
        if scen == "clean":
            row["any_positional_flag"] = g[list(POSITIONAL)].any(axis=1).mean()
            row["any_positional_flag_hi"] = wilson(int(g[list(POSITIONAL)].any(axis=1).sum()), len(g))[1]
        else:
            row["detected"] = g[TARGET[scen]].mean()
            row["detected_lo"], row["detected_hi"] = wilson(int(g[TARGET[scen]].sum()), len(g))
        row["randomisation_flag"] = g[["randomisation_position", "randomisation_clustering"]].any(axis=1).mean()
        row["control_placement_flag"] = g["control_placement"].mean()
        summ.append(row)
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "benchmark_summary.csv", index=False)
    _plot(summary, out)
    run_correction_benchmark(out, n=n, sizes=sizes, n_perm=n_perm, seed=seed)
    return summary


def _plot(summary: pd.DataFrame, out: Path):
    import matplotlib.pyplot as plt
    from .plots import BLUE, GRID, INK, INK2, ORANGE, SURFACE
    sizes = sorted(summary["size"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(6.4 * len(sizes), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    scen = [s for s in SCENARIOS if s != "clean"]
    x = np.arange(len(scen))
    colors = {"random": BLUE, "optimised": "#00b894", "rowblock": ORANGE, "colblock": "#f2a600", "edge_controls": "#6a4ce2"}
    layouts = list(LAYOUT_NAMES)
    w = 0.8 / len(layouts)
    for ax, size in zip(axes, sizes):
        for k, lay in enumerate(layouts):
            g = summary[(summary["size"] == size) & (summary["layout"] == lay)].set_index("scenario")
            vals = [g.loc[s, "detected"] if s in g.index else np.nan for s in scen]
            xs = x + (k - (len(layouts) - 1) / 2) * w
            ax.bar(xs, vals, w * 0.9, color=colors[lay], label=lay)
            lo = np.array([g.loc[s_, "detected_lo"] if s_ in g.index else np.nan for s_ in scen])
            hi = np.array([g.loc[s_, "detected_hi"] if s_ in g.index else np.nan for s_ in scen])
            ax.vlines(xs, lo, hi, color=INK, lw=0.8)
            for xi, v in zip(xs, vals):
                if v < 0.15:      # a zero-height bar is invisible: say so
                    ax.text(xi, v + 0.015, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("_", "\n") for s in scen], fontsize=8)
        ax.set_title(f"{size}-well: detection rate (bars: 95% interval)", loc="left", fontsize=10, color=INK)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("fraction of plates flagged", color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="layout", frameon=False, fontsize=8, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "benchmark_detection.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def run_correction_benchmark(out: Path, n: int = 40, sizes=(96, 384), n_perm: int = 199, seed: int = 2026) -> pd.DataFrame:
    """How close do corrected values get to the simulated truth? Error = RMS of value / true_signal - 1
    (the noise floor with 5 % CV is 0.05). Random layouts only: confounded layouts are refused."""
    from .correct import correct_positional
    from .simulate import Effects
    th = Thresholds(n_perm=n_perm)
    cases = {**{k: v for k, v in SCENARIOS.items()}, "edge+col_gradient": Effects(edge=-0.15, col_gradient=0.2)}
    rows = []
    for size in sizes:
        for ci, (name, eff) in enumerate(cases.items()):
            for i in range(n):
                df = simulate_plate(size, "random", eff, seed=seed + 5000 + 1000 * i + size + 100_000 * ci)
                c, info = correct_positional(df, thresholds=th)
                e = lambda col: float(np.sqrt(np.mean((c[col] / c["true_signal"] - 1) ** 2)))
                rows.append({"size": size, "scenario": name, "error_raw": e("value_raw"), "error_corrected": e("value"),
                             "corrected": bool(info[0].applied)})
    res = pd.DataFrame(rows)
    summ = res.groupby(["size", "scenario"]).agg(error_raw=("error_raw", "mean"), error_corrected=("error_corrected", "mean"),
                                                  share_corrected=("corrected", "mean")).round(3).reset_index()
    summ.to_csv(out / "correction_summary.csv", index=False)
    return summ
