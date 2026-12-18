"""Position correction: remove only the positional artefacts the checks actually detected.

Safeguards
----------
* A plate whose layout is confounded with position (blocked conditions, controls on one side) is NOT corrected:
  the positional surface cannot be told apart from the treatment effect, so "correcting" would erase real signal.
  Pass ``force=True`` to override.
* Only terms that were flagged (warn/fail) are estimated and removed: edge ring offsets, a row/column plane,
  row/column offsets (median polish), interleaved sub-grid offsets and a smooth local surface for a hot spot.
* The surface is estimated from within-condition residuals, so condition differences are left untouched.
* The overall plate level is not identifiable, so corrected values keep the scale of the median interior well.
* Wells whose condition has fewer than ``min_group`` replicates still receive the correction (the surface is
  evaluated at every well), but never contribute to estimating it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .checks import POSITIONAL, Thresholds, _huber_ols, check_plate
from .geometry import PlateFormat, infer_format
from .io import prepare

FLAGGED = ("warn", "fail")
_ORDER = ["skip", "info", "pass", "warn", "fail"]


def _positional_verdict(results) -> str:
    """Worst status among the positional-artefact checks only: layout problems are not something correction can fix."""
    return max((r.status for r in results if r.name in POSITIONAL), key=_ORDER.index, default="skip")


@dataclass
class CorrectionInfo:
    plate_id: str
    applied: list[str] = field(default_factory=list)
    refused: str | None = None
    verdict_before: str = ""
    verdict_after: str = ""
    max_abs_correction_pct: float = 0.0

    def to_text(self) -> str:
        if self.refused:
            return f"Plate '{self.plate_id}': NOT corrected - {self.refused}"
        if not self.applied:
            return f"Plate '{self.plate_id}': nothing flagged, values unchanged ({self.verdict_before})"
        return (f"Plate '{self.plate_id}': removed {', '.join(self.applied)} "
                f"(largest well correction {self.max_abs_correction_pct:.1f}%); positional checks {self.verdict_before} -> {self.verdict_after}")


def _median_polish(rows, cols, res, n_iter: int = 8):
    r_eff, c_eff = {}, {}
    work = res.copy()
    for _ in range(n_iter):
        for key, eff in ((rows, r_eff), (cols, c_eff)):
            med = pd.Series(work).groupby(key).median()
            for k, v in med.items():
                eff[k] = eff.get(k, 0.0) + v
            work = work - pd.Series(key).map(med).to_numpy()
    return r_eff, c_eff


def _smooth_surface(used_rc: np.ndarray, resid: np.ndarray, all_rc: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Gaussian kernel average of residuals, leave-one-out so a well never fits its own noise."""
    d2 = ((all_rc[:, None, :] - used_rc[None, :, :]) ** 2).sum(-1)
    w = np.exp(-d2 / (2 * sigma ** 2))
    w[d2 == 0] = 0.0
    tot = w.sum(1)
    return np.divide(w @ resid, tot, out=np.zeros(len(all_rc)), where=tot > 1e-9)


def correct_plate(d: pd.DataFrame, results, ctx, th: Thresholds, force: bool = False,
                  fmt: PlateFormat | None = None, plate_id: str | None = None):
    """Returns (corrected frame, CorrectionInfo) for one prepared plate."""
    pid = str(d["plate_id"].iloc[0]) if len(d) > 0 else (plate_id or "plate")
    if fmt is None and len(d) > 0:
        fmt = infer_format(int(d["row"].max()), int(d["col"].max()))
    info = CorrectionInfo(pid)
    by = {r.name: r for r in results}
    info.verdict_before = _positional_verdict(results)
    out = d.copy()
    out["value_raw"] = out["value"]
    out["correction"] = 0.0
    confounded = [n for n in ("randomisation_position", "randomisation_clustering", "confounding")
                  if n in by and by[n].status == "fail"]
    if confounded and not force:
        info.refused = ("layout is confounded with position (" + ", ".join(confounded) + "); the positional surface cannot be "
                        "separated from treatment effects. Re-randomise, or pass force=True if you accept the risk")
        info.verdict_after = info.verdict_before
        return out, info
    used, meta = ctx["used"], ctx["meta"]
    if "positional_checks" in by or len(used) == 0:
        info.verdict_after = info.verdict_before
        return out, info

    on = lambda n: n in by and by[n].status in FLAGGED
    y = used["resid"].to_numpy().copy()
    G_u = {k: used[k].to_numpy() for k in ("ring", "row", "col", "subgrid", "is_corner")}
    G_a = {k: out[k].to_numpy() for k in ("ring", "row", "col", "subgrid", "is_corner")}
    inner = G_u["ring"] >= 1 if (G_u["ring"] >= 1).sum() >= 24 else np.ones(len(y), bool)

    # each term is fitted on the residual left by all the others (backfitting), so that e.g. an edge offset
    # and a gradient do not absorb each other; every fit returns a function evaluating the term on any wells
    def fit_edge(res):
        ref = res[G_u["ring"] >= 2] if (G_u["ring"] >= 2).sum() >= 8 else res[inner]
        base = np.median(ref)
        offs = {k: float(np.median(res[G_u["ring"] == k]) - base) if (G_u["ring"] == k).sum() >= 3 else 0.0 for k in (0, 1)}
        non_corner_0 = (G_u["ring"] == 0) & (~G_u["is_corner"])
        if non_corner_0.sum() >= 4 and G_u["is_corner"].sum() >= 3:
            offs[0] = float(np.median(res[non_corner_0]) - base)
            c_off = float(np.median(res[G_u["is_corner"]]) - base)
        else:
            c_off = offs[0]
        return lambda G: np.where(G["is_corner"], c_off, np.where(G["ring"] == 0, offs[0], np.where(G["ring"] == 1, offs[1], 0.0)))

    def fit_plane(res):
        X = np.column_stack([np.ones(inner.sum()), G_u["row"][inner], G_u["col"][inner]]).astype(float)
        beta, *_ = _huber_ols(X, res[inner])
        return lambda G: beta[0] + beta[1] * G["row"] + beta[2] * G["col"]

    def fit_rowcol(res):
        r_eff, c_eff = _median_polish(G_u["row"][inner], G_u["col"][inner], res[inner])
        return lambda G: (pd.Series(G["row"]).map(r_eff).fillna(0).to_numpy() + pd.Series(G["col"]).map(c_eff).fillna(0).to_numpy())

    def fit_sub(res):
        base = np.median(res)
        offs = {int(k): float(np.median(res[G_u["subgrid"] == k]) - base) for k in np.unique(G_u["subgrid"]) if (G_u["subgrid"] == k).sum() >= 4}
        return lambda G: pd.Series(G["subgrid"]).map(offs).fillna(0).to_numpy()

    terms = []
    if on("gradient"):
        terms.append(("row/column gradient", fit_plane))
    if on("row_col_effect"):
        terms.append(("row/column offsets", fit_rowcol))
    if on("edge_effect"):
        terms.append(("edge effect", fit_edge))
    if on("interleave"):
        terms.append(("interleaved sub-grid offsets", fit_sub))
    fitted = {name: (lambda G: np.zeros(len(G["row"]))) for name, _ in terms}
    for _ in range(4 if len(terms) > 1 else 1):
        for name, fit in terms:
            others = sum((f(G_u) for n, f in fitted.items() if n != name), np.zeros(len(y)))
            fitted[name] = fit(y - others)
    surface = sum((f(G_a) for f in fitted.values()), np.zeros(len(out)))
    info.applied += [name for name, _ in terms]
    if on("hot_spot") or on("spatial_clusters"):
        left = y - sum((f(G_u) for f in fitted.values()), np.zeros(len(y)))
        sm = _smooth_surface(np.column_stack([G_u["row"], G_u["col"]]).astype(float), left,
                             np.column_stack([G_a["row"], G_a["col"]]).astype(float))
        surface = surface + (sm - np.median(sm))
        info.applied.append("local hot spot (smoothed)")

    if info.applied:
        # Leave the median interior well unchanged so corrected values keep the interior scale.
        anchor_mask = G_a["ring"] >= 1 if (G_a["ring"] >= 1).sum() >= 8 else np.ones(len(surface), bool)
        surface = surface - np.median(surface[anchor_mask])
        if meta["ratio"]:
            surface_clipped = np.clip(surface, -5.0, 5.0)
            out["value"] = out["value_raw"] * np.exp(-surface_clipped)
            out["correction"] = np.expm1(surface_clipped)
            info.max_abs_correction_pct = float(np.abs(out["correction"]).max() * 100)
        else:
            out["value"] = out["value_raw"] - surface
            out["correction"] = surface
            scale = 100 / (meta["typical"] or 1)
            info.max_abs_correction_pct = float(np.abs(surface).max() * scale)
        results_after, _ = check_plate(out.drop(columns=["value_raw", "correction"]), th, fmt)
        info.verdict_after = _positional_verdict(results_after)
    else:
        info.verdict_after = info.verdict_before
    return out, info


def correct_positional(df: pd.DataFrame, size: int | None = None, thresholds: Thresholds | None = None,
                       force: bool = False) -> tuple[pd.DataFrame, list[CorrectionInfo]]:
    """Correct every plate in a tidy table. Adds columns `value_raw` and `correction`; `value` is corrected."""
    th = thresholds or Thresholds()
    frames, infos = [], []
    for pid, (d, fmt) in prepare(df, size).items():
        results, ctx = check_plate(d, th, fmt)
        out, info = correct_plate(d, results, ctx, th, force, fmt=fmt, plate_id=pid)
        frames.append(out)
        infos.append(info)
    if not frames:
        empty = df.copy()
        empty["value_raw"] = pd.Series(dtype=float)
        empty["correction"] = pd.Series(dtype=float)
        return empty, infos
    return pd.concat(frames, ignore_index=True), infos
