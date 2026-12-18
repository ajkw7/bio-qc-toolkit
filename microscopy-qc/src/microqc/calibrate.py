"""Choose a flag threshold from images you have labelled by hand.

    microqc-calibrate qc_out/qc_scores.csv labels.csv

``labels.csv`` has a ``path`` column (full path as in qc_scores.csv, or just the file name
if names are unique) and a ``bad`` column listing the problems you see in that image,
separated by ``;``, ``,`` or spaces, from: blur, illumination, staining, saturation.
Leave it blank (or write ``good``) for an image with no problems. Label a spread of
clearly good and clearly bad images; a few dozen with at least a handful of positives per
dimension is a sensible minimum.

For each dimension it reports precision, recall, F1, ROC-AUC and PR-AUC of "score below T"
against your labels for T = 10, 15, ... 90, and recommends both per-dimension thresholds
and one overall ``--flag-below`` value.
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd

DIMENSIONS = ("blur", "illumination", "staining")
ALL_LABELS = DIMENSIONS + ("saturation",)
THRESHOLDS = list(range(10, 95, 5))
SAT_THRESHOLDS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]


def _parse_bad(cell) -> set:
    if cell is None or pd.isna(cell):
        return set()
    words = {w for w in re.split(r"[;, ]+", str(cell).strip().lower()) if w}
    unknown = words - set(ALL_LABELS) - {"good", "ok", "none"}
    if unknown:
        raise ValueError(f"unknown label(s) {sorted(unknown)}; use {ALL_LABELS} or leave blank")
    return words & set(ALL_LABELS)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC-AUC where larger ``y_score`` means more likely positive (pure NumPy)."""
    ok = np.isfinite(y_score)
    yt = y_true[ok]
    ys = y_score[ok]
    n_pos = int(yt.sum())
    n_neg = int(len(yt) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[order]
    ys_sorted = ys[order]
    tps = np.cumsum(yt_sorted)
    fps = np.cumsum(~yt_sorted)
    distinct = np.r_[np.nonzero(np.diff(ys_sorted))[0], len(ys_sorted) - 1]
    tpr = np.r_[0.0, tps[distinct] / n_pos]
    fpr = np.r_[0.0, fps[distinct] / n_neg]
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision / PR-AUC where larger ``y_score`` means more likely positive."""
    ok = np.isfinite(y_score)
    yt = y_true[ok]
    ys = y_score[ok]
    n_pos = int(yt.sum())
    if n_pos == 0 or n_pos == len(yt):
        return float("nan")
    order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[order]
    tps = np.cumsum(yt_sorted)
    prec = tps / np.arange(1, len(yt_sorted) + 1)
    return float((prec * yt_sorted).sum() / n_pos)


def join_labels(scores: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Attach label columns ``true_<dim>`` to the scores of the labelled images."""
    lab = labels.copy()
    parsed = lab["bad"].map(_parse_bad)
    for d in ALL_LABELS:
        lab[f"true_{d}"] = parsed.map(lambda s, d=d: d in s)
    sc = scores.copy()
    sc["_base"] = sc["path"].map(lambda p: str(p).replace("\\", "/").rsplit("/", 1)[-1])
    lab["_base"] = lab["path"].map(lambda p: str(p).replace("\\", "/").rsplit("/", 1)[-1])
    if sc["_base"].duplicated().any():
        merged = lab.merge(sc, on="path", how="inner", suffixes=("_lab", ""))
    else:
        merged = lab.drop(columns="path").merge(sc, on="_base", how="inner")
    if merged.empty:
        raise ValueError("no label rows matched any image in the scores file (check the path column)")
    return merged


def _sweep_table(truth: np.ndarray, values: np.ndarray, thresholds, greater_is_bad: bool) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        if greater_is_bad:
            pred = np.where(np.isnan(values), False, values > t)
        else:
            pred = np.where(np.isnan(values), False, values < t)
        tp = int((pred & truth).sum())
        fp = int((pred & ~truth).sum())
        fn = int((~pred & truth).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
        rows.append({"threshold": t, "precision": prec, "recall": rec, "f1": f1})
    tbl = pd.DataFrame(rows)
    badness = values if greater_is_bad else -values
    tbl.attrs["n"] = int(len(truth))
    tbl.attrs["n_bad"] = int(truth.sum())
    tbl.attrs["roc_auc"] = _roc_auc(truth, badness)
    tbl.attrs["pr_auc"] = _pr_auc(truth, badness)
    return tbl


def evaluate(scores: pd.DataFrame, labels: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Per-dimension table of threshold, precision, recall, F1, plus ROC/PR-AUC and support counts."""
    m = join_labels(scores, labels)
    out = {}
    for d in DIMENSIONS:
        truth = m[f"true_{d}"].to_numpy(bool)
        s = m[f"{d}_score"].to_numpy(float)
        out[d] = _sweep_table(truth, s, THRESHOLDS, greater_is_bad=False)
    if "clip_frac_hi" in m.columns and m["true_saturation"].any():
        truth = m["true_saturation"].to_numpy(bool)
        s = m["clip_frac_hi"].to_numpy(float)
        out["saturation"] = _sweep_table(truth, s, SAT_THRESHOLDS, greater_is_bad=True)
    return out


def recommend(tables: Dict[str, pd.DataFrame]) -> Optional[int]:
    """Single threshold with best mean F1 over score dimensions that have labelled positives."""
    usable = [
        tables[d]
        for d in DIMENSIONS
        if d in tables and tables[d].attrs["n_bad"] > 0 and tables[d]["f1"].notna().any()
    ]
    if not usable:
        return None
    mean_f1 = np.nanmean([t["f1"].to_numpy() for t in usable], axis=0)
    if np.isnan(mean_f1).all():
        return None
    return int(THRESHOLDS[int(np.nanargmax(mean_f1))])


def recommend_per_dim(tables: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """Return the best-F1 threshold for each dimension that has positives and non-zero F1."""
    out: Dict[str, float] = {}
    for d, t in tables.items():
        if t.attrs["n_bad"] > 0 and t["f1"].notna().any() and float(t["f1"].max()) > 0:
            best = t.loc[t["f1"].idxmax()]
            out[d] = float(best.threshold)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="microqc-calibrate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("scores", help="qc_scores.csv written by microqc")
    ap.add_argument("labels", help="CSV with columns path, bad")
    args = ap.parse_args(argv)
    try:
        tables = evaluate(pd.read_csv(args.scores), pd.read_csv(args.labels))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"microqc-calibrate: {exc}", file=sys.stderr)
        return 2
    for d, t in tables.items():
        print(f"\n{d}: {t.attrs['n_bad']} labelled bad of {t.attrs['n']} images")
        if t.attrs["n_bad"] == 0:
            print("  no positives labelled; cannot evaluate")
            continue
        roc = t.attrs.get("roc_auc", np.nan)
        pr = t.attrs.get("pr_auc", np.nan)
        auc_str = f", ROC-AUC {roc:.2f}, PR-AUC {pr:.2f}" if np.isfinite(roc) else ""
        if not t["f1"].notna().any():
            print(f"  all scores are NaN or undefined; cannot choose threshold{auc_str}")
            continue
        best = t.loc[t["f1"].idxmax()]
        thr_fmt = f"{best.threshold:g}" if d == "saturation" else f"{int(best.threshold)}"
        print(
            f"  best threshold {thr_fmt}: precision {best.precision:.2f}, "
            f"recall {best.recall:.2f}, F1 {best.f1:.2f}{auc_str}"
        )
    rec = recommend(tables)
    per_dim = recommend_per_dim(tables)
    if rec is None and not per_dim:
        print("\nno positives labelled in any dimension; nothing to recommend", file=sys.stderr)
        return 2
    if rec is not None:
        print(f"\nrecommended: microqc ... --flag-below {rec}")
    dim_flags = []
    flag_names = {
        "blur": "--blur-flag-below",
        "illumination": "--illum-flag-below",
        "staining": "--staining-flag-below",
    }
    for d, flag in flag_names.items():
        if d in per_dim:
            dim_flags.append(f"{flag} {int(per_dim[d])}")
    if dim_flags:
        print(f"per-dimension: microqc ... {' '.join(dim_flags)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
