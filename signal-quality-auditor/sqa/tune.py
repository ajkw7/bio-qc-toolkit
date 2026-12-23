"""Threshold tuning against labelled cases (coordinate descent on an F-beta score)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .audit import audit
from .benchmark import score
from .detectors import Config
from .synth import clean_signal, inject_artefacts

DEFAULT_GRID = {
    "min_beat_corr": [0.4, 0.5, 0.6, 0.7, 0.8],
    "amp_z_high": [2.5, 3.0, 3.5, 4.5, 6.0],
    "min_periodicity": [0.15, 0.25, 0.35, 0.5],
    "max_hf_ratio": [None, 0.1, 0.25, 0.5],
    "flat_min_s": [0.15, 0.25, 0.5, 1.0],
}


@dataclass
class Case:
    x: np.ndarray
    fs: float
    kind: str
    truth: np.ndarray          # True where the recording is known to be unusable
    name: str = ""


def score_case(job) -> tuple[float, float]:
    """(recall, precision) of one ``(config, case, tolerance_s)``."""
    cfg, c, tolerance_s = job
    sc = score(~audit(c.x, c.fs, c.kind, cfg).usable_mask, c.truth, c.fs, tolerance_s)
    return sc["recall"], sc["precision"]


def evaluate(cfg: Config, cases, beta: float = 1.5, tolerance_s: float = 1.5, mapper=map) -> dict:
    """Macro-averaged recall / precision / F-beta of 'flagged unusable' vs ground truth.

    ``mapper`` runs the cases; pass an executor's ``map`` to score them in parallel.
    """
    scores = np.array(list(mapper(score_case, [(cfg, c, tolerance_s) for c in cases])), dtype=float)
    R, P = (float(v) for v in scores.mean(axis=0))
    f = 0.0 if R + P == 0 else (1 + beta ** 2) * P * R / (beta ** 2 * P + R)
    return dict(recall=R, precision=P, fbeta=f)


def tune(cases, base: Config | None = None, kind: str = "ecg", grid: dict | None = None, beta: float = 1.5,
         passes: int = 2, tolerance_s: float = 1.5, verbose: bool = False, val_cases=None, mapper=map):
    """Coordinate descent over ``grid``; never returns a config worse than ``base``.

    ``beta`` > 1 weights recall above precision (missing an artefact is worse than discarding a
    little clean signal). When ``val_cases`` is given, chosen steps are also scored on the
    held-out validation set. Returns ``(best_config, table)`` where ``table`` lists every trial.
    """
    base = base or Config.for_kind(kind)
    if grid is None:
        grid = dict(DEFAULT_GRID)
        grid["max_hf_ratio"] = [0.15, 0.25, 0.35, 0.5] if kind == "ecg" else [0.08, 0.15, 0.25, 0.4]
    cases = list(cases)
    val_list = list(val_cases) if val_cases is not None else None
    best = base
    best_s = evaluate(best, cases, beta, tolerance_s, mapper)
    row0 = dict(pass_=0, param="(baseline)", value=None, **best_s, chosen=True)
    if val_list:
        vs = evaluate(best, val_list, beta, tolerance_s, mapper)
        row0.update(val_recall=vs["recall"], val_precision=vs["precision"], val_fbeta=vs["fbeta"])
    rows = [row0]
    for p in range(1, passes + 1):
        improved = False
        for param, values in grid.items():
            for v in values:
                if getattr(best, param) == v:
                    continue
                trial = best.replace(**{param: v})
                s = evaluate(trial, cases, beta, tolerance_s, mapper)
                better = s["fbeta"] > best_s["fbeta"] + 1e-9
                row = dict(pass_=p, param=param, value=v, **s, chosen=better)
                if val_list is not None:
                    if better:
                        vs = evaluate(trial, val_list, beta, tolerance_s, mapper)
                        row.update(val_recall=vs["recall"], val_precision=vs["precision"], val_fbeta=vs["fbeta"])
                    else:
                        row.update(val_recall=np.nan, val_precision=np.nan, val_fbeta=np.nan)
                rows.append(row)
                if better:
                    best, best_s, improved = trial, s, True
                    if verbose:
                        print(f"pass {p}: {param}={v} -> F{beta:g} {s['fbeta']:.3f}")
        if not improved:
            break
    return best, pd.DataFrame(rows)


def synthetic_cases(kind="ecg", seeds=range(1, 5), duration_s=180, fs=None, arrhythmia_every=2):
    """Labelled synthetic cases (every 2nd one arrhythmic) for demos and tests."""
    fs = fs or (250 if kind == "ecg" else 125)
    out = []
    for seed in seeds:
        _, x = clean_signal(kind, duration_s, fs, seed=seed, arrhythmia=(seed % arrhythmia_every == 0))
        xa, tr = inject_artefacts(x, fs, kind, n_dropout=2, n_clip=1, n_motion=3, drift=True, seed=seed)
        out.append(Case(xa, fs, kind, tr["dropout"] | tr["clipping"] | tr["motion"], f"synthetic-{seed}"))
    return out
