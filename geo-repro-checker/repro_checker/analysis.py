"""Preprocessing + differential expression, packaged so it can be re-run cheaply with different settings."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .ambiguity import AmbiguityLog, NullLog
from .errors import ReproError
from .geo_loader import GeoDataset
from .groups import Design, build_design
from .stats import collapse_probes, differential_expression, median_normalize, quantile_normalize

PRE_KEYS = [
    "preprocessing.log_transform",
    "preprocessing.normalization",
    "preprocessing.filter",
    "preprocessing.probe_collapse",
    "preprocessing.multi_gene",
    "preprocessing.max_missing",
    "preprocessing.count_mode",
    "preprocessing.gene_column",
]


@dataclass
class Prepared:
    matrix: pd.DataFrame  # features (genes or probes) x samples, log2 scale
    is_case: np.ndarray
    steps: list = field(default_factory=list)
    pre_norm: pd.DataFrame | None = None  # probe level, log scale, before normalisation


def prepare(
    dataset: GeoDataset,
    labels: pd.Series,
    cfg: dict,
    p2g: pd.Series | None,
    log: AmbiguityLog,
    keep_pre_norm: bool = False,
) -> Prepared:
    X = dataset.expr[labels.index].astype(float)
    steps = [f"start: {X.shape[0]} probes x {X.shape[1]} samples"]

    n_inf = int(np.isinf(X.to_numpy()).sum())
    if n_inf:
        X = X.replace([np.inf, -np.inf], np.nan)
        log.add("preprocess", f"{n_inf} infinite values in expression matrix.", "Replaced with NaN before filtering.", "medium", None, "data")

    X = X[~X.isna().all(axis=1)]
    max_missing = float(cfg.get("preprocessing.max_missing", 0.0))
    miss_frac = X.isna().mean(axis=1)
    drop_miss = (miss_frac > 0) if max_missing == 0.0 else (miss_frac > max_missing)
    if drop_miss.any():
        n_drop = int(drop_miss.sum())
        log.add(
            "preprocess",
            f"{n_drop} probes have missing values" + (f" (>{max_missing:.0%} of samples)." if max_missing > 0 else " in some of the analysed samples."),
            "Dropped those probes.",
            "low",
            None,
            "data",
        )
        X = X[~drop_miss]
        steps.append(f"dropped {n_drop} probes with missing values")
    if X.empty:
        raise ReproError("No probes remain after removing missing values.")
    if X.isna().any().any():
        log.add("preprocess", "Partial missing values remain under preprocessing.max_missing > 0.", "Handled per-gene during statistical testing.", "low", "preprocessing.max_missing", "data")

    # ---- count mode / log transform
    arr = X.to_numpy()
    if cfg.get("preprocessing.count_mode") == "log2_cpm":
        lib_size = X.sum(axis=0)
        if (lib_size <= 0).any() or np.nanmin(arr) < 0:
            raise ReproError("preprocessing.count_mode='log2_cpm' requires non-negative counts with positive sample sums.")
        X = np.log2(X.div(lib_size, axis=1) * 1e6 + 1.0)
        steps.append("log2(CPM + 1)")
    else:
        mode = cfg["preprocessing.log_transform"]
        if mode == "auto":
            q = np.nanquantile(arr, [0, 0.25, 0.5, 0.75, 0.99, 1])
            do_log = bool((q[4] > 100) or (q[5] - q[0] > 50 and q[2] > 0))  # the heuristic GEO2R uses
            log.add(
                "preprocess",
                f"The spec does not say whether values are already log-scale (observed range {q[0]:.2f} to {q[5]:.2f}).",
                f"Inferred {'raw intensities: applying log2' if do_log else 'already log-scale: no transform'}.",
                "medium",
                "preprocessing.log_transform",
                "data",
                [True, False],
            )
        else:
            do_log = bool(mode)
        if do_log:
            lo = float(np.nanmin(arr))
            offset = 0.0 if lo > 0 else 1.0 - lo
            if offset:
                log.add(
                    "preprocess",
                    f"Values include {'zeros' if lo == 0 else 'negatives'} (min {lo:.3g}); log2 needs a pseudo-count.",
                    f"Used log2(x + {offset:.3g}).",
                    "medium",
                    "preprocessing.log_transform",
                    "tool_limit",
                    ["log2(x+1)", "drop non-positive probes"],
                )
            X = np.log2(X + offset)
            steps.append(f"log2(x + {offset:g})")
    pre_norm = X.copy() if keep_pre_norm else None

    # ---- normalisation
    norm = cfg["preprocessing.normalization"]
    if norm == "quantile":
        if X.isna().any().any():
            raise ReproError("Quantile normalisation requires complete rows (set preprocessing.max_missing: 0).")
        X = quantile_normalize(X)
    elif norm == "median":
        X = median_normalize(X)
    steps.append(f"normalisation: {norm}")

    # ---- filter
    if cfg["preprocessing.filter"] == "low_expression":
        n_min = int(min((labels == "case").sum(), (labels == "control").sum()))
        cutoff = float(np.nanquantile(X.to_numpy(), 0.25))
        keep = (X > cutoff).sum(axis=1) >= n_min
        steps.append(f"filter low expression: kept {int(keep.sum())}/{len(X)} probes (> 25th pct in >= {n_min} samples)")
        log.add(
            "preprocess",
            "Low-expression filtering was requested but the exact rule is not given.",
            f"Kept probes above the 25th percentile of all values ({cutoff:.2f}) in at least {n_min} samples (the smaller group size).",
            "medium",
            "preprocessing.filter",
            "tool_limit",
            ["different percentile", "different minimum sample count"],
        )
        X = X[keep]
        if X.empty:
            raise ReproError("No probes remain after low-expression filtering.")

    # ---- probe -> gene
    if p2g is not None:
        before = len(X)
        X = collapse_probes(X, p2g, cfg["preprocessing.probe_collapse"])
        steps.append(f"collapsed {before} probes to {len(X)} genes ({cfg['preprocessing.probe_collapse']})")
    else:
        steps.append("no probe-to-gene map: features are probe IDs")

    is_case = (labels.loc[X.columns] == "case").to_numpy()
    return Prepared(X, is_case, steps, pre_norm)


def call_significant(de: pd.DataFrame, cfg: dict) -> pd.Series:
    return (de["padj"] < cfg["statistics.alpha"]) & (de["log2FC"].abs() >= cfg["statistics.lfc_threshold"])


def _design_key(cfg: dict) -> tuple:
    return (cfg["statistics.paired_by"], tuple(cfg["statistics.covariates"] or ()))


class Analyzer:
    """Memoised design, preprocessing and testing so sensitivity and stability sweeps are cheap.

    `exclude` (a frozenset of sample ids) drops samples before anything else, which is what the
    leave-one-out analysis needs. Bounded LRU caches prevent unbounded RAM growth; LOO runs bypass
    the matrix caches so they never evict sensitivity results.
    """

    def __init__(self, dataset: GeoDataset, labels: pd.Series, p2g: pd.Series | None, max_pre: int = 32, max_de: int = 64):
        self.dataset, self.labels, self.p2g = dataset, labels, p2g
        self._max_pre, self._max_de = max_pre, max_de
        self._design: dict = {}
        self._pre: OrderedDict = OrderedDict()
        self._de: OrderedDict = OrderedDict()

    def design(self, cfg: dict, exclude: frozenset = frozenset()) -> Design:
        key = (_design_key(cfg), exclude)
        if key not in self._design:
            labels = self.labels.drop(index=[s for s in exclude if s in self.labels.index])
            self._design[key] = build_design(
                self.dataset.meta, labels, cfg["statistics.covariates"], cfg["statistics.paired_by"], NullLog()
            )
        return self._design[key]

    def prepared(self, cfg: dict, exclude: frozenset = frozenset()) -> Prepared:
        if exclude:
            return prepare(self.dataset, self.design(cfg, exclude).labels, cfg, self.p2g, NullLog(), keep_pre_norm=False)
        key = (tuple(cfg[k] for k in PRE_KEYS), _design_key(cfg))
        if key in self._pre:
            self._pre.move_to_end(key)
            return self._pre[key]
        val = prepare(self.dataset, self.design(cfg).labels, cfg, self.p2g, NullLog(), keep_pre_norm=False)
        self._pre[key] = val
        if len(self._pre) > self._max_pre:
            self._pre.popitem(last=False)
        return val

    def de(self, cfg: dict, exclude: frozenset = frozenset()) -> pd.DataFrame:
        if exclude:
            pre = self.prepared(cfg, exclude)
            cov = self.design(cfg, exclude).covariates
            if cov is not None:
                cov = cov.loc[pre.matrix.columns]
            return differential_expression(
                pre.matrix, pre.is_case, cfg["statistics.test"], cfg["statistics.multiple_testing"], cov
            )
        key = (tuple(cfg[k] for k in PRE_KEYS), _design_key(cfg), cfg["statistics.test"], cfg["statistics.multiple_testing"])
        if key in self._de:
            self._de.move_to_end(key)
            return self._de[key]
        pre = self.prepared(cfg)
        cov = self.design(cfg).covariates
        if cov is not None:
            cov = cov.loc[pre.matrix.columns]
        val = differential_expression(
            pre.matrix, pre.is_case, cfg["statistics.test"], cfg["statistics.multiple_testing"], cov
        )
        self._de[key] = val
        if len(self._de) > self._max_de:
            self._de.popitem(last=False)
        return val

    def significant(self, cfg: dict, exclude: frozenset = frozenset()) -> tuple[pd.DataFrame, pd.Series]:
        de = self.de(cfg, exclude)
        return de, call_significant(de, cfg)
