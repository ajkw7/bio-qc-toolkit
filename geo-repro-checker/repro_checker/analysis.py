"""Preprocessing + differential expression, packaged so it can be re-run cheaply with different settings."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .ambiguity import AmbiguityLog, NullLog
from .batch import combat_adjust, estimate_sv
from .errors import ReproError
from .geo_loader import GeoDataset
from .groups import Design, build_design, metadata_field
from .stats import adjust_pvalues, collapse_probes, differential_expression, median_normalize, quantile_normalize

PRE_KEYS = [
    "preprocessing.log_transform",
    "preprocessing.normalization",
    "preprocessing.filter",
    "preprocessing.probe_collapse",
    "preprocessing.multi_gene",
    "preprocessing.max_missing",
    "preprocessing.count_mode",
    "preprocessing.gene_column",
    "preprocessing.batch_correction",
    "preprocessing.batch_field",
    "preprocessing.n_sv",
]


@dataclass
class Prepared:
    matrix: pd.DataFrame  # features (genes or probes) x samples, log2 scale
    is_case: np.ndarray
    steps: list = field(default_factory=list)
    pre_norm: pd.DataFrame | None = None  # probe level, log scale, before normalisation
    surrogates: pd.DataFrame | None = None  # samples x surrogate variables (batch_correction: sva)

    def model_covariates(self, design: Design) -> pd.DataFrame | None:
        """Everything the test adjusts for: the design's covariates plus any surrogate variables."""
        blocks = [b.loc[self.matrix.columns] for b in (design.covariates, self.surrogates) if b is not None and b.shape[1]]
        return pd.concat(blocks, axis=1) if blocks else None


def _combat(X: pd.DataFrame, dataset: GeoDataset, labels: pd.Series, cfg: dict, covariates, log: AmbiguityLog) -> tuple[pd.DataFrame, str]:
    name = cfg["preprocessing.batch_field"]
    if not name:
        raise ReproError("preprocessing.batch_correction: combat needs preprocessing.batch_field (the metadata field that names the batch).")
    batch = dataset.meta.loc[X.columns, metadata_field(dataset.meta, name)].fillna("").astype(str).str.strip()
    if (batch == "").any():
        raise ReproError(f"preprocessing.batch_field {name!r} is empty for samples {list(batch.index[batch == ''])[:6]}.")
    sizes = batch.value_counts()
    if len(sizes) < 2:
        raise ReproError(f"preprocessing.batch_field {name!r} has a single value in the analysed samples; there is no batch to correct.")
    if X.isna().any().any():
        raise ReproError("ComBat requires complete rows (set preprocessing.max_missing: 0).")
    mod = (labels.loc[X.columns] == "case").to_numpy(float)[:, None]
    if covariates is not None and covariates.shape[1]:
        mod = np.column_stack([mod, covariates.loc[X.columns].to_numpy(float)])
    full = np.column_stack([pd.get_dummies(batch).to_numpy(float), mod])
    if np.linalg.matrix_rank(full) < full.shape[1]:
        raise ReproError(f"Batch ({name!r}) is confounded with the case/control label or a covariate; ComBat cannot separate them.")
    log.add(
        "preprocess",
        f"ComBat removed the batch effect of '{name}' ({dict(sizes)}) before testing.",
        "The test does not know that batch means were estimated, so p-values are somewhat too small, more so in unbalanced designs. "
        "Modelling the field in statistics.covariates avoids this.",
        "medium",
        "preprocessing.batch_correction",
        "tool_limit",
        ["statistics.covariates"],
    )
    if (sizes < 2).any():
        log.add("preprocess", f"Batches with one sample: {list(sizes.index[sizes < 2])}.", "ComBat adjusted batch means only, not variances.", "medium", None, "data")
    return combat_adjust(X, batch, mod), f"ComBat on '{name}' ({len(sizes)} batches)"


def prepare(
    dataset: GeoDataset,
    labels: pd.Series,
    cfg: dict,
    p2g: pd.Series | None,
    log: AmbiguityLog,
    keep_pre_norm: bool = False,
    covariates: pd.DataFrame | None = None,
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

    # ---- batch
    correction = cfg.get("preprocessing.batch_correction", "none")
    if correction == "combat":
        X, step = _combat(X, dataset, labels, cfg, covariates, log)
        steps.append(step)

    # ---- probe -> gene
    if p2g is not None:
        before = len(X)
        X = collapse_probes(X, p2g, cfg["preprocessing.probe_collapse"])
        steps.append(f"collapsed {before} probes to {len(X)} genes ({cfg['preprocessing.probe_collapse']})")
    else:
        steps.append("no probe-to-gene map: features are probe IDs")

    is_case = (labels.loc[X.columns] == "case").to_numpy()
    surrogates = None
    if correction == "sva":
        if cfg["statistics.test"] == "mannwhitney":
            raise ReproError("Surrogate variables cannot be used with a rank test (statistics.test: mannwhitney).")
        surrogates = estimate_sv(X, is_case, None if covariates is None else covariates.loc[X.columns].to_numpy(float), n_sv=cfg["preprocessing.n_sv"])
        steps.append(f"SVA: {surrogates.shape[1]} surrogate variable(s) added to the model")
        log.add(
            "preprocess",
            f"SVA found {surrogates.shape[1]} surrogate variable(s)" + (" (number estimated by permutation)." if cfg["preprocessing.n_sv"] == "auto" else "."),
            "Added them to the model as covariates." if surrogates.shape[1] else "Nothing to adjust for.",
            "medium",
            "preprocessing.n_sv",
            "data",
        )
    return Prepared(X, is_case, steps, pre_norm, surrogates)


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
            d = self.design(cfg, exclude)
            return prepare(self.dataset, d.labels, cfg, self.p2g, NullLog(), covariates=d.covariates)
        key = (tuple(cfg.get(k) for k in PRE_KEYS), _design_key(cfg), cfg.get("preprocessing.batch_correction") == "sva" and cfg["statistics.test"] == "mannwhitney")
        if key in self._pre:
            self._pre.move_to_end(key)
            return self._pre[key]
        d = self.design(cfg)
        val = prepare(self.dataset, d.labels, cfg, self.p2g, NullLog(), covariates=d.covariates)
        self._pre[key] = val
        if len(self._pre) > self._max_pre:
            self._pre.popitem(last=False)
        return val

    def de(self, cfg: dict, exclude: frozenset = frozenset()) -> pd.DataFrame:
        if exclude:
            pre = self.prepared(cfg, exclude)
            cov = pre.model_covariates(self.design(cfg, exclude))
            return differential_expression(
                pre.matrix, pre.is_case, cfg["statistics.test"], cfg["statistics.multiple_testing"], cov
            )
        key = (tuple(cfg.get(k) for k in PRE_KEYS), _design_key(cfg), cfg["statistics.test"], cfg["statistics.multiple_testing"])
        if key in self._de:
            self._de.move_to_end(key)
            return self._de[key]
        pre = self.prepared(cfg)
        cov = pre.model_covariates(self.design(cfg))
        raw_key = (*key[:3], None)  # the test itself does not depend on the multiple-testing correction
        if raw_key in self._de:
            self._de.move_to_end(raw_key)
        else:
            self._de[raw_key] = differential_expression(pre.matrix, pre.is_case, cfg["statistics.test"], "none", cov)
        raw = self._de[raw_key]
        val = raw.assign(padj=adjust_pvalues(raw["pvalue"].to_numpy(), cfg["statistics.multiple_testing"]))
        self._de[key] = val
        while len(self._de) > self._max_de:
            self._de.popitem(last=False)
        return val

    def significant(self, cfg: dict, exclude: frozenset = frozenset()) -> tuple[pd.DataFrame, pd.Series]:
        de = self.de(cfg, exclude)
        return de, call_significant(de, cfg)
