"""Numerical building blocks: normalisation, probe collapsing, differential expression."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.special import digamma, polygamma
from statsmodels.stats.multitest import multipletests

from .errors import ReproError


# --------------------------------------------------------------------------- normalisation
def quantile_normalize(X: pd.DataFrame, ties: str = "mean") -> pd.DataFrame:
    """Quantile normalisation (Bolstad). Tied values get the mean of the quantiles they span, or with
    ``ties="midrank"`` the quantile at their average rank, which is what affy/preprocessCore does."""
    if X.shape[0] == 0 or X.shape[1] == 0:
        return X.copy()
    a = X.to_numpy(float)
    mean_sorted = np.sort(a, axis=0).mean(axis=1)
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        order = np.argsort(a[:, j], kind="stable")
        sorted_col = a[order, j]
        _, inv, counts = np.unique(sorted_col, return_inverse=True, return_counts=True)
        if ties == "midrank":
            mid = np.cumsum(counts) - (counts + 1) / 2.0
            group_means = (mean_sorted[np.floor(mid).astype(int)] + mean_sorted[np.ceil(mid).astype(int)]) / 2.0
        else:
            group_means = np.bincount(inv, weights=mean_sorted) / counts
        out[order, j] = group_means[inv]
    return pd.DataFrame(out, index=X.index, columns=X.columns)


def median_normalize(X: pd.DataFrame) -> pd.DataFrame:
    """Shift each sample so all sample medians equal the global median."""
    med = X.median(axis=0)
    return X - med + med.mean()


# --------------------------------------------------------------------------- probe collapsing
def collapse_probes(X: pd.DataFrame, probe2gene: pd.Series, method: str) -> pd.DataFrame:
    """Collapse probes (rows) to genes."""
    p2g = probe2gene[probe2gene.index.isin(X.index)]
    if p2g.empty:
        raise ReproError("No probes remained after mapping to gene symbols.")
    df = X.loc[p2g.index]
    genes = p2g
    if method == "max_mean":
        best = df.mean(axis=1).fillna(-np.inf).groupby(genes).idxmax()
        out = df.loc[best.to_numpy()]
        out.index = best.index
    elif method == "max_var":
        best = df.var(axis=1).fillna(-np.inf).groupby(genes).idxmax()
        out = df.loc[best.to_numpy()]
        out.index = best.index
    elif method == "max_iqr":
        iqr = df.quantile(0.75, axis=1) - df.quantile(0.25, axis=1)
        best = iqr.fillna(-np.inf).groupby(genes).idxmax()
        out = df.loc[best.to_numpy()]
        out.index = best.index
    elif method == "first":
        keep = ~genes.duplicated(keep="first")
        out = df[keep.to_numpy()]
        out.index = genes[keep].to_numpy()
    elif method in {"mean", "median"}:
        out = getattr(df.groupby(genes.to_numpy()), method)()
    else:
        raise ReproError(f"Unknown probe_collapse method {method!r}")
    out.index = out.index.astype(str)
    return out


# --------------------------------------------------------------------------- limma-style moderation
def trigamma_inverse(x: float) -> float:
    """Inverse of the trigamma function (Newton's method, as in limma::trigammaInverse)."""
    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = polygamma(1, y)
        dif = tri * (1 - tri / x) / polygamma(2, y)
        y_new = max(float(y + dif), 1e-12)
        if abs(y_new - y) / max(y_new, 1e-12) < 1e-8:
            y = y_new
            break
        y = y_new
    return float(y)


def fit_fdist(s2: np.ndarray, df1: float) -> tuple[float, float]:
    """Estimate the prior variance s0^2 and prior df d0 (non-robust limma::fitFDist)."""
    if df1 <= 0:
        raise ReproError(f"Empirical-Bayes variance moderation requires df > 0 (got {df1}).")
    x = np.asarray(s2, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.inf, float(x[0]) if len(x) == 1 else 1.0
    med = np.median(x)
    x = np.maximum(x, 1e-5 * med if med > 0 else 1e-12)
    z = np.log(x)
    e = z - digamma(df1 / 2) + np.log(df1 / 2)
    emean = e.mean()
    evar = ((e - emean) ** 2).sum() / (len(e) - 1) - polygamma(1, df1 / 2)
    if evar > 0:
        d0 = 2 * trigamma_inverse(float(evar))
        s02 = float(np.exp(emean + digamma(d0 / 2) - np.log(d0 / 2)))
    else:
        d0, s02 = np.inf, float(np.exp(emean))
    return float(d0), s02


def moderate(s2: np.ndarray, df: float, trend: bool = False, amean: np.ndarray | None = None) -> tuple[np.ndarray, float, float, float]:
    """Empirical-Bayes shrinkage of residual variances: returns (posterior s2, total df, d0, s0^2)."""
    s2_arr = np.asarray(s2, float)
    if trend and amean is not None:
        amean_arr = np.asarray(amean, float)
        valid = np.isfinite(s2_arr) & np.isfinite(amean_arr)
        if int(valid.sum()) >= 20:
            from statsmodels.nonparametric.smoothers_lowess import lowess

            x = s2_arr[valid]
            med = np.median(x)
            x = np.maximum(x, 1e-5 * med if med > 0 else 1e-12)
            z = np.log(x)
            trend_pred = lowess(z, amean_arr[valid], frac=0.3, return_sorted=False)
            if np.all(np.isfinite(trend_pred)):
                e = (z - trend_pred) - digamma(df / 2) + np.log(df / 2)
                emean = e.mean()
                evar = ((e - emean) ** 2).sum() / (len(e) - 1) - polygamma(1, df / 2)
                if evar > 0:
                    d0 = 2 * trigamma_inverse(float(evar))
                    s02_valid = np.exp(trend_pred + emean + digamma(d0 / 2) - np.log(d0 / 2))
                else:
                    d0 = np.inf
                    s02_valid = np.exp(trend_pred + emean)
                s02_med = float(np.median(s02_valid))
                s02_vec = np.full_like(s2_arr, s02_med, dtype=float)
                s02_vec[valid] = s02_valid
                if np.isinf(d0):
                    return s02_vec, np.inf, float(d0), s02_med
                return (d0 * s02_vec + df * s2_arr) / (d0 + df), d0 + df, float(d0), s02_med
    d0, s02 = fit_fdist(s2_arr, df)
    if np.isinf(d0):
        return np.full_like(s2_arr, s02), np.inf, d0, s02
    return (d0 * s02 + df * s2_arr) / (d0 + df), d0 + df, d0, s02


def moderated_t(case: np.ndarray, ctrl: np.ndarray, trend: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """Two-group moderated t statistic with empirical-Bayes variance shrinkage."""
    n1, n2 = case.shape[1], ctrl.shape[1]
    d = n1 + n2 - 2
    diff = case.mean(axis=1) - ctrl.mean(axis=1)
    ss = ((case - case.mean(axis=1, keepdims=True)) ** 2).sum(axis=1) + (
        (ctrl - ctrl.mean(axis=1, keepdims=True)) ** 2
    ).sum(axis=1)
    s2 = ss / d
    v = 1.0 / n1 + 1.0 / n2
    amean = np.hstack([case, ctrl]).mean(axis=1) if trend else None
    s2_post, df_tot, d0, s02 = moderate(s2, d, trend=trend, amean=amean)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = diff / np.sqrt(s2_post * v)
    p = 2 * sps.t.sf(np.abs(t), df_tot)
    return t, p, {"prior_df": d0, "prior_var": s02}


def linear_model_fit(A: np.ndarray, is_case: np.ndarray, cov: np.ndarray | None, moderated: bool, trend: bool = False):
    """Per-gene OLS of expression on [1, case, covariates...]; returns (case effect, t, p).

    With subject dummies as covariates this is the paired analysis; with batch/age columns it is the
    adjusted analysis. `moderated=True` adds limma-style variance shrinkage.
    """
    n = A.shape[1]
    cols = [np.ones(n), is_case.astype(float)]
    X = np.column_stack(cols + ([cov] if cov is not None and cov.shape[1] else []))
    p = X.shape[1]
    if np.linalg.matrix_rank(X) < p:
        raise ReproError(
            "The design matrix is rank-deficient: a covariate or the pairing is perfectly confounded with the "
            "case/control label (or with another covariate). Drop or recode the covariate."
        )
    df = n - p
    if df < 2:
        raise ReproError(f"Only {df} residual degrees of freedom ({n} samples, {p} model terms); too few samples for this model.")
    Q, R = np.linalg.qr(X, mode="reduced")
    Rinv = np.linalg.solve(R, np.eye(p))
    B = (A @ Q) @ Rinv.T
    resid = A - B @ X.T
    s2 = (resid**2).sum(axis=1) / df
    v = float(np.sum(Rinv[1, :] ** 2))
    if moderated:
        amean = A.mean(axis=1) if trend else None
        s2, df_tot, _, _ = moderate(s2, df, trend=trend, amean=amean)
    else:
        df_tot = df
    with np.errstate(divide="ignore", invalid="ignore"):
        t = B[:, 1] / np.sqrt(s2 * v)
    return B[:, 1], t, 2 * sps.t.sf(np.abs(t), df_tot)


def _rowwise_lm_with_nans(A: np.ndarray, is_case: np.ndarray, cov: np.ndarray | None, moderated: bool, trend: bool):
    """Handle matrices containing partial NaNs by fitting complete rows vectorized and incomplete rows per-gene."""
    n_genes = A.shape[0]
    lfc = np.full(n_genes, np.nan)
    stat = np.full(n_genes, np.nan)
    pval = np.ones(n_genes)
    complete = ~np.isnan(A).any(axis=1)
    if complete.any():
        lfc[complete], stat[complete], pval[complete] = linear_model_fit(
            A[complete], is_case, cov, moderated=moderated, trend=trend
        )
    for i in np.flatnonzero(~complete):
        ok = ~np.isnan(A[i])
        ic = is_case[ok]
        if ic.sum() < 2 or (~ic).sum() < 2:
            continue
        sub_cov = cov[ok] if cov is not None else None
        try:
            b, t, p = linear_model_fit(A[i : i + 1, ok], ic, sub_cov, moderated=False, trend=False)
            lfc[i], stat[i], pval[i] = float(b[0]), float(t[0]), float(p[0])
        except ReproError:
            continue
    return lfc, stat, pval


# --------------------------------------------------------------------------- differential expression
def adjust_pvalues(p: np.ndarray, mtc: str) -> np.ndarray:
    """Multiple-testing correction by its spec name."""
    if mtc == "none":
        return p.copy()
    methods = {"BH": "fdr_bh", "bonferroni": "bonferroni", "holm": "holm"}
    if mtc not in methods:
        raise ReproError(f"Unknown multiple_testing {mtc!r}")
    return multipletests(p, method=methods[mtc])[1]


def differential_expression(
    X: pd.DataFrame, is_case: np.ndarray, test: str, mtc: str, covariates: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Per-gene case-vs-control table; log2FC = mean(case) - mean(control) on the log2 scale.

    With `covariates` (numeric columns, e.g. subject dummies for a paired design, batch, age) and a
    t-type test, a linear model is fitted instead and log2FC is the covariate-adjusted case effect.
    Rank-based tests ignore covariates; the caller is expected to log that.
    """
    A = X.to_numpy(float)
    if A.shape[0] == 0:
        return pd.DataFrame(
            columns=["log2FC", "mean_case", "mean_ctrl", "stat", "pvalue", "padj"],
            index=X.index,
            dtype=float,
        )
    case, ctrl = A[:, is_case], A[:, ~is_case]
    if min(case.shape[1], ctrl.shape[1]) < 2:
        raise ReproError("Need at least 2 samples in each group.")
    has_nan = bool(np.isnan(A).any())
    mc = np.nanmean(case, axis=1) if has_nan else case.mean(axis=1)
    mt = np.nanmean(ctrl, axis=1) if has_nan else ctrl.mean(axis=1)
    use_lm = covariates is not None and covariates.shape[1] > 0 and test in {"welch", "student", "limma_like", "limma_trend"}
    is_trend = test == "limma_trend"
    is_mod = test in {"limma_like", "limma_trend"}

    if use_lm:
        cov_arr = covariates.to_numpy(float)
        if has_nan:
            lfc, stat, p = _rowwise_lm_with_nans(A, is_case, cov_arr, moderated=is_mod, trend=is_trend)
            lfc = np.where(np.isfinite(lfc), lfc, mc - mt)
        else:
            lfc, stat, p = linear_model_fit(A, is_case, cov_arr, moderated=is_mod, trend=is_trend)
    elif test in {"welch", "student"}:
        res = sps.ttest_ind(case, ctrl, axis=1, equal_var=(test == "student"), nan_policy="omit" if has_nan else "propagate")
        stat, p = np.asarray(res.statistic), np.asarray(res.pvalue)
    elif is_mod:
        if has_nan:
            lfc, stat, p = _rowwise_lm_with_nans(A, is_case, None, moderated=True, trend=is_trend)
            lfc = np.where(np.isfinite(lfc), lfc, mc - mt)
        else:
            stat, p, _ = moderated_t(case, ctrl, trend=is_trend)
    elif test == "mannwhitney":
        if has_nan:
            stat = np.full(A.shape[0], np.nan)
            p = np.ones(A.shape[0])
            for i in range(A.shape[0]):
                c_ok = case[i, ~np.isnan(case[i])]
                t_ok = ctrl[i, ~np.isnan(ctrl[i])]
                if len(c_ok) >= 2 and len(t_ok) >= 2:
                    r = sps.mannwhitneyu(c_ok, t_ok, alternative="two-sided")
                    stat[i], p[i] = float(r.statistic), float(r.pvalue)
        else:
            res = sps.mannwhitneyu(case, ctrl, axis=1, alternative="two-sided")
            stat, p = np.asarray(res.statistic), np.asarray(res.pvalue)
    else:
        raise ReproError(f"Unknown test {test!r}")

    p = np.where(np.isfinite(p), p, 1.0)
    padj = adjust_pvalues(p, mtc)

    return pd.DataFrame(
        {"log2FC": lfc if use_lm else mc - mt, "mean_case": mc, "mean_ctrl": mt, "stat": stat, "pvalue": p, "padj": padj},
        index=X.index,
    )
