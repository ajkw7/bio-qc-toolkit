"""Empirical-Bayes batch correction (ComBat) and Surrogate Variable Analysis (SVA)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import norm

from .errors import ReproError


def _inv_gamma_params(batch_vars: np.ndarray) -> tuple[float, float]:
    """Method-of-moments Inverse-Gamma prior parameters (lambda, theta)."""
    v = batch_vars[np.isfinite(batch_vars) & (batch_vars > 0)]
    if v.size < 2:
        return 1.0, 1.0
    m = float(np.mean(v))
    s2 = float(np.var(v, ddof=1))
    if s2 <= 1e-12:
        return 100.0, 100.0 * m
    a = (2.0 * s2 + m * m) / s2
    b = (m * s2 + m * m * m) / s2
    return float(max(a, 1.01)), float(max(b, 1e-12))


def _it_sol(
    sdat: np.ndarray,
    g_hat: np.ndarray,
    d_hat: np.ndarray,
    g_bar: float,
    t2: float,
    a: float,
    b: float,
    mean_only: bool = False,
    conv: float = 1e-4,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Parametric Empirical-Bayes fixed-point solver (Johnson, Li & Rabinovic 2007)."""
    n_b = np.sum(np.isfinite(sdat), axis=1)
    g_old = g_hat.copy()
    d_old = np.ones_like(d_hat) if mean_only else d_hat.copy()

    if mean_only:  # sva::ComBat shrinks with n = 1 in this mode, whatever the batch size
        return (t2 * g_hat + g_bar) / (t2 + 1.0), np.ones_like(d_old)

    def post_mean(g_h: np.ndarray, d_s: np.ndarray) -> np.ndarray:
        return (t2 * n_b * g_h + d_s * g_bar) / (t2 * n_b + d_s)

    def post_var(sum2: np.ndarray) -> np.ndarray:
        return (0.5 * sum2 + b) / (0.5 * n_b + a - 1.0)

    for _ in range(max_iter):
        g_new = post_mean(g_hat, d_old)
        diff = sdat - g_new[:, None]
        sum2 = np.nansum(diff * diff, axis=1)
        d_new = np.maximum(post_var(sum2), 1e-12)
        g_change = float(np.nanmax(np.abs(g_new - g_old) / np.maximum(np.abs(g_old), 1e-12)))
        d_change = float(np.nanmax(np.abs(d_new - d_old) / np.maximum(np.abs(d_old), 1e-12)))
        g_old, d_old = g_new, d_new
        if max(g_change, d_change) < conv:
            break
    return g_old, d_old


def _int_eprior(
    sdat: np.ndarray,
    g_hat: np.ndarray,
    d_hat: np.ndarray,
    mean_only: bool = False,
    chunk: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-parametric empirical-Bayes estimator (sva's `int.eprior`).

    Each gene is weighted against every other gene's batch estimates, O(G^2) time in bounded memory.
    """
    ok = np.isfinite(sdat)
    x = np.where(ok, sdat, 0.0)
    n, sx, sxx = ok.sum(axis=1).astype(float), x.sum(axis=1), (x * x).sum(axis=1)
    log_d = np.log(d_hat)
    g_star, d_star = np.empty(len(sdat)), np.ones(len(sdat))
    for lo in range(0, len(sdat), chunk):
        rows = np.arange(lo, min(lo + chunk, len(sdat)))
        nr = n[rows, None]
        rss = sxx[rows, None] - 2.0 * g_hat * sx[rows, None] + nr * g_hat**2
        log_w = -0.5 * nr * log_d - 0.5 * rss / d_hat
        log_w[np.arange(len(rows)), rows] = -np.inf  # leave the gene itself out
        w = np.exp(log_w - log_w.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        g_star[rows] = w @ g_hat
        if not mean_only:
            d_star[rows] = w @ d_hat
    return g_star, d_star


def combat_adjust(
    X: pd.DataFrame,
    batch: pd.Series,
    mod: np.ndarray | None = None,
    parametric: bool = True,
    mean_only: bool = False,
) -> pd.DataFrame:
    """Empirical-Bayes batch adjustment (ComBat; Johnson, Li & Rabinovic 2007).

    Parameters
    ----------
    X : features x samples DataFrame (log scale).
    batch : Series indexed like X.columns giving batch labels.
    mod : optional (n_samples, k) biological design matrix to preserve.
    parametric : use parametric Normal/Inv-Gamma EB (True) or non-parametric (False).
    mean_only : adjust batch means only (automatically enabled if any batch has n < 2).
    """
    b_series = batch.loc[X.columns].astype(str)
    levels = list(dict.fromkeys(b_series.tolist()))
    if len(levels) < 2:
        return X.copy()
    if X.shape[0] == 0:
        return X.copy()

    Y = X.to_numpy(dtype=float)
    n_genes, n_samples = Y.shape
    n_batches = len(levels)
    batch_design = np.column_stack([(b_series.to_numpy() == lv).astype(float) for lv in levels])
    batch_indices = [np.flatnonzero(b_series.to_numpy() == lv) for lv in levels]
    if any(len(idx) < 2 for idx in batch_indices):
        mean_only = True

    if mod is not None and mod.size > 0:
        m_arr = np.asarray(mod, dtype=float)
        if m_arr.ndim == 1:
            m_arr = m_arr[:, None]
        # Drop any constant column to avoid rank deficiency with batch dummies.
        non_const = np.std(m_arr, axis=0) > 1e-12
        m_arr = m_arr[:, non_const]
        design = np.column_stack([batch_design, m_arr]) if m_arr.shape[1] > 0 else batch_design
    else:
        m_arr = np.zeros((n_samples, 0), dtype=float)
        design = batch_design

    # Fit batch + biological effects via OLS (least squares handles near-collinearity safely).
    b_hat, *_ = np.linalg.lstsq(design, Y.T, rcond=None)  # (p, n_genes)
    b_hat = b_hat.T  # (n_genes, p)
    n_per_batch = batch_design.sum(axis=0)
    grand_mean = (b_hat[:, :n_batches] @ n_per_batch) / float(n_samples)
    fitted = b_hat @ design.T
    var_pooled = np.mean((Y - fitted) ** 2, axis=1)
    sd_pooled = np.sqrt(np.maximum(var_pooled, 1e-12))

    # Preserve biological effect during standardization.
    stand_mean = np.repeat(grand_mean[:, None], n_samples, axis=1)
    if m_arr.shape[1] > 0:
        mod_effect = b_hat[:, n_batches:] @ m_arr.T
        stand_mean = stand_mean + mod_effect
    s_data = (Y - stand_mean) / sd_pooled[:, None]

    # Estimate location (gamma_hat) and scale (delta_hat) per batch.
    gamma_hat = np.zeros((n_batches, n_genes), dtype=float)
    delta_hat = np.ones((n_batches, n_genes), dtype=float)
    for bi, idx in enumerate(batch_indices):
        sub = s_data[:, idx]
        gamma_hat[bi] = np.nanmean(sub, axis=1)
        if not mean_only and len(idx) >= 2:
            delta_hat[bi] = np.maximum(np.nanvar(sub, axis=1, ddof=1), 1e-12)

    gamma_star = np.zeros_like(gamma_hat)
    delta_star = np.ones_like(delta_hat)
    for bi, idx in enumerate(batch_indices):
        sub = s_data[:, idx]
        if parametric:
            g_bar = float(np.nanmean(gamma_hat[bi]))
            t2 = float(max(np.nanvar(gamma_hat[bi], ddof=1), 1e-12))
            a, b = _inv_gamma_params(delta_hat[bi])
            gs, ds = _it_sol(sub, gamma_hat[bi], delta_hat[bi], g_bar, t2, a, b, mean_only=mean_only)
        else:
            gs, ds = _int_eprior(sub, gamma_hat[bi], delta_hat[bi], mean_only=mean_only)
        gamma_star[bi] = gs
        delta_star[bi] = 1.0 if mean_only else np.maximum(ds, 1e-12)

    bayes_data = s_data.copy()
    for bi, idx in enumerate(batch_indices):
        scale = 1.0 if mean_only else np.sqrt(delta_star[bi])[:, None]
        bayes_data[:, idx] = (s_data[:, idx] - gamma_star[bi][:, None]) / scale

    adjusted = bayes_data * sd_pooled[:, None] + stand_mean
    # Keep constant genes unchanged to avoid numerical drift.
    const_mask = var_pooled < 1e-12
    if const_mask.any():
        adjusted[const_mask] = Y[const_mask]
    return pd.DataFrame(adjusted, index=X.index, columns=X.columns)


def _residualize_matrix(Y: np.ndarray, X_design: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(X_design, Y.T, rcond=None)
    return Y - (X_design @ coef).T


def _f_pvalue(Y: np.ndarray, full: np.ndarray, reduced: np.ndarray) -> np.ndarray:
    """Per-gene F-test p-values of nested linear models."""
    df1 = full.shape[1] - reduced.shape[1]
    df2 = Y.shape[1] - full.shape[1]
    rss1 = np.sum(_residualize_matrix(Y, full) ** 2, axis=1)
    rss0 = np.sum(_residualize_matrix(Y, reduced) ** 2, axis=1)
    f_stat = (rss0 - rss1) / df1 / np.maximum(rss1 / df2, 1e-300)
    return f_dist.sf(np.maximum(f_stat, 0.0), df1, df2)


def _local_fdr(p: np.ndarray, lam: float = 0.8, adjust: float = 1.5, eps: float = 1e-8) -> np.ndarray:
    """Local false discovery rate from a probit-scale density estimate (sva's `edge.lfdr`)."""
    pi0 = min(float(np.mean(p >= lam)) / (1.0 - lam), 1.0)
    z = norm.ppf(np.clip(p, eps, 1.0 - eps))
    sd = float(np.std(z, ddof=1))
    iqr = float(np.subtract(*np.percentile(z, [75, 25]))) / 1.34
    spread = min(sd, iqr) if iqr > 0 else sd
    if spread <= 0:
        return np.full_like(p, pi0)
    bw = adjust * 0.9 * spread * len(z) ** -0.2  # R's bw.nrd0
    grid = np.linspace(z.min() - 3 * bw, z.max() + 3 * bw, 512)
    kernel = norm.pdf((grid[:, None] - z[None, :]) / bw) if len(z) <= 2000 else None
    if kernel is not None:
        dens = kernel.mean(axis=1) / bw
    else:  # bin first: direct evaluation is grid x genes
        counts, edges = np.histogram(z, bins=2000)
        mids = 0.5 * (edges[1:] + edges[:-1])
        dens = norm.pdf((grid[:, None] - mids[None, :]) / bw) @ counts / (len(z) * bw)
    lfdr = np.minimum(pi0 * norm.pdf(z) / np.maximum(np.interp(z, grid, dens), 1e-300), 1.0)
    order = np.argsort(p, kind="stable")
    out = np.empty_like(lfdr)
    out[order] = np.maximum.accumulate(lfdr[order])
    return out


def _estimate_num_sv(
    Y: np.ndarray,
    mod: np.ndarray,
    n_perm: int = 20,
    seed: int = 0,
    max_sv: int = 10,
) -> int:
    """Buja & Eyuboglu parallel-analysis permutation test for the number of SVs."""
    n_genes, n_samples = Y.shape
    df_resid = n_samples - np.linalg.matrix_rank(mod)
    limit = max(0, min(df_resid - 2, max_sv))
    if limit == 0 or n_genes < 4:
        return 0

    R = _residualize_matrix(Y, mod)
    s_obs = np.linalg.svd(R, compute_uv=False)
    e_obs = (s_obs ** 2) / max(float(np.sum(s_obs ** 2)), 1e-12)

    rng = np.random.default_rng(seed)
    null_fracs = np.zeros((n_perm, len(e_obs)), dtype=float)
    for p in range(n_perm):
        R_perm = R.copy()
        for g in range(n_genes):
            rng.shuffle(R_perm[g])
        R_perm = _residualize_matrix(R_perm, mod)
        sp = np.linalg.svd(R_perm, compute_uv=False)
        null_fracs[p] = (sp ** 2) / max(float(np.sum(sp ** 2)), 1e-12)

    n_sv = 0
    for k in range(min(limit, len(e_obs))):
        pval = (float(np.sum(null_fracs[:, k] >= e_obs[k])) + 1.0) / (n_perm + 1.0)
        if pval < 0.05:
            n_sv += 1
        else:
            break
    return n_sv


def estimate_sv(
    X: pd.DataFrame,
    is_case: np.ndarray,
    cov: np.ndarray | None = None,
    n_sv: int | str = "auto",
    n_perm: int = 20,
    seed: int = 0,
    n_iter: int = 5,
) -> pd.DataFrame:
    """Iteratively Re-Weighted Surrogate Variable Analysis (Leek & Storey 2007/2008).

    Returns a DataFrame indexed like `X.columns` with columns `SV1..SVk` (empty if `k == 0`).
    """
    n_genes, n_samples = X.shape
    ic = np.asarray(is_case, dtype=float)
    cols_full = [np.ones(n_samples), ic]
    cols_null = [np.ones(n_samples)]
    if cov is not None and cov.size > 0:
        c_arr = np.asarray(cov, dtype=float)
        if c_arr.ndim == 1:
            c_arr = c_arr[:, None]
        cols_full.append(c_arr)
        cols_null.append(c_arr)
    mod = np.column_stack(cols_full)
    mod0 = np.column_stack(cols_null)

    Y = X.to_numpy(dtype=float)
    if np.isnan(Y).any():
        row_means = np.nanmean(Y, axis=1)
        inds = np.where(np.isnan(Y))
        Y = Y.copy()
        Y[inds] = np.take(row_means, inds[0])

    if n_sv == "auto":
        k = _estimate_num_sv(Y, mod, n_perm=n_perm, seed=seed)
    else:
        k = int(n_sv)
        if k < 0:
            raise ReproError(f"n_sv must be >= 0 or 'auto', got {n_sv!r}")
        max_k = max(0, n_samples - int(np.linalg.matrix_rank(mod)) - 1)
        k = min(k, max_k)

    if k == 0 or n_genes < 3:
        return pd.DataFrame(index=X.columns)

    R = _residualize_matrix(Y, mod)
    _, _, vt = np.linalg.svd(R, full_matrices=False)
    sv = vt[:k].T  # (n_samples, k)
    for _ in range(max(1, n_iter)):
        # Weight = P(gene is driven by the latent factors) * P(it is not driven by the condition).
        null = np.column_stack([mod0, sv])
        p_cond = _f_pvalue(Y, np.column_stack([mod, sv]), null)
        p_latent = _f_pvalue(Y, null, mod0)
        weights = (1.0 - _local_fdr(p_latent)) * _local_fdr(p_cond)
        Y_w = Y * weights[:, None]
        if not np.any(Y_w):
            break
        _, _, vt = np.linalg.svd(Y_w - Y_w.mean(axis=1, keepdims=True), full_matrices=False)
        sv = vt[:k].T
    return pd.DataFrame(sv, index=X.columns, columns=[f"SV{i + 1}" for i in range(k)])
