"""Statistical checks for microplate layouts and positional artefacts.

Design notes
------------
* Every check works on *within-condition residuals*: each well is compared with the median of the wells
  that share its condition (or with the plate median if no conditions are given). That removes real
  treatment differences so what is left is noise plus positional artefacts.
  Residuals are log-ratios ln(value / condition median) when non-blank wells are positive, otherwise additive.
* Effect sizes are expressed in units of a robust *local* noise estimate (differences between
  neighbouring wells), so "d = 2" means "twice the well-to-well noise".
* A check only reports warn/fail when it is BOTH statistically significant (p < alpha) AND large
  enough to matter (effect-size threshold). With 384 wells a 0.5 % edge effect can be "significant";
  nobody needs to be told about it.
* Randomisation tests use permutation nulls, so they make no distributional assumptions.
* Limitation: if conditions are aligned with position (blocked layouts) the residual approach has
  almost no power to see positional artefacts, because condition medians absorb them. The randomisation
  check flags exactly that situation.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .geometry import PlateFormat, neighbour_edges, row_letters, well_name
from .io import canonical_role, is_control

STATUS_RANK = {"skip": 0, "info": 0, "pass": 1, "warn": 2, "fail": 3}


@dataclass
class Thresholds:
    alpha: float = 0.01
    n_perm: int = 999
    min_wells: int = 48            # below this, spatial checks are skipped
    min_group: int = 3             # conditions with fewer wells cannot be residualised
    edge_d_warn: float = 0.5
    edge_d_fail: float = 1.0
    drift_warn: float = 1.0        # plate-wide linear drift, in noise SDs, first to last row/col
    drift_fail: float = 2.0
    eps2_warn: float = 0.06        # Kruskal-Wallis epsilon^2 (0.06 ~ "medium")
    eps2_fail: float = 0.14        # ("large")
    moran_warn: float = 0.10
    moran_fail: float = 0.25
    hotspot_d_warn: float = 0.5    # window-mean offset in noise SDs
    hotspot_d_fail: float = 1.0
    assoc_v_fail: float = 0.40     # chance-corrected Cramer's V for condition vs position
    join_excess_warn: float = 0.05  # extra fraction of same-condition neighbours vs chance
    join_excess_fail: float = 0.25
    zprime_warn: float = 0.5
    zprime_fail: float = 0.0
    seed: int = 12345


def _json_safe(v):
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    return v


@dataclass
class CheckResult:
    name: str
    status: str
    summary: str
    stats: dict = field(default_factory=dict)
    p_value: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stats"] = {k: _json_safe(v) for k, v in d["stats"].items()}
        d["p_value"] = _json_safe(d["p_value"]) if d["p_value"] is not None else None
        return d


def worst(results: list[CheckResult]) -> str:
    r = max((STATUS_RANK[x.status] for x in results), default=1)
    return {0: "skip", 1: "pass", 2: "warn", 3: "fail"}[r]


# ----------------------------------------------------------------------------------------------
# residuals and noise
# ----------------------------------------------------------------------------------------------

def residualise(d: pd.DataFrame, th: Thresholds) -> tuple[pd.DataFrame, dict]:
    """Within-condition residuals. Returns the wells that could be residualised plus metadata."""
    d = d.reset_index(drop=True)
    has_cond = "condition" in d.columns and d["condition"].notna().sum() > 0
    if has_cond:
        g = d["condition"].astype(str).where(d["condition"].notna(), "__none__")
        size = g.map(g.value_counts())
        keep = (size >= th.min_group) & (g != "__none__")
        med = d["value"].groupby(g).transform("median")
    else:
        keep = pd.Series(True, index=d.index)
        med = pd.Series(d["value"].median(), index=d.index)
    used = d[keep].copy()
    used["_med"] = med[keep]
    n_dropped = int((~keep).sum())

    if "role" in used.columns:
        is_blank = canonical_role(used["role"]) == "blank"
    else:
        is_blank = pd.Series(False, index=used.index)
    non_blank = used[~is_blank] if (~is_blank).any() else used
    ratio = bool(len(non_blank) > 0 and (non_blank["_med"] > 0).all() and (non_blank["value"] > 0).all())

    if ratio:
        pos_mask = (used["_med"] > 0) & (used["value"] > 0)
        n_dropped += int((~pos_mask).sum())
        used = used[pos_mask].copy()
        used["resid"] = np.log(used["value"] / used["_med"])
        scale_note = "log-ratio (ln(value / condition median))"
        scale = "log"
    else:
        used["resid"] = used["value"] - used["_med"]
        scale_note = "additive (value - condition median)"
        scale = "additive"

    typical = float(np.median(np.abs(used["_med"]))) if len(used) else 1.0
    return used.reset_index(drop=True), {
        "ratio": ratio,
        "scale": scale,
        "typical": typical,
        "note": scale_note,
        "n_dropped": n_dropped,
        "has_conditions": has_cond,
    }


def local_sigma(used: pd.DataFrame) -> float:
    """Robust noise SD from differences between rook-adjacent wells (insensitive to smooth gradients)."""
    e = neighbour_edges(used["row"].to_numpy(), used["col"].to_numpy())
    r = used["resid"].to_numpy()
    if len(e) >= 10:
        diff = r[e[:, 0]] - r[e[:, 1]]
        s = 1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2)
        if s > 0:
            return float(s)
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    if s > 0:
        return float(s)
    s = float(np.std(r))
    return s if s > 0 else 1.0


def _fmt_pct(x: float, ratio: bool, typical: float) -> float:
    if ratio:
        return float(100.0 * np.expm1(x))
    return float(100.0 * x / typical) if typical else float("nan")


def _status(p: float, effect: float, warn: float, fail: float, alpha: float) -> str:
    if p < alpha and effect >= fail:
        return "fail"
    if p < alpha and effect >= warn:
        return "warn"
    return "pass"


def _rb(u: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation from a Mann-Whitney U (for sample 1)."""
    return 2 * u / (n1 * n2) - 1


def _huber_ols(X: np.ndarray, y: np.ndarray, k: float = 1.345, max_iter: int = 15):
    """Huber IRLS regression for outlier resistance without losing Gaussian efficiency."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(max_iter):
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        if s <= 1e-12:
            break
        w = np.minimum(1.0, (k * s) / np.maximum(np.abs(r), 1e-12))
        sw = np.sqrt(w)
        beta_new, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        if np.max(np.abs(beta_new - beta)) < 1e-8 * (1.0 + np.max(np.abs(beta))):
            beta = beta_new
            break
        beta = beta_new
    res = y - X @ beta
    s = 1.4826 * np.median(np.abs(res - np.median(res)))
    dof = max(len(y) - X.shape[1], 1)
    if s > 1e-12:
        psi = np.clip(res, -k * s, k * s)
        m = max(float((np.abs(res) <= k * s).mean()), 0.2)
        s2 = (float(psi @ psi) / dof) / (m * m)
    else:
        s2 = float(res @ res) / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, se, res, dof


def _plane_fit(used: pd.DataFrame):
    """Robust Huber OLS of residual on row and column index. Returns (beta, se, resid_after_plane, dof)."""
    X = np.column_stack([np.ones(len(used)), used["row"], used["col"]]).astype(float)
    y = used["resid"].to_numpy()
    return _huber_ols(X, y)


# ----------------------------------------------------------------------------------------------
# positional-artefact checks
# ----------------------------------------------------------------------------------------------

def check_edge(used, sigma, meta, th) -> CheckResult:
    edge = used.loc[used["ring"] == 0, "resid"].to_numpy()
    inner = used.loc[used["ring"] >= 2, "resid"].to_numpy() if (used["ring"] >= 2).sum() >= 8 else used.loc[used["ring"] >= 1, "resid"].to_numpy()
    if len(edge) < 8 or len(inner) < 8:
        return CheckResult("edge_effect", "skip", "too few edge or interior wells with replicate conditions")
    ref_med = float(np.median(inner))
    diff = float(np.median(edge) - ref_med)
    d = diff / sigma
    p = float(stats.mannwhitneyu(edge, inner, alternative="two-sided").pvalue)
    pct = _fmt_pct(diff, meta["ratio"], meta["typical"])
    rings = used.groupby("ring")["resid"].median()
    prof = {f"ring{int(k)}_median_pct": _fmt_pct(float(v - ref_med), meta["ratio"], meta["typical"])
            for k, v in rings.items() if k <= 3}
    corners = used.loc[used["is_corner"], "resid"]
    status = _status(p, abs(d), th.edge_d_warn, th.edge_d_fail, th.alpha)
    word = "higher" if diff > 0 else "lower"
    if status == "pass":
        summary = f"no edge effect (edge {pct:+.1f}% vs interior, d={d:+.2f}, p={p:.2g})"
    else:
        summary = f"edge wells read {abs(pct):.1f}% {word} than interior (d={d:+.2f}, p={p:.2g})"
    return CheckResult("edge_effect", status, summary,
                       {"edge_minus_interior_pct": pct, "d": d, "n_edge": len(edge), "n_interior": len(inner),
                        "corner_median_pct": _fmt_pct(float(corners.median() - ref_med), meta["ratio"],
                                                      meta["typical"]) if len(corners) else None, **prof}, p)


def check_gradient(used, sigma, meta, th):
    """Linear row/column drift and what is left of row/column structure after removing it."""
    inner = used[used["ring"] >= 1] if (used["ring"] >= 1).sum() >= 24 else used
    n_r, n_c = inner["row"].nunique(), inner["col"].nunique()
    if len(inner) < 24 or n_r < 3 or n_c < 3:
        sk = CheckResult("gradient", "skip", "too few interior wells")
        return sk, CheckResult("row_col_effect", "skip", "too few interior wells")
    beta, se, res, dof = _plane_fit(inner)
    out, worst_drift, worst_p, worst_axis = {}, 0.0, 1.0, ""
    for k, (name, span) in enumerate((("row", n_r - 1), ("col", n_c - 1)), start=1):
        t = beta[k] / se[k] if se[k] and np.isfinite(se[k]) else 0.0
        p = float(2 * stats.t.sf(abs(t), dof))
        drift = beta[k] * span / sigma
        out[f"{name}_drift_pct"] = _fmt_pct(beta[k] * span, meta["ratio"], meta["typical"])
        out[f"{name}_drift_sd"] = drift
        out[f"{name}_p"] = p
        if abs(drift) > abs(worst_drift) or (not worst_axis):
            worst_drift, worst_p, worst_axis = drift, p, name
    status = "pass"
    for name in ("row", "col"):
        s = _status(out[f"{name}_p"], abs(out[f"{name}_drift_sd"]), th.drift_warn, th.drift_fail, th.alpha)
        if STATUS_RANK[s] > STATUS_RANK[status]:
            status = s
    parts = [f"{n}: {out[f'{n}_drift_pct']:+.1f}% across plate (p={out[f'{n}_p']:.2g})" for n in ("row", "col")]
    summary = ("plate-wide linear drift - " if status != "pass" else "no linear drift - ") + "; ".join(parts)
    grad = CheckResult("gradient", status, summary, out, worst_p)

    # non-linear row / column structure (e.g. one bad channel, a streak) after the plane is removed
    inner = inner.assign(res_plane=res)
    inner["res_plane"] -= inner.groupby("subgrid")["res_plane"].transform("median")   # interleave is reported separately
    best = None
    stat_out = {}
    for axis in ("row", "col"):
        groups = [g["res_plane"].to_numpy() for _, g in inner.groupby(axis) if len(g) >= 2]
        if len(groups) < 3:
            continue
        if np.ptp(np.concatenate(groups)) == 0:
            H, p = 0.0, 1.0
        else:
            H, p = stats.kruskal(*groups)
        n, k = sum(len(g) for g in groups), len(groups)
        eps2 = max(0.0, (H - k + 1) / (n - k))
        stat_out[f"{axis}_eps2"], stat_out[f"{axis}_p"] = float(eps2), float(p)
        s = _status(p, eps2, th.eps2_warn, th.eps2_fail, th.alpha)
        if best is None or STATUS_RANK[s] > STATUS_RANK[best[0]]:
            best = (s, axis, eps2, p)
    if best is None:
        return grad, CheckResult("row_col_effect", "skip", "not enough rows/columns")
    s, axis, eps2, p = best
    if s == "pass":
        msg = "no row/column structure beyond the linear trend"
    else:
        med = inner.groupby(axis)["res_plane"].median()
        worst_idx = med.abs().idxmax()
        label = row_letters(int(worst_idx)) if axis == "row" else str(int(worst_idx) + 1)
        msg = (f"{axis}s differ beyond a linear trend (eps2={eps2:.2f}, p={p:.2g}); "
               f"{axis} {label} is the most deviant ({_fmt_pct(float(med[worst_idx]), meta['ratio'], meta['typical']):+.1f}%)")
    return grad, CheckResult("row_col_effect", s, msg, stat_out, p)


def check_interleave(used, sigma, meta, th) -> CheckResult:
    inner = used[used["ring"] >= 1] if (used["ring"] >= 1).sum() >= 24 else used
    if len(inner) < 40:
        return CheckResult("interleave", "skip", "too few wells")
    _, _, res, _ = _plane_fit(inner)
    inner = inner.assign(res_plane=res)
    groups = {int(k): g["res_plane"].to_numpy() for k, g in inner.groupby("subgrid") if len(g) >= 4}
    if len(groups) < 4:
        return CheckResult("interleave", "skip", "sub-grids too sparse")
    if np.ptp(np.concatenate(list(groups.values()))) == 0:
        H, p = 0.0, 1.0
    else:
        H, p = stats.kruskal(*groups.values())
    n, k = sum(len(g) for g in groups.values()), len(groups)
    eps2 = max(0.0, (H - k + 1) / (n - k))
    meds = {k: float(np.median(v)) for k, v in groups.items()}
    status = _status(p, eps2, th.eps2_warn, th.eps2_fail, th.alpha)
    names = {0: "even row/even col", 1: "even row/odd col", 2: "odd row/even col", 3: "odd row/odd col"}
    if status == "pass":
        msg = f"4 interleaved sub-grids agree (eps2={eps2:.2f}, p={p:.2g})"
    else:
        hi, lo = max(meds, key=meds.get), min(meds, key=meds.get)
        gap = _fmt_pct(meds[hi] - meds[lo], meta["ratio"], meta["typical"])
        msg = (f"interleaved sub-grids differ (eps2={eps2:.2f}, p={p:.2g}): {names[hi]} wells run {gap:.1f}% "
               f"above {names[lo]} wells - typical of a 96-tip head stamping a 384 plate or alternate-tip errors")
    return CheckResult("interleave", status, msg, {"eps2": eps2, **{f"subgrid{k}_median": v for k, v in meds.items()}}, float(p))


def _perm_matrix(n: int, n_perm: int, rng) -> np.ndarray:
    return rng.random((n_perm, n)).argsort(axis=1)


def _detrend_matrix(used: pd.DataFrame, edge: bool = True, plane: bool = True) -> np.ndarray:
    cols = [np.ones(len(used))]
    if edge:
        cols += [(used["ring"] == 0).to_numpy(float), (used["ring"] == 1).to_numpy(float)]
    if plane:
        cols += [used["row"].to_numpy(float), used["col"].to_numpy(float)]
    return np.column_stack(cols)


def _detrend(used: pd.DataFrame, edge: bool = True, plane: bool = True) -> np.ndarray:
    """Residuals after robustly removing only the positional terms that were actually detected."""
    X = _detrend_matrix(used, edge, plane)
    y = used["resid"].to_numpy()
    _, _, res, _ = _huber_ols(X, y)
    return res


def check_clusters(used, sigma, meta, th, rng, edge=True, plane=True) -> CheckResult:
    """Moran's I on residuals after removing the edge offset and the plane (patches, hot spots, bowls)."""
    n = len(used)
    z = _detrend(used, edge, plane)
    z = z - z.mean()
    e = neighbour_edges(used["row"].to_numpy(), used["col"].to_numpy())
    if len(e) < 20 or not np.any(z):
        return CheckResult("spatial_clusters", "skip", "too few neighbouring wells")
    m, ss = len(e), float(z @ z)
    obs = n * float((z[e[:, 0]] * z[e[:, 1]]).sum()) / (m * ss)
    perms = _perm_matrix(n, th.n_perm, rng)
    zp = z[perms]
    null = n * (zp[:, e[:, 0]] * zp[:, e[:, 1]]).sum(axis=1) / (m * ss)
    p = float((1 + (null >= obs).sum()) / (th.n_perm + 1))
    null_std = float(null.std())
    zscore = float((obs - null.mean()) / null_std) if null_std > 0 else 0.0
    status = _status(p, obs, th.moran_warn, th.moran_fail, th.alpha)
    msg = (f"neighbouring wells are correlated after removing edge and linear trend (Moran I={obs:.2f}, p={p:.2g}) "
           "- patches, hot spots or curved gradients" if status != "pass"
           else f"no spatial clustering beyond edge/gradient (Moran I={obs:.2f}, p={p:.2g})")
    return CheckResult("spatial_clusters", status, msg, {"moran_I": obs, "z": zscore}, p)


def _box_sums_batch(grids: np.ndarray, k: int) -> np.ndarray:
    """2D prefix-sum box filter equivalent to mode='same' with an all-ones (k, k) kernel."""
    b, r_dim, c_dim = grids.shape
    pad = k // 2
    padded = np.pad(grids, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    cs = np.zeros((b, r_dim + 2 * pad + 1, c_dim + 2 * pad + 1), dtype=float)
    cs[:, 1:, 1:] = np.cumsum(np.cumsum(padded, axis=1), axis=2)
    return (
        cs[:, k:k + r_dim, k:k + c_dim]
        - cs[:, :r_dim, k:k + c_dim]
        - cs[:, k:k + r_dim, :c_dim]
        + cs[:, :r_dim, :c_dim]
    )


def check_hotspot(used, sigma, meta, th, rng, fmt: PlateFormat, edge=True, plane=True) -> CheckResult:
    """Scan statistic for a localised patch: largest windowed mean of the residuals (3x3 and 5x5 windows),
    in units of the local noise SD, compared with the null distribution of the same maximum under projected
    Gaussian noise, so scanning many windows and detrending degrees of freedom are paid for."""
    n = len(used)
    X = _detrend_matrix(used, edge, plane)
    y = used["resid"].to_numpy()
    _, _, z, _ = _huber_ols(X, y)
    r, c = used["row"].to_numpy(), used["col"].to_numpy()
    mask = np.zeros((fmt.n_rows, fmt.n_cols), dtype=float)
    mask[r, c] = 1.0
    ks = (3, 5)
    counts = [_box_sums_batch(mask[None, ...], k)[0] for k in ks]
    valid = [cnt >= 0.6 * (k * k) for cnt, k in zip(counts, ks)]
    if not any(v.any() for v in valid):
        return CheckResult("hot_spot", "skip", "plate too sparse for window scan")

    def scan_batch(vals_batch: np.ndarray):
        b = vals_batch.shape[0]
        grids = np.zeros((b, fmt.n_rows, fmt.n_cols), dtype=float)
        grids[:, r, c] = vals_batch
        best_stat = np.zeros(b, dtype=float)
        best_where = np.zeros((b, 2), dtype=int)
        best_mean = np.zeros(b, dtype=float)
        for k, cnt, ok in zip(ks, counts, valid):
            if not ok.any():
                continue
            sums = _box_sums_batch(grids, k)
            avg = np.divide(sums, cnt[None, ...], out=np.zeros_like(sums), where=cnt[None, ...] > 0)
            stat = np.where(ok[None, ...], np.abs(avg) * np.sqrt(cnt[None, ...]) / sigma, 0.0)
            flat_idx = np.argmax(stat.reshape(b, -1), axis=1)
            rr, cc = np.unravel_index(flat_idx, (fmt.n_rows, fmt.n_cols))
            s_max = stat[np.arange(b), rr, cc]
            better = s_max > best_stat
            if better.any():
                best_stat[better] = s_max[better]
                best_where[better, 0] = rr[better]
                best_where[better, 1] = cc[better]
                best_mean[better] = avg[np.arange(b)[better], rr[better], cc[better]]
        return best_stat, best_where, best_mean

    obs_s, obs_w, obs_m = scan_batch(z[None, :])
    obs, where, mean = float(obs_s[0]), (int(obs_w[0, 0]), int(obs_w[0, 1])), float(obs_m[0])

    # Orthonormal basis of detrending subspace so simulated null noise pays the same projection df
    Q, _ = np.linalg.qr(X, mode="reduced")
    null = np.empty(th.n_perm, dtype=float)
    batch = 256
    for start in range(0, th.n_perm, batch):
        end = min(start + batch, th.n_perm)
        Z = rng.normal(0.0, sigma, size=(end - start, n))
        Z -= (Z @ Q) @ Q.T
        null[start:end] = scan_batch(Z)[0]

    p = float((1 + (null >= obs).sum()) / (th.n_perm + 1))
    d = abs(mean) / sigma
    pct = _fmt_pct(mean, meta["ratio"], meta["typical"])
    status = _status(p, d, th.hotspot_d_warn, th.hotspot_d_fail, th.alpha)
    loc = well_name(where[0], where[1])
    if status == "pass":
        msg = f"no localised patch (strongest window near {loc}: {pct:+.1f}%, p={p:.2g})"
    else:
        msg = (f"localised patch around {loc}: neighbouring wells read {abs(pct):.1f}% "
               f"{'higher' if mean > 0 else 'lower'} than expected (d={d:+.2f}, p={p:.2g})")
    return CheckResult("hot_spot", status, msg, {"centre": loc, "window_mean_pct": pct, "d": d, "scan_z": obs}, p)


# ----------------------------------------------------------------------------------------------
# layout / randomisation checks
# ----------------------------------------------------------------------------------------------

def _codes(s: pd.Series) -> np.ndarray:
    return pd.factorize(s)[0]


def _chi2_perm(factor: np.ndarray, label: np.ndarray, n_perm: int, rng):
    n = len(label)
    R, K = factor.max() + 1, label.max() + 1
    G = np.zeros((n, R)); G[np.arange(n), factor] = 1
    L = np.zeros((n, K)); L[np.arange(n), label] = 1
    E = np.outer(G.sum(0), L.sum(0)) / n

    def stat(Lp):
        C = G.T @ Lp
        return float(((C - E) ** 2 / E).sum())

    obs = stat(L)
    null = np.array([stat(L[rng.permutation(n)]) for _ in range(n_perm)])
    p = float((1 + (null >= obs).sum()) / (n_perm + 1))
    v_adj = float(np.sqrt(max(0.0, obs - null.mean()) / (n * max(min(R - 1, K - 1), 1))))
    return obs, p, v_adj


def check_randomisation(d: pd.DataFrame, th: Thresholds, rng) -> list[CheckResult]:
    """Is the arrangement of conditions on the plate plausibly random? (needs a `condition` column)"""
    if "condition" not in d.columns or d["condition"].nunique() < 2:
        return [CheckResult("randomisation", "info", "no condition labels supplied - layout randomisation cannot be assessed")]
    d = d[d["condition"].notna()].reset_index(drop=True)
    if len(d) < 24:
        return [CheckResult("randomisation", "skip", "too few labelled wells")]
    lab = _codes(d["condition"])
    results = []
    worst_assoc = ("pass", 0.0)
    detail = {}
    for name, fac in (("row", d["row"].to_numpy()), ("column", d["col"].to_numpy()),
                      ("edge/interior", d["is_edge"].astype(int).to_numpy())):
        f = pd.factorize(pd.Series(fac))[0]
        if f.max() < 1:
            continue
        chi, p, v = _chi2_perm(f, lab, th.n_perm, rng)
        s = "fail" if (p < th.alpha and v >= th.assoc_v_fail) else "warn" if p < th.alpha else "pass"
        detail[name] = (s, p, v)
        if STATUS_RANK[s] > STATUS_RANK[worst_assoc[0]]:
            worst_assoc = (s, v)
    bad = [f"{k} (V={v:.2f}, p={p:.2g})" for k, (s, p, v) in detail.items() if s != "pass"]
    status = worst_assoc[0]
    summary = (f"conditions are not spread evenly across: {', '.join(bad)}" if bad
               else "conditions are spread across rows, columns and edge/interior as chance would")
    stats_out = {f"{k}_V": v for k, (s, p, v) in detail.items()}
    stats_out.update({f"{k}_p": p for k, (s, p, v) in detail.items()})
    min_p = min((p for _, p, _ in detail.values()), default=None)
    results.append(CheckResult("randomisation_position", status, summary, stats_out, min_p))

    # clustering of identical conditions among neighbours
    e = neighbour_edges(d["row"].to_numpy(), d["col"].to_numpy())
    if len(e) >= 20:
        n, m = len(d), len(e)
        obs = float((lab[e[:, 0]] == lab[e[:, 1]]).sum())
        perms = _perm_matrix(n, th.n_perm, rng)
        lp = lab[perms]
        null = (lp[:, e[:, 0]] == lp[:, e[:, 1]]).sum(axis=1)
        p = float((1 + (null >= obs).sum()) / (th.n_perm + 1))
        excess = (obs - null.mean()) / m
        status = _status(p, excess, th.join_excess_warn, th.join_excess_fail, th.alpha)
        if status == "pass":
            msg = f"same-condition wells touch about as often as chance ({100 * obs / m:.0f}% of neighbour pairs, p={p:.2g})"
        else:
            msg = (f"{100 * obs / m:.0f}% of neighbouring wells share a condition vs {100 * null.mean() / m:.0f}% expected "
                   f"by chance (p={p:.2g}) - conditions are clustered / blocked")
        results.append(CheckResult("randomisation_clustering", status, msg,
                                   {"same_neighbour_pct": 100 * obs / m, "expected_pct": 100 * float(null.mean()) / m}, p))
    return results


def _zprime(p: pd.Series, n: pd.Series) -> float:
    gap = abs(float(p.mean()) - float(n.mean()))
    return float(1 - 3 * (float(p.std()) + float(n.std())) / gap) if gap > 0 else float("-inf")


def _zprime_robust(p: pd.Series, n: pd.Series) -> float:
    p_med, n_med = float(p.median()), float(n.median())
    p_mad = 1.4826 * float(np.median(np.abs(p - p_med)))
    n_mad = 1.4826 * float(np.median(np.abs(n - n_med)))
    gap = abs(p_med - n_med)
    return float(1 - 3 * (p_mad + n_mad) / gap) if gap > 0 else float("-inf")


def check_controls(d: pd.DataFrame, th: Thresholds, edge_flagged: bool, rng=None) -> list[CheckResult]:
    if "role" not in d.columns:
        return [CheckResult("control_placement", "info", "no role column - control placement not assessed")]
    c = d[is_control(d["role"])]
    if len(c) < 4:
        return [CheckResult("control_placement", "info", f"only {len(c)} control wells - placement not assessed")]
    rng = rng or np.random.default_rng(th.seed)
    n_r, n_c = d["row"].nunique(), d["col"].nunique()
    all_r = d["row"].to_numpy()
    all_c = d["col"].to_numpy()
    issues, status = [], "pass"

    def bump(s):
        nonlocal status
        if STATUS_RANK[s] > STATUS_RANK[status]:
            status = s

    edge_frac = float(c["is_edge"].mean())
    plate_edge = float(d["is_edge"].mean())
    if edge_frac >= 0.9 and plate_edge < 0.9:
        issues.append(f"{100 * edge_frac:.0f}% of control wells sit on the outer ring, where edge effects are worst"
                      " - they cannot report on the interior")
        bump("fail" if edge_flagged else "warn")

    roles = canonical_role(c["role"])
    for rname, g in c.groupby(roles):
        if len(g) < 4:
            continue
        if g["row"].nunique() == 1 or g["col"].nunique() == 1:
            axis = "row" if g["row"].nunique() == 1 else "column"
            issues.append(f"all '{rname}' controls are in a single {axis}")
            bump("fail")
        else:
            r_span = int(g["row"].max() - g["row"].min())
            c_span = int(g["col"].max() - g["col"].min())
            narrow_r = r_span / max(n_r - 1, 1) < 0.5
            narrow_c = c_span / max(n_c - 1, 1) < 0.5
            if (narrow_r or narrow_c) and len(d) > len(g):
                # Calibrate against uniform sampling without replacement so small-n random layouts don't false-alarm
                k_ctrl = len(g)
                draws = np.array([rng.choice(len(d), size=k_ctrl, replace=False) for _ in range(th.n_perm)])
                sim_r = all_r[draws].max(axis=1) - all_r[draws].min(axis=1)
                sim_c = all_c[draws].max(axis=1) - all_c[draws].min(axis=1)
                p_r = float((1 + (sim_r <= r_span).sum()) / (th.n_perm + 1)) if narrow_r else 1.0
                p_c = float((1 + (sim_c <= c_span).sum()) / (th.n_perm + 1)) if narrow_c else 1.0
                if min(p_r, p_c) < th.alpha:
                    issues.append(f"'{rname}' controls cover less than half of the plate's rows or columns (p={min(p_r, p_c):.2g})")
                    bump("warn")

    if {"neg", "pos"} <= set(roles):
        a, b = c[roles == "neg"], c[roles == "pos"]
        if len(a) >= 4 and len(b) >= 4:
            for axis in ("col", "row"):
                u = stats.mannwhitneyu(a[axis], b[axis], alternative="two-sided")
                if u.pvalue < th.alpha and abs(_rb(u.statistic, len(a), len(b))) >= 0.5:
                    issues.append(f"neg and pos controls occupy different {axis}s (p={u.pvalue:.2g}) - "
                                  "the assay window is confounded with position")
                    bump("fail")
                    break
    stats_out = {"n_controls": len(c), "edge_fraction": edge_frac}
    res = [CheckResult("control_placement", status,
                       "; ".join(issues) if issues else f"{len(c)} controls are spread across the plate", stats_out)]

    # control quality from values
    if "value" not in c.columns:      # layout-only evaluation (no measurements yet)
        return res
    pos, neg = c[roles == "pos"]["value"], c[roles == "neg"]["value"]
    if len(pos) >= 3 and len(neg) >= 3:
        zp = _zprime(pos, neg)
        zp_rob = _zprime_robust(pos, neg)
        stats_q = {"z_prime": zp, "z_prime_robust": zp_rob}
        msg = f"Z'={zp:.2f}, robust Z'={zp_rob:.2f}"
        s = "fail" if zp < th.zprime_fail else "warn" if zp < th.zprime_warn else "pass"
        if zp < th.zprime_warn <= zp_rob:
            msg += " (drop likely driven by outlier control well(s))"
        ce = c[c["is_edge"]]; ci = c[~c["is_edge"]]
        re_ = canonical_role(ce["role"]); ri = canonical_role(ci["role"])
        if all(len(ce[re_ == r]) >= 3 for r in ("pos", "neg")) and \
                all(len(ci[ri == r]) >= 3 for r in ("pos", "neg")):
            ze = _zprime(ce[re_ == "pos"]["value"], ce[re_ == "neg"]["value"])
            zi = _zprime(ci[ri == "pos"]["value"], ci[ri == "neg"]["value"])
            stats_q.update({"z_prime_edge": ze, "z_prime_interior": zi})
            msg += f" (edge {ze:.2f}, interior {zi:.2f})"
        drift = []
        for rname, g in (("pos", c[roles == "pos"]), ("neg", c[roles == "neg"])):
            if len(g) >= 6:
                for axis in ("col", "row"):
                    if g[axis].nunique() < 3 or g["value"].nunique() < 3:
                        continue
                    rho, p = stats.spearmanr(g[axis], g["value"])
                    if p < th.alpha and abs(rho) >= 0.6:
                        drift.append(f"{rname} control values trend with {axis} (rho={rho:+.2f}, p={p:.2g})")
        if drift:
            msg += "; " + "; ".join(drift)
            s = max([s, "warn"], key=STATUS_RANK.get)
        res.append(CheckResult("control_quality", s, msg, stats_q))
    return res


# ----------------------------------------------------------------------------------------------
# putting it together
# ----------------------------------------------------------------------------------------------

POSITIONAL = ("edge_effect", "gradient", "row_col_effect", "interleave", "spatial_clusters", "hot_spot")


def check_plate(d: pd.DataFrame, th: Thresholds | None = None, fmt: PlateFormat | None = None) -> tuple[list[CheckResult], dict]:
    """Run all checks on one annotated plate frame. Returns (results, context)."""
    th = th or Thresholds()
    rng = np.random.default_rng(th.seed)
    used, meta = residualise(d, th)
    results: list[CheckResult] = []
    ctx = {"used": used, "meta": meta, "sigma": None}
    if len(used) < th.min_wells:
        results.append(CheckResult("positional_checks", "skip",
                                   f"only {len(used)} wells usable (need {th.min_wells}); conditions need >= {th.min_group} wells each"))
    else:
        sigma = local_sigma(used)
        ctx["sigma"] = sigma
        results.append(check_edge(used, sigma, meta, th))
        grad, rc = check_gradient(used, sigma, meta, th)
        edge_on = results[0].status in ("warn", "fail")
        plane_on = grad.status in ("warn", "fail")
        results += [grad, rc, check_interleave(used, sigma, meta, th),
                    check_clusters(used, sigma, meta, th, rng, edge_on, plane_on)]
        if fmt is not None:
            results.append(check_hotspot(used, sigma, meta, th, rng, fmt, edge_on, plane_on))
    if not meta["has_conditions"]:
        # Without labels every well is compared with the plate median, so real signal differences
        # (dose-response, samples vs blanks) look like position effects. Never claim more than "warn".
        for r in results:
            if r.name in POSITIONAL and r.status == "fail":
                r.status = "warn"
            if r.name in POSITIONAL and r.status == "warn":
                r.summary = "[no condition labels: assumes every well should read alike] " + r.summary
    pos_bad = [r for r in results if r.name in POSITIONAL and r.status in ("warn", "fail")]
    rand = check_randomisation(d, th, rng)
    results += rand
    edge_flagged = any(r.name == "edge_effect" and r.status in ("warn", "fail") for r in results)
    results += check_controls(d, th, edge_flagged, rng)
    rand_bad = [r for r in rand if r.status in ("warn", "fail")]
    if rand_bad and any(r.status == "fail" for r in rand_bad):
        if pos_bad:
            results.append(CheckResult(
                "confounding", "fail",
                "positional artefacts are present AND conditions are arranged non-randomly: treatment effects cannot be "
                "separated from position. Re-randomise before trusting any condition comparison."))
        else:
            results.append(CheckResult(
                "confounding", "warn",
                "no positional artefact was detected, but the layout is non-random so one would go undetected and bias "
                "results (within-condition residuals have little power when conditions line up with position)."))
    return results, ctx
