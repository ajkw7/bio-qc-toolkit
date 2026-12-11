"""Figures: the recreated headline plot, plus a diagnostics panel."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

UP, DOWN, NS = "#D55E00", "#0072B2", "#B0B0B0"  # colour-blind-safe


def _sig_masks(de, sig):
    up = sig & (de["log2FC"] > 0)
    down = sig & (de["log2FC"] < 0)
    return up, down, ~sig


def volcano(res, ax=None, top_labels: int | None = None):
    de, cfg = res.de, res.cfg
    ycol = "padj" if cfg["figure.volcano_y"] == "adjusted" else "pvalue"
    n = cfg["figure.top_labels"] if top_labels is None else top_labels
    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 5))
    y = -np.log10(de[ycol].clip(lower=1e-300))
    up, down, ns = _sig_masks(de, res.sig)
    for mask, color, label in ((ns, NS, "n.s."), (down, DOWN, f"down ({int(down.sum())})"), (up, UP, f"up ({int(up.sum())})")):
        ax.scatter(de.loc[mask, "log2FC"], y[mask], s=9, c=color, alpha=0.75, linewidths=0, label=label)

    # highlight claimed top_genes if present in the analysed features
    raw_claimed = res.spec.get("paper.claims.top_genes") or []
    claimed_names = list(raw_claimed.keys()) if isinstance(raw_claimed, dict) else list(raw_claimed)
    upper_map = {str(g).upper(): g for g in de.index}
    claimed_idx = [upper_map[str(g).upper()] for g in claimed_names if str(g).upper() in upper_map]
    if claimed_idx:
        ax.scatter(
            de.loc[claimed_idx, "log2FC"],
            y.loc[claimed_idx],
            s=28,
            facecolors="none",
            edgecolors="k",
            linewidths=0.9,
            zorder=4,
            label="claimed",
        )

    ax.axhline(-np.log10(cfg["statistics.alpha"]), color="k", lw=0.6, ls="--")
    lfc = cfg["statistics.lfc_threshold"]
    if lfc > 0:
        for x in (-lfc, lfc):
            ax.axvline(x, color="k", lw=0.6, ls="--")
    # adjusted p-values tie at the top, so stagger labels (by x order) to keep them readable
    top_sig = list(de.loc[res.sig].sort_values("pvalue").head(n).index)
    label_set = list(dict.fromkeys(claimed_idx[:n] + top_sig))[: max(n, len(claimed_idx[:n]))]
    labelled = de.loc[label_set].sort_values("log2FC").index
    for k, g in enumerate(labelled):
        side = 1 if de.loc[g, "log2FC"] > 0 else -1
        ax.annotate(
            g,
            (de.loc[g, "log2FC"], y[g]),
            fontsize=6.5,
            xytext=(6 * side, 4 + 9 * (k % 4)),
            textcoords="offset points",
            ha="left" if side > 0 else "right",
            arrowprops=dict(arrowstyle="-", lw=0.4, color="#666666"),
        )
    ax.set_xlabel("log2 fold change (case - control)")
    if ycol == "padj":
        ax.set_ylabel("-log10 adjusted p")
    elif cfg["statistics.multiple_testing"] != "none":
        ax.set_ylabel("-log10 raw p (coloured by adjusted p)")
    else:
        ax.set_ylabel("-log10 raw p")
    ax.set_title(res.title("Recreated volcano plot"), fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4 if claimed_idx else 3)  # outside: hits sit top-right
    return ax


def pca(res, ax=None):
    M = res.prep.matrix
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    if M.shape[0] < 2 or M.shape[1] < 2:
        ax.text(0.5, 0.5, "PCA unavailable\n(insufficient dimensions)", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax
    top = M.var(axis=1).sort_values(ascending=False).head(500).index
    Z = M.loc[top].to_numpy()
    Z = np.nan_to_num(Z - np.nanmean(Z, axis=1, keepdims=True), nan=0.0)
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    total_var = float((S**2).sum())
    if total_var <= 0:
        ax.text(0.5, 0.5, "PCA unavailable\n(zero variance)", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax
    pcs = Vt[:2].T * S[:2]
    var = S**2 / total_var

    # Optional marker shape by first low-cardinality categorical covariate
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    shape_col = None
    for cand in list(res.cfg.get("statistics.covariates") or []):
        if cand in res.dataset.meta.columns:
            vals = res.dataset.meta.loc[M.columns, cand].astype(str)
            if 2 <= vals.nunique() <= len(markers):
                shape_col = vals
                break

    if shape_col is None:
        for flag, color, name in ((True, UP, "case"), (False, DOWN, "control")):
            m = res.prep.is_case == flag
            ax.scatter(pcs[m, 0], pcs[m, 1], c=color, s=28, label=name)
    else:
        levels = sorted(shape_col.unique())
        for flag, color, name in ((True, UP, "case"), (False, DOWN, "control")):
            for lv, mk in zip(levels, markers):
                m = (res.prep.is_case == flag) & (shape_col.to_numpy() == lv)
                if m.any():
                    ax.scatter(pcs[m, 0], pcs[m, 1], c=color, marker=mk, s=30, label=f"{name} ({lv})")
    ax.set_xlabel(f"PC1 ({var[0]:.0%})")
    ax.set_ylabel(f"PC2 ({var[1]:.0%})" if len(var) > 1 else "PC2 (0%)")
    ax.set_title("PCA, 500 most variable genes", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5)
    return ax


def sample_boxplot(res, ax=None, matrix=None, title: str = "Sample distributions after preprocessing"):
    M = res.prep.matrix if matrix is None else matrix
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    bp = ax.boxplot([M[c].dropna().to_numpy() for c in M.columns], showfliers=False, patch_artist=True, widths=0.7)
    for patch, case in zip(bp["boxes"], res.prep.is_case):
        patch.set_facecolor(UP if case else DOWN)
        patch.set_alpha(0.6)
    ax.set_xticks([])
    ax.set_xlabel(f"samples (orange = case, blue = control), n={M.shape[1]}")
    ax.set_ylabel("log2 expression")
    ax.set_title(title, fontsize=10)
    return ax


def pvalue_hist(res, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    ax.hist(res.de["pvalue"], bins=40, color="#666666")
    ax.set_xlabel("raw p-value")
    ax.set_ylabel("genes")
    ax.set_title("p-value histogram (flat + spike at 0 = healthy)", fontsize=10)
    return ax


def heatmap(res, ax=None, n: int = 30):
    M, de = res.prep.matrix, res.de
    genes = de.sort_values("pvalue").head(n).index
    order = np.argsort(~res.prep.is_case, kind="stable")  # cases first
    Z = M.loc[genes].iloc[:, order].to_numpy(float)
    Z = (Z - np.nanmean(Z, axis=1, keepdims=True)) / (np.nanstd(Z, axis=1, keepdims=True) + 1e-9)
    Z = np.nan_to_num(Z, nan=0.0)
    if len(genes) >= 3 and (Z.std(axis=1) > 0).any():
        from scipy.cluster.hierarchy import leaves_list, linkage

        row_order = leaves_list(linkage(Z, method="average"))
        Z = Z[row_order]
        genes = genes[row_order]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    # case/control bar above the heatmap
    col_colors = [UP if c else DOWN for c in res.prep.is_case[order]]
    ax.scatter(np.arange(Z.shape[1]), np.full(Z.shape[1], -0.65), c=col_colors, marker="s", s=22, clip_on=False)
    ax.set_yticks(range(len(genes)))
    ax.set_yticklabels(genes, fontsize=6)
    ax.set_xticks([])
    ax.set_xlabel(f"samples (orange = case, blue = control, n={Z.shape[1]})")
    ax.set_title(f"Top {len(genes)} genes by p-value (row z-score)", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.04)
    return ax


def sensitivity_plot(res, ax=None):
    oat = res.oat
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, max(3.2, 0.32 * max(len(oat), 1))))
    if oat.empty:
        ax.text(0.5, 0.5, "No sensitivity runs", ha="center", va="center", transform=ax.transAxes)
        return ax
    labels = [f"{r['param'].split('.')[-1]}={r['value']}" for _, r in oat.iterrows()]
    colors = [UP if r["reproduces"] else (DOWN if r["jaccard"] >= 0.8 else "#666666") for _, r in oat.iterrows()]
    y_pos = np.arange(len(oat))
    ax.barh(y_pos, oat["n_sig"].to_numpy(), color=colors, alpha=0.85)
    ax.axvline(res.n_significant, color="k", lw=0.8, ls="--", label=f"baseline ({res.n_significant})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("significant genes")
    ax.set_title("One-at-a-time sensitivity", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    return ax


def stability_plot(res, ax=None):
    loo = res.loo
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 3.4))
    if loo.empty:
        ax.text(0.5, 0.5, "No leave-one-out runs", ha="center", va="center", transform=ax.transAxes)
        return ax
    s_loo = loo.sort_values("jaccard")
    ax.bar(s_loo["removed"].astype(str), s_loo["jaccard"], color=DOWN, alpha=0.85)
    ax.axhline(0.8, color="k", lw=0.7, ls="--", label="Jaccard 0.80")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Jaccard with baseline hits")
    ax.set_xlabel(f"{res.stability.get('unit', 'sample')} removed")
    ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    ax.set_title("Leave-one-out stability", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    return ax


KINDS = {"volcano": volcano, "pca": pca, "boxplot": sample_boxplot, "heatmap": heatmap}


def make_figure(res, kind: str | None = None):
    kind = kind or res.cfg["figure.type"]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    KINDS[kind](res, ax=ax)
    fig.tight_layout()
    return fig


def make_diagnostics(res):
    if res.prep.pre_norm is not None and res.cfg.get("preprocessing.normalization", "none") != "none":
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
        sample_boxplot(res, axes[0, 0], matrix=res.prep.pre_norm, title="Sample distributions before normalisation")
        sample_boxplot(res, axes[0, 1], title=f"Sample distributions after {res.cfg['preprocessing.normalization']} normalisation")
        pca(res, axes[1, 0])
        pvalue_hist(res, axes[1, 1])
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
        sample_boxplot(res, axes[0])
        pca(res, axes[1])
        pvalue_hist(res, axes[2])
    fig.tight_layout()
    return fig
