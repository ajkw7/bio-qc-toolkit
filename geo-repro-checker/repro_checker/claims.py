"""Compare our result with what the paper says about its headline figure.

Claims, from weakest to strongest evidence:
  n_significant / n_up / n_down   counts quoted in the text
  top_genes                       a few named genes (optionally with direction)
  significant_genes[_file]        the paper's full list of significant genes
  results_table                   a supplementary table (gene, log2FC[, pvalue/padj]) or digitised plot points
The stronger the claim, the better the checker can tell analysis choices apart.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .errors import ReproError
from .genes import canon_symbol

DEFAULT_TOLERANCE = 0.10
DEFAULT_MIN_GENE_OVERLAP = 0.5
DEFAULT_MIN_JACCARD = 0.80
DEFAULT_MIN_LOGFC_CORR = 0.90
DEFAULT_MIN_TABLE_COVERAGE = 0.80
_GENE_HEADERS = {"gene", "genes", "symbol", "gene_symbol", "gene symbol", "gene_name", "id"}


# --------------------------------------------------------------------------- loading
def _resolve(spec, value) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else spec.base_dir / p


def _read_gene_list(path: Path) -> list[str]:
    if not path.exists():
        raise ReproError(f"claims file does not exist: {path}")
    genes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        token = re.split(r"[,\t;]", line)[0].strip().strip('"')
        if not genes and token.lower() in _GENE_HEADERS:
            continue
        genes.append(token)
    return genes


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise ReproError(f"claims.results_table does not exist: {path}")
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8")
    lowered = {c.lower().replace(" ", "_"): c for c in df.columns}
    gene = next((lowered[c] for c in lowered if c in _GENE_HEADERS), df.columns[0])
    out = pd.DataFrame(index=df[gene].astype(str))
    for want, names in (("log2FC", ["log2fc", "logfc", "log2foldchange", "log2_fold_change", "lfc"]), ("pvalue", ["pvalue", "p_value", "p.value", "pval", "p"]), ("padj", ["padj", "adj.p.val", "adj_p_val", "fdr", "qvalue", "q_value"])):
        col = next((lowered[n] for n in names if n in lowered), None)
        if col is not None:
            out[want] = pd.to_numeric(df[col].to_numpy(), errors="coerce")
    if "log2FC" not in out:
        raise ReproError(f"{path.name}: results_table needs a log2FC column (found {list(df.columns)}).")
    return out


def load_claims(spec, alias: dict | None, log) -> dict:
    """Read paper.claims, pull in referenced files, and canonicalise every gene name."""
    claims = dict(spec.get("paper.claims") or {})

    def canon_list(names, what):
        out, changed = [], []
        for n in names:
            c = canon_symbol(n, alias)
            out.append(c)
            if c != str(n).strip():
                changed.append(f"{n} -> {c}")
        if changed:
            log.add("compare", f"{len(changed)} gene names in the paper's {what} were rewritten to current symbols ({changed[:4]}).", "Compared using the rewritten symbols.", "low", "preprocessing.gene_column", "data")
        return out

    top = claims.get("top_genes")
    if isinstance(top, dict):
        names = canon_list(list(top), "top genes")
        claims["top_genes"] = dict(zip(names, top.values()))
    elif top:
        claims["top_genes"] = canon_list(list(top), "top genes")

    sig = claims.get("significant_genes")
    if claims.get("significant_genes_file"):
        sig = (sig or []) + _read_gene_list(_resolve(spec, claims["significant_genes_file"]))
    if sig:
        claims["_sig_genes"] = {g.upper() for g in canon_list(list(sig), "significant-gene list")}

    if claims.get("results_table"):
        tab = _read_table(_resolve(spec, claims["results_table"]))
        tab.index = canon_list(list(tab.index), "results table")
        tab.index = [g.upper() for g in tab.index]
        claims["_table"] = tab[~tab.index.duplicated()]
    return claims


# --------------------------------------------------------------------------- evaluation
_UP = {"up", "+", "pos", "positive", "increase", "increased"}
_DOWN = {"down", "-", "neg", "negative", "decrease", "decreased"}


def evaluate_claims(de: pd.DataFrame, sig: pd.Series, claims: dict | None) -> list[dict]:
    """Return one check per stated claim: {name, claimed, observed, passed, detail}."""
    claims = claims or {}
    checks: list[dict] = []
    tol = float(claims.get("tolerance", DEFAULT_TOLERANCE))
    n_up = int((sig & (de["log2FC"] > 0)).sum())
    n_down = int((sig & (de["log2FC"] < 0)).sum())

    for name, observed in (("n_significant", int(sig.sum())), ("n_up", n_up), ("n_down", n_down)):
        if claims.get(name) is None:
            continue
        claimed = float(claims[name])
        rel = (observed - claimed) / max(claimed, 1.0)
        checks.append(
            dict(
                name=name,
                claimed=claimed,
                observed=observed,
                passed=bool(abs(rel) <= tol),
                detail=f"{rel:+.1%} vs claim (tolerance {tol:.0%})" if observed != claimed else "exact",
            )
        )

    genes = claims.get("top_genes")
    if genes:
        wanted = {g: None for g in genes} if isinstance(genes, list) else dict(genes)
        upper = {str(g).upper(): g for g in de.index}
        found, missing, wrong_dir = [], [], []
        for gene, direction in wanted.items():
            if direction is not None and str(direction).strip().lower() not in _UP | _DOWN:
                raise ReproError(f"Unrecognised direction {direction!r} for claimed gene {gene!r}; use 'up' or 'down'.")
            real = upper.get(str(gene).upper())
            if real is None:
                missing.append(gene)
            elif not bool(sig.loc[real]):
                continue
            elif direction is not None and (de.loc[real, "log2FC"] > 0) != (str(direction).strip().lower() in _UP):
                wrong_dir.append(gene)
            else:
                found.append(gene)
        frac = len(found) / len(wanted)
        need = float(claims.get("min_gene_overlap", DEFAULT_MIN_GENE_OVERLAP))
        bits = [f"{len(found)}/{len(wanted)} claimed genes significant" + (" in the claimed direction" if any(wanted.values()) else "")]
        if missing:
            bits.append(f"not in data: {missing}")
        if wrong_dir:
            bits.append(f"opposite direction: {wrong_dir}")
        checks.append(dict(name="top_genes", claimed=len(wanted), observed=len(found), passed=bool(frac >= need), detail="; ".join(bits)))

    paper = claims.get("_sig_genes")
    if paper:
        ours = {str(g).upper() for g in sig[sig].index}
        both = paper & ours
        jac = len(both) / len(paper | ours) if (paper | ours) else 1.0
        need = float(claims.get("min_jaccard", DEFAULT_MIN_JACCARD))
        checks.append(
            dict(
                name="significant_gene_set",
                claimed=len(paper),
                observed=len(ours),
                passed=bool(jac >= need),
                detail=f"Jaccard {jac:.2f} (need {need:.2f}); recall {len(both) / len(paper):.0%}, precision {len(both) / max(len(ours), 1):.0%}",
            )
        )

    tab = claims.get("_table")
    if tab is not None:
        ours_idx = {str(g).upper(): g for g in de.index}
        shared = [g for g in tab.index if g in ours_idx]
        cover = len(shared) / max(len(tab), 1)
        need_corr = float(claims.get("min_logfc_corr", DEFAULT_MIN_LOGFC_CORR))
        need_cov = float(claims.get("min_table_coverage", DEFAULT_MIN_TABLE_COVERAGE))
        lfc_shared = [
            g for g in shared if np.isfinite(tab.loc[g, "log2FC"]) and np.isfinite(de.loc[ours_idx[g], "log2FC"])
        ]
        if len(lfc_shared) < 10:
            checks.append(dict(name="table_log2FC_correlation", claimed=need_corr, observed=float("nan"), passed=False, detail=f"only {len(lfc_shared)} of {len(tab)} table genes are in our results; cannot compare"))
        else:
            paper_lfc = tab.loc[lfc_shared, "log2FC"]
            our_lfc = de.loc[[ours_idx[g] for g in lfc_shared], "log2FC"]
            rho = float(spearmanr(paper_lfc, our_lfc)[0])
            nz = paper_lfc.to_numpy() != 0
            sign_str = ""
            if nz.any():
                agree = float(((paper_lfc.to_numpy()[nz] > 0) == (our_lfc.to_numpy()[nz] > 0)).mean())
                sign_str = f", sign agreement {agree:.0%}"
            checks.append(
                dict(
                    name="table_log2FC_correlation",
                    claimed=need_corr,
                    observed=round(rho, 3) if np.isfinite(rho) else float("nan"),
                    passed=bool(np.isfinite(rho) and rho >= need_corr and cover >= need_cov),
                    detail=f"Spearman rho {rho:.2f} on {len(lfc_shared)} shared genes{sign_str}; coverage {cover:.0%} (need rho >= {need_corr}, coverage >= {need_cov:.0%})",
                )
            )
            need_p = float(claims.get("min_pval_corr", 0.85))
            for pcol in ("pvalue", "padj"):
                if pcol not in tab:
                    continue
                p_shared = [
                    g for g in shared if np.isfinite(tab.loc[g, pcol]) and np.isfinite(de.loc[ours_idx[g], pcol])
                ]
                if len(p_shared) < 10:
                    continue
                rho_p = float(spearmanr(tab.loc[p_shared, pcol], de.loc[[ours_idx[g] for g in p_shared], pcol])[0])
                checks.append(
                    dict(
                        name=f"table_{pcol}_correlation",
                        claimed=need_p,
                        observed=round(rho_p, 3) if np.isfinite(rho_p) else float("nan"),
                        passed=bool(np.isfinite(rho_p) and rho_p >= need_p and cover >= need_cov),
                        detail=f"Spearman rho {rho_p:.2f} on {len(p_shared)} shared {pcol} values (need rho >= {need_p})",
                    )
                )
    return checks


def missing_claim_genes(de: pd.DataFrame, claims: dict | None) -> list[str]:
    genes = (claims or {}).get("top_genes") or []
    names = list(genes) if isinstance(genes, list) else list(genes.keys())
    upper = {str(g).upper() for g in de.index}
    return [g for g in names if str(g).upper() not in upper]


def verdict(checks: list[dict]) -> str:
    if not checks:
        return "NO_CLAIMS"
    passed = sum(c["passed"] for c in checks)
    if passed == len(checks):
        return "REPRODUCED"
    return "NOT_REPRODUCED" if passed == 0 else "PARTIAL"
