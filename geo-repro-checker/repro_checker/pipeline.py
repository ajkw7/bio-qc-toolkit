"""End-to-end: spec + GEO -> recreated figure + ambiguity log + sensitivity + stability + report."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .ambiguity import AmbiguityLog
from .analysis import Analyzer, Prepared, call_significant, prepare
from .claims import evaluate_claims, load_claims, missing_claim_genes, verdict
from .extract import llm_hints
from .figures import make_diagnostics, make_figure
from .genes import load_alias
from .geo_loader import GeoDataset, load_geo, probe_to_gene
from .groups import Design, assign_groups, build_design, detect_pairing_fields
from .sensitivity import attach_impacts, free_params, grid_marginals, grid_search, one_at_a_time
from .spec import VARIABLE, MethodsSpec, paired_mentioned, resolve_config
from .stability import MIN_JACCARD_OK, leave_one_out
from .stats import differential_expression


@dataclass
class CheckResult:
    spec: MethodsSpec
    cfg: dict
    prov: dict
    dataset: GeoDataset
    labels: pd.Series
    design: Design
    prep: Prepared
    de: pd.DataFrame
    sig: pd.Series
    checks: list
    verdict: str
    log: AmbiguityLog
    oat: pd.DataFrame = field(default_factory=pd.DataFrame)
    grid: pd.DataFrame = field(default_factory=pd.DataFrame)
    marginals: pd.DataFrame = field(default_factory=pd.DataFrame)
    loo: pd.DataFrame = field(default_factory=pd.DataFrame)
    gene_stability: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    stability: dict = field(default_factory=dict)
    variable: dict = field(default_factory=lambda: dict(VARIABLE))
    out_dir: Path | None = None

    def title(self, prefix: str = "") -> str:
        paper = self.spec.get("paper.title") or self.dataset.accession
        figure = self.spec.get("paper.figure")
        return f"{prefix}: {figure} ({self.dataset.accession})" if figure else f"{prefix} ({self.dataset.accession}) - {paper}"[:90]

    @property
    def n_significant(self) -> int:
        return int(self.sig.sum())


def _resolve_pairing(spec, cfg, prov, dataset, labels, log, variable) -> None:
    """Detect sample pairing in the metadata and reconcile it with what the methods say."""
    cands = detect_pairing_fields(dataset.meta, labels)
    said_paired = paired_mentioned(spec.methods_text)
    if prov["statistics.paired_by"] == "default":
        if said_paired and cands:
            cfg["statistics.paired_by"], prov["statistics.paired_by"] = cands[0], "methods_text"
            log.add(
                "groups",
                f"The methods describe a paired analysis but the spec does not name the pairing field. Samples pair up by {cands}.",
                f"Used '{cands[0]}' as the subject id (paired / subject-adjusted model).",
                "high",
                "statistics.paired_by",
                "methods_text",
                ["none"] + cands,
            )
        elif said_paired:
            log.add(
                "groups",
                "The methods describe a paired analysis but no metadata field pairs the samples one-to-one.",
                "Ran an unpaired comparison. If the pairing is encoded elsewhere (title, description), add a field to the spec.",
                "high",
                "statistics.paired_by",
                "methods_text",
            )
        elif cands:
            log.add(
                "groups",
                f"Samples can be paired by {cands}, but the methods do not say whether the analysis was paired.",
                "Ran unpaired. Paired is explored in the sensitivity run.",
                "high",
                "statistics.paired_by",
                "data",
                ["none"] + cands,
            )
    if cands and prov["statistics.paired_by"] != "spec":
        variable["statistics.paired_by"] = (["none"] + cands, "high")


_BATCH_FIELD = re.compile(r"batch|scan ?date|hyb\w* ?date|\brun\b|\bplate\b|\blane\b|\bchip\b|sequencing date", re.I)


def _adapt_to_source(cfg: dict, prov: dict, kind: str, variable: dict, log: AmbiguityLog) -> None:
    """Defaults that fit the values actually loaded. Anything the spec pins is left alone."""

    def use(key, value):
        if prov[key] != "spec":
            cfg[key], prov[key] = value, "data"

    if kind == "rma":
        use("preprocessing.log_transform", False)
        use("preprocessing.normalization", "none")
    elif kind == "counts":
        use("preprocessing.count_mode", "log2_cpm")
        if prov["preprocessing.filter"] == "default":
            use("preprocessing.filter", "low_expression")
        if prov["statistics.test"] == "default":
            use("statistics.test", "limma_trend")
        options, severity = variable["statistics.test"]
        variable["statistics.test"] = (["limma_trend", *options], severity)
        log.add(
            "preprocess",
            "The values are raw counts, and the defaults for microarray intensities do not suit them.",
            f"Used log2(CPM + 1), filter {cfg['preprocessing.filter']!r} and test {cfg['statistics.test']!r}.",
            "medium",
            "statistics.test",
            "data",
        )


def _resolve_batch(spec, cfg, prov, dataset, labels, log, variable) -> None:
    """Find the batch field when the methods mention ComBat, and decide which corrections to try."""
    usable = []
    for col in dataset.meta.columns:
        v = dataset.meta.loc[labels.index, col].fillna("").astype(str)
        if _BATCH_FIELD.search(col) and (v != "").all() and 2 <= v.nunique() <= len(v) // 2:
            tab = pd.crosstab(v, labels)
            if ((tab > 0).sum(axis=1) > 1).any():  # at least one batch holds both groups
                usable.append(col)
    field_name = cfg["preprocessing.batch_field"]
    stated = prov["preprocessing.batch_correction"] == "methods_text"
    if cfg["preprocessing.batch_correction"] == "combat" and not field_name and prov["preprocessing.batch_correction"] != "spec":
        if usable:
            field_name = usable[0]
            log.add("groups", f"The methods use ComBat without naming the batch; {usable} look like batch fields.", f"Used '{field_name}'.", "high", "preprocessing.batch_correction", "methods_text", usable)
        else:
            cfg["preprocessing.batch_correction"] = "none"
            log.add("groups", "The methods use ComBat, but no metadata field looks like a batch.", "Ran without batch correction. Set preprocessing.batch_field if the batch is recorded under another name.", "high", "preprocessing.batch_correction", "methods_text")
    field_name = field_name or (usable[0] if usable else None)
    cfg["preprocessing.batch_field"] = field_name
    if prov["preprocessing.batch_correction"] != "spec" and (stated or field_name):
        options = ["none"] + (["combat"] if field_name else []) + (["sva"] if stated else [])
        if len(options) > 1:
            variable["preprocessing.batch_correction"] = (options, "high")
        if not stated:
            log.add("groups", f"'{field_name}' looks like a batch field, but the methods do not mention batch correction.", "Ran without it. ComBat is explored in the sensitivity run.", "medium", "preprocessing.batch_correction", "data", options)


def run_check(
    spec,
    out_dir=None,
    sensitivity: bool = True,
    grid: bool = True,
    stability: bool = True,
    llm=None,
    llm_model: str | None = None,
) -> CheckResult:
    """Run the whole checker. `spec` may be a path, a dict or a MethodsSpec.

    `llm` enables LLM extraction of parameters from the methods text: True (uses ANTHROPIC_API_KEY) or a
    `complete(prompt) -> str` callable. It can also be switched on with `paper.extract: llm` in the spec.
    """
    spec = MethodsSpec.load(spec)
    log = AmbiguityLog()
    extra = []
    if llm or spec.get("paper.extract") == "llm":
        extra = llm_hints(
            spec.methods_text,
            log,
            complete=llm if callable(llm) else None,
            model=spec.get("paper.llm_model") or llm_model,
        )
    cfg, prov = resolve_config(spec, log, extra_hints=extra)

    dataset = load_geo(spec, log)
    labels = assign_groups(dataset.meta, spec, log)
    alias = load_alias(spec.path("genes.alias_file"))
    p2g = probe_to_gene(dataset, cfg["preprocessing.gene_column"], log, alias, multi_gene=cfg["preprocessing.multi_gene"])

    variable = dict(VARIABLE)
    _adapt_to_source(cfg, prov, dataset.kind, variable, log)
    _resolve_pairing(spec, cfg, prov, dataset, labels, log, variable)
    _resolve_batch(spec, cfg, prov, dataset, labels, log, variable)
    design = build_design(dataset.meta, labels, cfg["statistics.covariates"], cfg["statistics.paired_by"], log)
    if cfg["statistics.test"] == "mannwhitney" and design.covariates is not None:
        log.add(
            "stats",
            "A rank-based test was chosen together with pairing/covariates; rank tests cannot adjust for them.",
            "Ignored the pairing/covariates for this test.",
            "high",
            "statistics.test",
            "tool_limit",
            ["welch", "limma_like"],
        )
    elif cfg["statistics.test"] == "welch" and design.covariates is not None:
        log.add(
            "stats",
            "Welch's unequal-variance t-test is not used when covariates or pairing are modelled.",
            "Fitted homoscedastic OLS instead.",
            "medium",
            "statistics.test",
            "tool_limit",
            ["limma_like", "limma_trend"],
        )

    prep = prepare(dataset, design.labels, cfg, p2g, log, keep_pre_norm=True, covariates=design.covariates)
    if (
        prov["preprocessing.log_transform"] != "spec"
        and dataset.kind != "rma"
        and cfg["preprocessing.count_mode"] != "log2_cpm"
        and float(np.nanmin(dataset.expr[design.labels.index].to_numpy(float))) >= 0.0
    ):
        variable["preprocessing.log_transform"] = ([True, False], "high")
    cov = prep.model_covariates(design)
    de = differential_expression(prep.matrix, prep.is_case, cfg["statistics.test"], cfg["statistics.multiple_testing"], cov)
    sig = call_significant(de, cfg)

    # ---- things about the figure itself that the methods rarely pin down
    if prov["figure.type"] == "default":
        log.add("figure", "The spec does not say which kind of plot the headline figure is.", "Assumed a volcano plot.", "medium", "figure.type", "spec_missing", ["pca", "heatmap", "boxplot"])
    if cfg["figure.type"] == "volcano" and prov["figure.volcano_y"] == "default":
        log.add("figure", "Volcano y-axis: the paper does not say whether it plots raw or adjusted p-values.", "Plotted adjusted p-values (matches the significance call).", "low", "figure.volcano_y", "spec_missing", ["raw p"])
    if not re.search(r"(?:case|tumou?r|treated)\s+(?:vs\.?|versus|over|minus|relative to)\s+(?:control|normal|untreated)", spec.methods_text, re.I):
        log.add("compare", "Direction of fold change is not defined in the methods.", "Computed log2FC = mean(case) - mean(control)" + (" (covariate-adjusted case effect)." if cov is not None else "."), "low", None, "spec_missing", ["control - case"])

    claims = load_claims(spec, alias, log)
    for gene in missing_claim_genes(de, claims):
        log.add("compare", f"Claimed gene {gene!r} is not among the analysed features.", "Counted as not reproduced. Likely a gene alias / symbol-version difference (add genes.alias_file), a probe removed by filtering, or a different platform annotation.", "high", "preprocessing.gene_column", "data")
    ours_upper = {str(g).upper() for g in de.index}
    for key_name, label_name in (("_sig_genes", "significant-gene list"), ("_table", "results table")):
        obj = claims.get(key_name)
        if obj is not None and len(obj) > 0:
            claimed_set = set(obj) if key_name == "_sig_genes" else set(obj.index)
            n_miss = len(claimed_set - ours_upper)
            if n_miss / len(claimed_set) > 0.20:
                log.add(
                    "compare",
                    f"{n_miss} of {len(claimed_set)} genes in the paper's {label_name} are not among the analysed features.",
                    "Check genes.alias_file, preprocessing.gene_column, or platform annotation.",
                    "high",
                    "preprocessing.gene_column",
                    "data",
                )
    checks = evaluate_claims(de, sig, claims)
    if not checks:
        log.add("compare", "The spec records no numerical claims about the figure (paper.claims is empty).", "Can only report what the recreation shows; cannot judge whether it matches the paper.", "high", None, "spec_missing")
    elif len(checks) == sum(c["name"] in {"n_significant", "n_up", "n_down"} for c in checks):
        log.add("compare", "The only claims recorded are counts; many analysis variants give similar counts.", "Judged on counts alone. A gene list or results table (claims.significant_genes_file / results_table) would discriminate far better.", "medium", None, "spec_missing")

    res = CheckResult(spec, cfg, prov, dataset, labels, design, prep, de, sig, checks, verdict(checks), log, variable=variable)

    an = Analyzer(dataset, labels, p2g)
    if sensitivity and free_params(prov, variable):
        res.oat = one_at_a_time(an, cfg, prov, claims, variable)
        attach_impacts(log, res.oat)
        if grid and checks:
            res.grid = grid_search(an, cfg, prov, claims, variable)
            res.marginals = grid_marginals(res.grid, free_params(prov, variable))

    if stability:
        res.loo, res.gene_stability, res.stability = leave_one_out(an, cfg, claims, design)
        s = res.stability
        if s:
            rel = max(abs(s["n_sig_max"] - s["baseline_n_sig"]), abs(s["n_sig_min"] - s["baseline_n_sig"])) / max(s["baseline_n_sig"], 1)
            impact = {"consequential": True, "min_jaccard": s["min_jaccard"], "max_rel_change_n_sig": rel}
            if s["min_jaccard"] < MIN_JACCARD_OK and s["median_jaccard"] - s["min_jaccard"] >= 0.10:
                entry = log.add(
                    "stability",
                    f"One {s['unit']} drives the result: removing it drops the overlap with the baseline hits to Jaccard {s['min_jaccard']:.2f}, "
                    f"while a typical removal gives {s['median_jaccard']:.2f} (most influential: {s['most_influential']}).",
                    f"Reported as is. If the paper excluded outlier {s['unit']}s without naming them, this is where the numbers would diverge.",
                    "high",
                    None,
                    "data",
                )
                entry.measured_impact = impact
            elif s["median_jaccard"] < MIN_JACCARD_OK:
                entry = log.add(
                    "stability",
                    f"The hit list is fragile to sample size: removing any one {s['unit']} changes it (median Jaccard {s['median_jaccard']:.2f}, "
                    f"n_sig range {s['n_sig_min']}-{s['n_sig_max']} against {s['baseline_n_sig']}). Genes near the threshold are not stable.",
                    "Reported as is. Exact counts and borderline genes should not be expected to reproduce across small differences in the sample set.",
                    "medium",
                    None,
                    "data",
                )
                entry.measured_impact = impact

    if out_dir is not None:
        from .report import write_outputs

        res.out_dir = Path(out_dir)
        write_outputs(res, res.out_dir)
    return res


def save_figures(res: CheckResult, out_dir: Path) -> None:
    from .figures import sensitivity_plot, stability_plot

    fig = make_figure(res)
    fig.savefig(out_dir / "headline_figure.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    fig = make_diagnostics(res)
    fig.savefig(out_dir / "diagnostics.png", dpi=130)
    plt.close(fig)
    if len(res.oat):
        fig, ax = plt.subplots(figsize=(6.4, max(3.2, 0.32 * len(res.oat))))
        sensitivity_plot(res, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / "sensitivity.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    if len(res.loo):
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        stability_plot(res, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / "stability.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
