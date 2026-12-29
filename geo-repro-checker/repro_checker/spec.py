"""Methods spec: what the paper says it did, plus how we turn gaps into logged choices.

Resolution order for every analysis parameter:
  1. an explicit value in the spec            -> provenance "spec"
  2. a hint found in the free-text methods     -> provenance "methods_text"
  3. a documented default                      -> provenance "default"  (logged as an ambiguity)

Parameters whose provenance is not "spec" are the ones the sensitivity analysis varies.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .ambiguity import AmbiguityLog
from .errors import ReproError

DEFAULTS: dict = {
    "preprocessing.log_transform": "auto",
    "preprocessing.normalization": "none",
    "preprocessing.filter": "none",
    "preprocessing.probe_collapse": "max_mean",
    "preprocessing.multi_gene": "first",
    "preprocessing.max_missing": 0.0,
    "preprocessing.count_mode": "none",
    "preprocessing.gene_column": None,
    "preprocessing.batch_correction": "none",
    "preprocessing.batch_field": None,  # metadata field naming the batch (combat)
    "preprocessing.n_sv": "auto",  # surrogate variables to add to the model (sva)
    "statistics.test": "welch",
    "statistics.multiple_testing": "BH",
    "statistics.alpha": 0.05,
    "statistics.lfc_threshold": 0.0,
    "statistics.paired_by": "none",  # metadata field holding the subject/pair id, or "none"
    "statistics.covariates": None,  # list of metadata fields to adjust for
    "figure.type": "volcano",
    "figure.top_labels": 10,
    "figure.volcano_y": "adjusted",
}

# parameter -> (alternatives worth testing, a-priori severity when the paper is silent)
VARIABLE: dict = {
    "preprocessing.normalization": (["none", "quantile", "median"], "high"),
    "preprocessing.filter": (["none", "low_expression"], "medium"),
    "preprocessing.probe_collapse": (["max_mean", "mean", "median", "first"], "medium"),
    "statistics.test": (["welch", "student", "limma_like", "mannwhitney"], "high"),
    "statistics.multiple_testing": (["BH", "bonferroni", "none"], "high"),
    "statistics.lfc_threshold": ([0.0, 0.585, 1.0], "high"),
    "statistics.alpha": ([0.05, 0.01], "medium"),
}

VALID: dict = {
    "preprocessing.log_transform": {"auto", True, False},
    "preprocessing.normalization": {"none", "quantile", "median"},
    "preprocessing.filter": {"none", "low_expression"},
    "preprocessing.probe_collapse": {"max_mean", "max_var", "max_iqr", "mean", "median", "first"},
    "preprocessing.multi_gene": {"first", "drop"},
    "preprocessing.count_mode": {"none", "log2_cpm"},
    "preprocessing.batch_correction": {"none", "combat", "sva"},
    "statistics.test": {"welch", "student", "limma_like", "limma_trend", "mannwhitney"},
    "statistics.multiple_testing": {"BH", "bonferroni", "holm", "none"},
    "figure.type": {"volcano", "pca", "boxplot", "heatmap"},
    "figure.volcano_y": {"adjusted", "raw"},
}


@dataclass
class MethodsSpec:
    data: dict
    base_dir: Path = Path(".")

    @classmethod
    def load(cls, src) -> "MethodsSpec":
        if isinstance(src, MethodsSpec):
            return src
        if isinstance(src, dict):
            return cls(src, Path("."))
        path = Path(src)
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(data, path.parent.resolve())

    def get(self, dotted: str, default=None):
        node = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return default if node is None else node

    @property
    def methods_text(self) -> str:
        return str(self.get("paper.methods_text", "") or "")

    def path(self, dotted: str) -> Path | None:
        value = self.get(dotted)
        if value is None:
            return None
        p = Path(value)
        return p if p.is_absolute() else (self.base_dir / p)


# --------------------------------------------------------------------------- text hints
@dataclass
class Hint:
    param: str
    value: object
    evidence: str


_CATEGORICAL = [
    ("preprocessing.normalization", "quantile", r"quantile[- ]normali[sz]\w*|\bRMA\b|\bGCRMA\b"),
    ("preprocessing.normalization", "median", r"median[- ](?:centered|centred|normali[sz]\w*|scaled)"),
    ("preprocessing.normalization", "none", r"no (?:further |additional )?normali[sz]ation|not (?:further )?normali[sz]ed"),
    ("statistics.test", "limma_trend", r"\blimma[- ]?trend\b"),
    ("statistics.test", "limma_like", r"\blimma\b(?!\s*[- ]?trend\b)|moderated t(?:[- ]?(?:test|statistic))?|empirical bayes"),
    ("statistics.test", "welch", r"\bwelch\w*"),
    ("statistics.test", "mannwhitney", r"mann[- ]whitney|wilcoxon|rank[- ]sum"),
    ("statistics.test", "student", r"student'?s?\s+t[- ]?test"),
    ("statistics.multiple_testing", "holm", r"\bholm(?:[- ]bonferroni)?\b"),
    ("statistics.multiple_testing", "BH", r"benjamini|\bBH\b|\bFDR\b|false discovery"),
    ("statistics.multiple_testing", "bonferroni", r"(?<!holm[- ])\bbonferroni\b"),
    ("statistics.multiple_testing", "none", r"(?:unadjusted|nominal|raw)\s+p(?:[- ]?values?)?|without\s+multiple[- ]?(?:testing|comparison)\s+correction"),
    ("preprocessing.batch_correction", "combat", r"\bcombat\b"),
    ("preprocessing.batch_correction", "sva", r"\bsva\b(?! package)|surrogate variables?"),
    ("preprocessing.probe_collapse", "max_mean", r"(?:highest|maximum|max)\s+(?:mean|average)\s+(?:expression|intensity|signal)?|most highly expressed probe"),
    ("preprocessing.probe_collapse", "max_var", r"(?:highest|maximum|max)\s+(?:variance|var)\b"),
    ("preprocessing.probe_collapse", "max_iqr", r"(?:highest|maximum|max)\s+(?:iqr|interquartile range)\b"),
    ("preprocessing.probe_collapse", "mean", r"averag\w+\s+(?:across|over|of)\s+(?:multiple\s+|all\s+)?probes?|probes?[^.]{0,40}averaged"),
    ("preprocessing.probe_collapse", "median", r"median\s+(?:of|across)\s+(?:multiple\s+|all\s+)?probes?"),
]

_TOOL_LIMITS = [
    (r"batch[- ]?(?:effect|correct\w*)|covariate|adjusted for", "high", "Methods mention batch correction / covariate adjustment but the spec lists no statistics.covariates.", "Ran without covariates. Use `repro-check inspect` to find the metadata field, then set statistics.covariates, or preprocessing.batch_correction: combat with preprocessing.batch_field.", "statistics.covariates"),
    (r"\bdeseq2?\b|\bedger\b|\bvoom\b|negative binomial", "high", "Methods describe a count model (DESeq2, edgeR or voom); this tool has none.", "Tests log2-CPM values instead. Set statistics.test: limma_trend for the closest match, and expect differences for low-count genes.", "statistics.test"),
    (r"\bCEL\b|\bRMA\b|gcrma|\bMAS5\b|\baffy\b|\boligo package", "medium", "Methods describe re-processing from raw files, but the values submitted to GEO are used unless the spec says otherwise.", "Set geo.source: cel with geo.cdf_path to redo RMA from the CEL files (GCRMA and MAS5 are not available).", "preprocessing.normalization"),
    (r"outliers?", "medium", "Methods mention outlier handling without naming the samples.", "No samples removed for being outliers.", None),
    (r"(?:filter\w*|remov\w+|exclud\w+)[^.]{0,50}(?:low|probes|genes|expressed)", "medium", "Methods mention filtering of probes/genes without an exact rule.", "Defaulted to no filter; 'low_expression' is explored in the sensitivity run.", "preprocessing.filter"),
]


def paired_mentioned(text: str) -> bool:
    """Does the methods text describe a paired / matched-samples analysis?"""
    return bool(re.search(r"(?<!un)\bpaired\b(?!\s*[- ]?\s*end\b)|matched[- ](?:pair|sample|normal|tissue)|same (?:patient|subject|individual)|within[- ](?:patient|subject)", text or "", re.I))


def _preceded_by_log(text: str, pos: int) -> bool:
    return "log" in text[max(0, pos - 8) : pos].lower()


def _is_negated(text: str, pos: int) -> bool:
    prefix = text[max(0, pos - 40) : pos]
    clause = re.split(r"[,.;(\n]", prefix)[-1]
    return bool(re.search(r"\b(?:no|not|without|instead of|rather than|did not|didn't|never|avoid\w*)\b", clause, re.I))


def _parse_alpha(raw: str) -> float | None:
    s = raw.strip().lower()
    if s.endswith("%"):
        return float(s[:-1]) / 100.0
    m = re.fullmatch(r"10\^?(-?\d+)", s)
    if m:
        try:
            return 10.0 ** int(m.group(1))
        except OverflowError:
            return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[x×*]\s*10\s*\^?\s*-\s*(\d+)", s)
    if m:
        return float(f"{m.group(1)}e-{m.group(2)}")
    return float(s)


# Typographic quotes and dashes, usual in text copied from a PDF, to the plain ones the patterns use.
_PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'", "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-"})

_ABOVE = r"(?:>=|≥|>|exceeding|(?:greater|larger|higher|more) than(?: or equal to)?|at least|above)"
_NUMBER = r"(\d+(?:\.\d+)?)"
_LOG_FC = rf"\|?\s*log[\s_]*2?[\s_-]*[(\[]?\s*(?:fc|fold[-_ ]?change|ratio)\s*[)\]]?\s*(?:\(\s*\|?\s*(?:log\s*2?\s*)?fc\s*\|?\s*\))?\s*\|?\s*(?:(?:of\s+)?{_ABOVE}|(?:(?:cut-?off|threshold)\s+)?of)\s*{_NUMBER}"
_LINEAR_FC = [
    rf"fold[-_ ]?change\s*(?:\(\s*\|?\s*fc\s*\|?\s*\))?\s*\|?\s*(?:(?:of\s+)?{_ABOVE}|(?:(?:cut-?off|threshold)\s+)?of)\s*{_NUMBER}",
    rf"\b(?-i:FC)\s*\|?\s*{_ABOVE}\s*{_NUMBER}",  # "FC" in capitals only: "Fc" is part of an antibody
]
_ALPHA = (
    r"\b(fdr|false discovery rate|q|adjusted p|adj\.? ?p|p[-._ ]?adj(?:ust(?:ed)?)?|p)\b\.?[- ]?(?:val(?:ue)?s?)?\s*"
    r"(\((?:fdr|q|adjusted|(?:adjusted |adj\.? ?)p|p[-._ ]?adj)(?:[- ]?val(?:ue)?s?)?\)|\))?\s*"
    r"(?:(?:cut-?off|threshold)\s*(?:of|<=|≤|<)|(?:of\s*)?(?:<=|≤|<|less than|below)|(?<=fdr )of|(?<=rate )of|(?<=fdr\) )of)\s*"
    r"(\d(?:\.\d+)?\s*[x×*]\s*10\s*\^?\s*-\s*\d+|0?\.\d+%?|\d+(?:\.\d+)?%|\d(?:\.\d+)?e-?\d+|10\^?-?\d+)"
)


def scan_methods_text(text: str) -> tuple[list[Hint], list[dict]]:
    """Return (parameter hints, notes about things the tool cannot do or the text leaves vague)."""
    hints: list[Hint] = []
    notes: list[dict] = []
    if not text.strip():
        return hints, notes
    text = text.translate(_PLAIN)

    for param, value, pattern in _CATEGORICAL:
        for m in re.finditer(pattern, text, re.I):
            if value != "none" and _is_negated(text, m.start()):
                continue
            hints.append(Hint(param, value, m.group(0).strip()))
            break

    def _add_lfc(val: float, ev: str) -> None:
        if any(h.param == "statistics.lfc_threshold" and abs(float(h.value) - val) <= 0.015 for h in hints):
            return
        hints.append(Hint("statistics.lfc_threshold", val, ev))

    # fold-change threshold: "log2FC >= 1", "|log2(FC)| > 1", "2-fold", "fold change > 1.5", "FC > 2"
    for m in re.finditer(_LOG_FC, text, re.I):
        _add_lfc(float(m.group(1)), m.group(0).strip())
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*[- ]?\s*fold", text, re.I):
        if re.match(r"\s*(?:cross[- ]?val|cv\b|dilut|cover|depth|enrich|repet|serial)", text[m.end() :], re.I):
            continue
        x = float(m.group(1))
        if x > 1 and not _preceded_by_log(text, m.start()):
            _add_lfc(round(math.log2(x), 3), m.group(0).strip())
    for m in (m for pattern in _LINEAR_FC for m in re.finditer(pattern, text, re.I)):
        x = float(m.group(1))
        if x > 1 and not _preceded_by_log(text, m.start()):
            _add_lfc(round(math.log2(x), 3), m.group(0).strip())

    # significance threshold, remembering whether it was stated for raw p or an adjusted quantity
    raw_only = False
    for m in re.finditer(_ALPHA, text, re.I):
        val = _parse_alpha(m.group(3))
        if val is not None and 0 < val <= 1:
            hints.append(Hint("statistics.alpha", val, m.group(0).strip()))
            if m.group(1).lower() == "p" and (m.group(2) or ")") == ")":
                raw_only = True
    if raw_only and not any(h.param == "statistics.multiple_testing" for h in hints):
        notes.append(
            dict(
                stage="methods",
                message="Methods give a 'p <' threshold without saying whether p-values were adjusted for multiple testing.",
                resolution="Defaulted to BH-adjusted p-values; unadjusted p is explored in the sensitivity run.",
                severity="high",
                param="statistics.multiple_testing",
                source="methods_text",
                alternatives=["BH", "bonferroni", "none"],
            )
        )

    # a bare "t-test" does not distinguish Student from Welch
    if re.search(r"\bt[- ]?test\b", text, re.I) and not any(h.param == "statistics.test" for h in hints):
        notes.append(
            dict(
                stage="methods",
                message="Methods say 't-test' without saying Student (equal variance) or Welch.",
                resolution="Defaulted to Welch; Student is explored in the sensitivity run.",
                severity="medium",
                param="statistics.test",
                source="methods_text",
                alternatives=["welch", "student"],
            )
        )

    if re.search(r"limma", text, re.I):
        notes.append(
            dict(
                stage="methods",
                message="Methods cite limma. 'limma_like' re-implements the non-robust empirical-Bayes moderated t-test (it matches R limma to 1e-13 on validation/compare_with_limma.py; 'limma_trend' uses a different trend smoother and is only close).",
                resolution="Used the re-implementation. limma's robust and array-weight options are not covered.",
                severity="medium",
                param="statistics.test",
                source="tool_limit",
                alternatives=["limma_like", "welch"],
            )
        )

    for pattern, severity, message, resolution, param in _TOOL_LIMITS:
        m = re.search(pattern, text, re.I)
        if m:
            notes.append(
                dict(
                    stage="methods",
                    message=f"{message} (text: \"{m.group(0).strip()}\")",
                    resolution=resolution,
                    severity=severity,
                    param=param,
                    source="tool_limit",
                    alternatives=[],
                )
            )
    return hints, notes


# --------------------------------------------------------------------------- resolution
def _unique(values: list) -> list:
    out: list = []
    for v in values:
        if v not in out:
            out.append(v)
    return out


def resolve_config(spec: MethodsSpec, log: AmbiguityLog, extra_hints: list | None = None) -> tuple[dict, dict]:
    """Return (config, provenance) with every analysis parameter resolved and every gap logged.

    `extra_hints` are additional Hint objects (e.g. from the optional LLM extractor); they are treated
    exactly like hints found by the built-in text scan.
    """
    hints, notes = scan_methods_text(spec.methods_text)
    hints = hints + list(extra_hints or [])
    for note in notes:
        if note.get("param") == "statistics.covariates" and (
            spec.get("statistics.covariates") or spec.get("preprocessing.batch_correction") not in (None, "none")
        ):
            continue  # the spec already models it
        if spec.get("geo.source") == "cel" and "geo.source: cel" in note["resolution"]:
            continue
        log.add(**note)
    by_param: dict[str, list[Hint]] = {}
    for h in hints:
        by_param.setdefault(h.param, []).append(h)

    cfg: dict = {}
    prov: dict = {}
    for key, default in DEFAULTS.items():
        explicit = spec.get(key)
        hs = by_param.get(key, [])
        hvals = _unique([h.value for h in hs])
        options, severity = VARIABLE.get(key, (None, "low"))
        alts = list(options or [])
        evidence = "; ".join(f'"{h.evidence}"' for h in hs[:3])

        if explicit is not None:
            cfg[key], prov[key] = explicit, "spec"
            clashes = [v for v in hvals if v != explicit]
            if clashes:
                log.add(
                    "methods",
                    f"Spec sets {key}={explicit!r} but the methods text suggests {clashes} ({evidence}).",
                    f"Used the spec value {explicit!r}.",
                    "medium",
                    key,
                    "methods_text",
                    alts,
                )
        elif hvals:
            cfg[key], prov[key] = hvals[0], "methods_text"
            if len(hvals) > 1:
                log.add(
                    "methods",
                    f"Methods text gives conflicting hints for {key}: {hvals} ({evidence}).",
                    f"Used {hvals[0]!r} (first match).",
                    severity,
                    key,
                    "methods_text",
                    alts,
                )
            else:
                log.add(
                    "methods",
                    f"{key} is not in the spec; inferred {hvals[0]!r} from the text ({evidence}).",
                    "Used the inferred value. Confirm it, or pin it in the spec to stop it being varied.",
                    "low",
                    key,
                    "methods_text",
                    alts,
                )
        else:
            cfg[key], prov[key] = default, "default"
            # a more specific note from the methods text (e.g. "t-test" without a variant) already covers this
            if key in VARIABLE and not log.for_param(key):
                log.add(
                    "methods",
                    f"No value for {key} was recognised in the methods.",
                    f"Defaulted to {default!r}.",
                    severity,
                    key,
                    "spec_missing",
                    alts,
                )

    for key, allowed in VALID.items():
        if cfg[key] not in allowed:
            raise ReproError(f"{key}: {cfg[key]!r} is not one of {sorted(map(str, allowed))}")
    try:
        max_miss = float(cfg["preprocessing.max_missing"])
    except (TypeError, ValueError) as exc:
        raise ReproError(f"preprocessing.max_missing: {cfg['preprocessing.max_missing']!r} must be a number in [0, 1).") from exc
    if not (0.0 <= max_miss < 1.0):
        raise ReproError(f"preprocessing.max_missing: {max_miss!r} must be in [0, 1).")
    cfg["preprocessing.max_missing"] = max_miss
    for key, lo, hi, strict_lo in (("statistics.alpha", 0.0, 1.0, True), ("statistics.lfc_threshold", 0.0, math.inf, False)):
        raw_v = cfg[key]
        if isinstance(raw_v, bool):
            raise ReproError(f"{key}: {raw_v!r} must be a number.")
        try:
            val = float(raw_v)
        except (TypeError, ValueError) as exc:
            raise ReproError(f"{key}: {raw_v!r} must be a number.") from exc
        if not math.isfinite(val) or (val <= lo if strict_lo else val < lo) or val > hi:
            bound = f"({lo}, {hi}]" if strict_lo else f">= {lo}"
            raise ReproError(f"{key}: {val!r} must be {bound}.")
        cfg[key] = val
    n_sv = cfg["preprocessing.n_sv"]
    if n_sv != "auto" and (isinstance(n_sv, bool) or not isinstance(n_sv, int) or n_sv < 0):
        raise ReproError(f"preprocessing.n_sv: {n_sv!r} must be 'auto' or a non-negative integer.")
    raw_top = cfg["figure.top_labels"]
    if isinstance(raw_top, bool) or not isinstance(raw_top, int) or raw_top < 0:
        raise ReproError(f"figure.top_labels: {raw_top!r} must be a non-negative integer.")
    cov = cfg["statistics.covariates"]
    cfg["statistics.covariates"] = [cov] if isinstance(cov, str) else list(cov or [])
    if cfg["statistics.paired_by"] in (None, False, ""):
        cfg["statistics.paired_by"] = "none"
    return cfg, prov
