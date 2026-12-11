"""Optional: let an LLM propose analysis parameters from the free-text methods.

Nothing the model says is trusted on its own. Each proposal must come with a quote, and the quote must
appear verbatim (ignoring case and whitespace) in the methods text you supplied; the value must also be
one the checker understands. Proposals that fail either test are dropped and the drop is logged.
Accepted proposals enter the same path as the built-in regex hints, so they are logged, shown with their
evidence, and varied in the sensitivity run unless you pin the value in the spec.

Needs the `anthropic` package and ANTHROPIC_API_KEY, or pass your own `complete(prompt) -> str`.
"""
from __future__ import annotations

import json
import os
import re

from .ambiguity import AmbiguityLog
from .errors import ReproError
from .spec import VALID, Hint

DEFAULT_MODEL = "claude-sonnet-4-5"

NUMERIC = {"statistics.alpha", "statistics.lfc_threshold"}
ALLOWED = {
    k: set(VALID[k])
    for k in (
        "preprocessing.log_transform",
        "preprocessing.normalization",
        "preprocessing.filter",
        "preprocessing.probe_collapse",
        "preprocessing.multi_gene",
        "statistics.test",
        "statistics.multiple_testing",
    )
}

SYSTEM = (
    "You extract analysis parameters from the methods section of a gene-expression paper. "
    "Reply with a JSON array only. Each element: {\"param\": ..., \"value\": ..., \"quote\": ...}. "
    "`quote` must be copied exactly from the text. Only include a parameter if the text states it. "
    "Allowed params and values: "
    + "; ".join(f"{k}: {sorted(map(str, v))}" for k, v in ALLOWED.items())
    + "; statistics.alpha: a number (the significance threshold); "
    "statistics.lfc_threshold: a number on the LOG2 scale (convert fold change, e.g. 2-fold -> 1.0). "
    "If nothing is stated, reply []."
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _anthropic_complete(model: str):
    try:
        import anthropic
    except ImportError as exc:
        raise ReproError("LLM extraction needs the `anthropic` package (pip install anthropic).") from exc
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ReproError("LLM extraction needs ANTHROPIC_API_KEY in the environment.")
    client = anthropic.Anthropic()

    def complete(text: str) -> str:
        msg = client.messages.create(model=model, max_tokens=1500, system=SYSTEM, messages=[{"role": "user", "content": text}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    return complete


def _extract_json_array(raw: str) -> tuple[list | None, bool]:
    """Decode the first valid JSON parameter array in `raw` without greedy regex failures."""
    decoder = json.JSONDecoder()
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw)
    saw_bracket = False
    empty_found = False
    for i, ch in enumerate(cleaned):
        if ch != "[":
            continue
        saw_bracket = True
        try:
            obj, _ = decoder.raw_decode(cleaned, i)
            if isinstance(obj, list):
                if obj and all(isinstance(x, dict) for x in obj):
                    return obj, False
                if len(obj) == 0:
                    empty_found = True
        except json.JSONDecodeError:
            continue
    if empty_found:
        return [], False
    return ([], True) if saw_bracket else ([], False)


def parse_and_verify(raw: str, methods_text: str) -> tuple[list[Hint], int]:
    """Return (verified hints, number of rejected proposals)."""
    items, parse_failed = _extract_json_array(raw)
    if parse_failed:
        return [], 1
    haystack = _norm(methods_text)
    hints, rejected = [], 0
    for item in items if isinstance(items, list) else []:
        try:
            param, value, quote = item["param"], item["value"], str(item["quote"])
        except (KeyError, TypeError):
            rejected += 1
            continue
        if not quote.strip() or _norm(quote) not in haystack:
            rejected += 1
            continue
        if param in NUMERIC:
            try:
                value = float(value)
            except (TypeError, ValueError):
                rejected += 1
                continue
            if not (0 <= value <= (1 if param == "statistics.alpha" else 10)):
                rejected += 1
                continue
        elif param not in ALLOWED or value not in ALLOWED[param]:
            rejected += 1
            continue
        hints.append(Hint(param, value, f"{quote.strip()} [LLM-extracted, quote verified]"))
    return hints, rejected


def llm_hints(methods_text: str, log: AmbiguityLog, complete=None, model: str | None = None) -> list[Hint]:
    if not methods_text.strip():
        return []
    resolved_model = model or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODEL
    complete = complete or _anthropic_complete(resolved_model)
    try:
        raw = complete(f"Methods text:\n\n{methods_text}")
    except Exception as exc:
        raise ReproError(f"LLM extraction failed: {exc}") from exc
    hints, rejected = parse_and_verify(raw, methods_text)
    if rejected:
        log.add(
            "methods",
            f"{rejected} LLM-proposed parameter(s) were rejected: the evidence quote is not in the methods text, or the value is not one the checker supports.",
            "Ignored them.",
            "low",
            None,
            "tool_limit",
        )
    if hints:
        log.add(
            "methods",
            f"{len(hints)} parameter hint(s) came from LLM extraction of the methods text (quotes verified verbatim, but the interpretation is the model's).",
            "Used them like regex hints: inferred, logged, and varied in the sensitivity run until you pin them in the spec.",
            "low",
            None,
            "methods_text",
        )
    return hints
