"""Does the result survive losing one sample (or one subject, in a paired design)?

A reproduced result that flips when a single sample is removed is not reproducing the biology;
it is reproducing an outlier. This also hints at whether the authors may have excluded a sample.
"""
from __future__ import annotations

import random
from collections import Counter

import pandas as pd

from .analysis import Analyzer
from .claims import evaluate_claims, verdict
from .errors import ReproError
from .groups import Design

MIN_JACCARD_OK = 0.80


def leave_one_out(an: Analyzer, cfg: dict, claims: dict | None, design: Design, max_units: int = 60, seed: int = 0):
    """Return (runs, per-gene stability, summary). Units are subjects when paired, else samples."""
    base_de, base_sig = an.significant(cfg)
    base_set = set(base_sig[base_sig].index)
    base_verdict = verdict(evaluate_claims(base_de, base_sig, claims))

    if design.subject is not None:
        units = {u: list(idx) for u, idx in design.subject.groupby(design.subject).groups.items()}
        unit_name = "subject"
    else:
        units = {s: [s] for s in design.labels.index}
        unit_name = "sample"
    keys = list(units)
    sampled = len(keys) > max_units
    if sampled:
        keys = random.Random(seed).sample(keys, max_units)

    rows, freq = [], Counter()
    for u in keys:
        try:
            de, sig = an.significant(cfg, exclude=frozenset(units[u]))
        except ReproError:
            continue  # removing this unit leaves too few samples to fit the model
        s = set(sig[sig].index)
        checks = evaluate_claims(de, sig, claims)
        rows.append(
            dict(
                removed=u,
                n_removed=len(units[u]),
                n_sig=len(s),
                jaccard=len(s & base_set) / len(s | base_set) if (s | base_set) else 1.0,
                verdict=verdict(checks),
                claims_passed=sum(c["passed"] for c in checks),
            )
        )
        freq.update(s)
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs, pd.Series(dtype=float), {}

    gene_stability = pd.Series({g: freq[g] / len(runs) for g in base_set}, dtype=float).sort_values()
    summary = dict(
        unit=unit_name,
        n_runs=len(runs),
        sampled=sampled,
        baseline_n_sig=len(base_set),
        n_sig_min=int(runs["n_sig"].min()),
        n_sig_max=int(runs["n_sig"].max()),
        min_jaccard=float(runs["jaccard"].min()),
        median_jaccard=float(runs["jaccard"].median()),
        baseline_verdict=base_verdict,
        verdict_flips=int((runs["verdict"] != base_verdict).sum()),
        fragile_genes=int((gene_stability < 0.9).sum()),
        most_influential=runs.sort_values("jaccard").head(3)["removed"].astype(str).tolist(),
    )
    return runs, gene_stability, summary
