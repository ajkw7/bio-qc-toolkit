"""Which ambiguities actually matter? Vary each unpinned choice and measure the damage."""
from __future__ import annotations

import itertools
import math
import random

import pandas as pd

from .ambiguity import AmbiguityLog
from .analysis import PRE_KEYS, Analyzer
from .claims import evaluate_claims
from .errors import ReproError
from .spec import VARIABLE

# Checked on 14 GEO series (validation/calibrate_sensitivity.py). Where the median leave-one-out overlap was at least 0.8
# (8 series), 5 % measurement noise never crossed these limits; in the other 6 it did in 83-100 % of runs, and looser
# limits did not fix that. report.py therefore warns when the hit list is unstable.
CONSEQUENTIAL_REL_CHANGE = 0.10
CONSEQUENTIAL_JACCARD = 0.80


def free_params(prov: dict, variable: dict | None = None) -> list[str]:
    """Parameters the paper (spec) did not pin down."""
    variable = VARIABLE if variable is None else variable
    return [k for k in variable if prov.get(k) != "spec"]


def _jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _summarise(an: Analyzer, cfg: dict, claims: dict | None, base_set: set) -> dict:
    de, sig = an.significant(cfg)
    s = set(sig[sig].index)
    checks = evaluate_claims(de, sig, claims)
    return dict(
        n_sig=len(s),
        n_up=int((sig & (de["log2FC"] > 0)).sum()),
        n_down=int((sig & (de["log2FC"] < 0)).sum()),
        jaccard=_jaccard(s, base_set),
        claims_passed=sum(c["passed"] for c in checks),
        claims_total=len(checks),
        reproduces=bool(checks) and all(c["passed"] for c in checks),
    )


def one_at_a_time(an: Analyzer, cfg: dict, prov: dict, claims: dict | None, variable: dict | None = None) -> pd.DataFrame:
    variable = VARIABLE if variable is None else variable
    de0, sig0 = an.significant(cfg)
    base = set(sig0[sig0].index)
    base_n = len(base)
    rows = []
    for key in free_params(prov, variable):
        for alt in variable[key][0]:
            if alt == cfg[key]:
                continue
            try:
                r = _summarise(an, {**cfg, key: alt}, claims, base)
            except ReproError:
                continue
            r.update(param=key, value=alt, baseline=cfg[key], baseline_n_sig=base_n, rel_change_n_sig=(r["n_sig"] - base_n) / max(base_n, 1))
            rows.append(r)
    cols = ["param", "baseline", "value", "baseline_n_sig", "n_sig", "rel_change_n_sig", "n_up", "n_down", "jaccard", "claims_passed", "claims_total", "reproduces"]
    return pd.DataFrame(rows, columns=cols)


def attach_impacts(log: AmbiguityLog, oat: pd.DataFrame) -> None:
    """Write measured impact onto every ambiguity that concerns a varied parameter."""
    if oat.empty:
        return
    for param, g in oat.groupby("param"):
        impact = {
            "max_rel_change_n_sig": float(g["rel_change_n_sig"].abs().max()),
            "min_jaccard": float(g["jaccard"].min()),
            "reproduces_claims_under": [str(v) for v in g.loc[g["reproduces"], "value"]],
        }
        impact["consequential"] = bool(
            impact["max_rel_change_n_sig"] > CONSEQUENTIAL_REL_CHANGE or impact["min_jaccard"] < CONSEQUENTIAL_JACCARD
        )
        for entry in log.for_param(param):
            if entry.source == "tool_limit":
                continue
            entry.measured_impact = impact


def grid_search(an: Analyzer, cfg: dict, prov: dict, claims: dict | None, variable: dict | None = None, max_combos: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Full factorial over the unpinned parameters (needs claims to be meaningful)."""
    variable = VARIABLE if variable is None else variable
    keys = free_params(prov, variable)
    if not keys:
        return pd.DataFrame()
    # slowest-changing first: data preparation, then the design, then the test, so cached steps get reused
    keys.sort(key=lambda k: 0 if k in PRE_KEYS else {"statistics.paired_by": 1, "statistics.test": 2, "statistics.multiple_testing": 3}.get(k, 4))
    value_lists = []
    for k in keys:
        opts = list(variable[k][0])
        if cfg[k] not in opts:
            opts.insert(0, cfg[k])
        value_lists.append(opts)
    total = math.prod(len(v) for v in value_lists)
    if total <= max_combos:
        combos = list(itertools.product(*value_lists))
    else:
        rng = random.Random(seed)
        seen: set[tuple[int, ...]] = set()
        combos = []
        while len(combos) < max_combos:
            idx = tuple(rng.randrange(len(v)) for v in value_lists)
            if idx not in seen:
                seen.add(idx)
                combos.append(idx)
        combos = [tuple(value_lists[j][i] for j, i in enumerate(idx)) for idx in sorted(combos)]
    de0, sig0 = an.significant(cfg)
    base = set(sig0[sig0].index)
    rows = []
    for combo in combos:
        c = {**cfg, **dict(zip(keys, combo))}
        try:
            r = _summarise(an, c, claims, base)
        except ReproError:
            continue
        r.update(dict(zip(keys, combo)))
        rows.append(r)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values(["claims_passed", "jaccard"], ascending=False, kind="stable").reset_index(drop=True)


def grid_marginals(grid: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Share of grid configurations that reproduce the claims, per parameter value.

    A value with a much higher share than its alternatives is something the paper must have used;
    a flat share means that choice does not matter for the claims.
    """
    if grid.empty or not grid["reproduces"].any():
        return pd.DataFrame(columns=["param", "value", "share_reproducing", "n_configs"])
    rows = []
    for k in keys:
        for value, g in grid.groupby(k):
            rows.append(dict(param=k, value=value, share_reproducing=float(g["reproduces"].mean()), n_configs=len(g)))
    return pd.DataFrame(rows)
