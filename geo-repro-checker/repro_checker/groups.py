"""Turn GEO sample metadata into case / control labels and a model design, logging every judgement call."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ambiguity import AmbiguityLog
from .errors import ReproError
from .spec import MethodsSpec


def describe_samples(meta: pd.DataFrame, max_values: int = 8) -> pd.DataFrame:
    """One row per metadata field: how many distinct values, and the most common ones."""
    rows = []
    for col in meta.columns:
        counts = meta[col].fillna("").astype(str).value_counts()
        shown = ", ".join(f"{k!r}x{v}" for k, v in counts.head(max_values).items())
        if len(counts) > max_values:
            shown += ", ..."
        rows.append({"field": col, "n_distinct": len(counts), "values": shown})
    return pd.DataFrame(rows).sort_values("n_distinct").reset_index(drop=True)


def _norm(value) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def assign_groups(meta: pd.DataFrame, spec: MethodsSpec, log: AmbiguityLog) -> pd.Series:
    column = spec.get("groups.column")
    case, control = spec.get("groups.case"), spec.get("groups.control")
    if column is None or case is None or control is None:
        raise ReproError(
            "Spec needs groups.column, groups.case and groups.control. Available fields:\n"
            + describe_samples(meta).to_string(index=False)
        )
    lowered = {c.lower(): c for c in meta.columns}
    col = lowered.get(_norm(column))
    if col is None:
        raise ReproError(
            f"groups.column {column!r} is not a metadata field. Available fields:\n"
            + describe_samples(meta).to_string(index=False)
        )

    exclude = set(spec.get("groups.exclude", []) or [])
    meta = meta.drop(index=[g for g in exclude if g in meta.index])
    flt = spec.get("groups.filter") or {}
    if isinstance(flt, dict) and flt:
        for f_col, f_val in flt.items():
            fc = lowered.get(_norm(f_col))
            if fc is None:
                raise ReproError(
                    f"groups.filter field {f_col!r} is not a metadata field. Available fields:\n"
                    + describe_samples(meta).to_string(index=False)
                )
            allowed = {_norm(v) for v in (f_val if isinstance(f_val, list) else [f_val])}
            keep = meta[fc].fillna("").astype(str).map(_norm).isin(allowed)
            dropped = int((~keep).sum())
            if dropped:
                log.add("groups", f"groups.filter ({fc}={f_val!r}) excluded {dropped} samples.", "Filtered before group assignment.", "low", None, "data")
            meta = meta[keep]
    raw = meta[col].fillna("").astype(str)
    norm = raw.map(_norm)

    # variants of the same label that only differ by case or whitespace
    variants = raw.groupby(norm).agg(lambda s: sorted(set(s)))
    merged = {k: v for k, v in variants.items() if len(v) > 1}
    if merged:
        log.add(
            "groups",
            f"Labels in '{col}' differ only by case/whitespace: {list(merged.values())[:4]}.",
            "Treated them as the same group.",
            "low",
            None,
            "data",
        )

    def match_one(label: str, which: str) -> pd.Series:
        text = str(label)
        if text.startswith("regex:"):
            pat = text[6:]
            try:
                rx = re.compile(pat, re.I)
            except re.error as exc:
                raise ReproError(f"Invalid {which} regex {pat!r} in field '{col}': {exc}") from exc
            # Python's engine, not the one behind the pandas string dtype: Arrow's lacks lookarounds
            mask = raw.map(lambda v: bool(rx.search(v))).astype(bool)
            if mask.any():
                return mask
            raise ReproError(f"No sample matches {which} regex {pat!r} in field '{col}'. Observed values: {sorted(set(raw))[:15]}")
        target = _norm(text)
        mask = norm == target
        if mask.any():
            return mask
        mask = norm.str.contains(re.escape(target), regex=True)
        if mask.any():
            log.add(
                "groups",
                f"No sample has {col} == {label!r}; found {int(mask.sum())} by substring match ({sorted(set(raw[mask]))[:4]}).",
                f"Used the substring match for the {which} group.",
                "high",
                None,
                "data",
            )
            return mask
        raise ReproError(
            f"No sample matches {which} label {label!r} in field '{col}'. "
            f"Observed values: {sorted(set(raw))[:15]}"
        )

    def match(spec_val, which: str) -> pd.Series:
        items = list(spec_val) if isinstance(spec_val, (list, tuple)) else [spec_val]
        mask = pd.Series(False, index=meta.index)
        for item in items:
            mask = mask | match_one(item, which)
        return mask

    is_case, is_ctrl = match(case, "case"), match(control, "control")
    both = is_case & is_ctrl
    if both.any():
        raise ReproError(f"{int(both.sum())} samples match both {case!r} and {control!r}; use more specific labels.")

    labels = pd.Series(index=meta.index, dtype=object)
    labels[is_case] = "case"
    labels[is_ctrl] = "control"
    left_out = labels[labels.isna()].index.tolist()
    if left_out:
        seen = sorted(set(raw[left_out]))
        log.add(
            "groups",
            f"{len(left_out)} of {len(meta)} samples are in neither group (values in '{col}': {seen[:6]}).",
            f"Excluded them: {left_out[:10]}{' ...' if len(left_out) > 10 else ''}. If the paper used them (e.g. as a third arm or for normalisation), the comparison will differ.",
            "medium",
            None,
            "data",
        )
    labels = labels.dropna()
    n_case, n_ctrl = int((labels == "case").sum()), int((labels == "control").sum())
    if min(n_case, n_ctrl) < 2:
        raise ReproError(f"Need at least 2 samples per group; found {n_case} case and {n_ctrl} control.")
    if min(n_case, n_ctrl) < 4:
        log.add(
            "groups",
            f"Very small groups ({n_case} vs {n_ctrl}); p-values are fragile and the test choice matters more.",
            "Proceeded.",
            "medium",
            None,
            "data",
        )
    return labels


# --------------------------------------------------------------------------- design (pairing, covariates)
@dataclass
class Design:
    labels: pd.Series  # 'case' / 'control', after any samples were dropped for pairing or missing covariates
    covariates: pd.DataFrame | None  # numeric model columns (subject dummies + covariates), no intercept
    subject: pd.Series | None  # pairing id per sample when the analysis is paired


def metadata_field(meta: pd.DataFrame, name: str) -> str:
    """The metadata column called `name`, ignoring case and spacing."""
    lowered = {c.lower(): c for c in meta.columns}
    col = lowered.get(_norm(name))
    if col is None:
        raise ReproError(f"{name!r} is not a metadata field. Available fields:\n" + describe_samples(meta).to_string(index=False))
    return col


def detect_pairing_fields(meta: pd.DataFrame, labels: pd.Series) -> list[str]:
    """Metadata fields whose values occur exactly once in each group for (nearly) every value: patient/subject ids."""
    found = []
    for col in meta.columns:
        v = meta.loc[labels.index, col].fillna("").astype(str)
        if (v == "").all():
            continue
        tab = pd.crosstab(v, labels)
        if tab.shape[0] < 3 or not {"case", "control"} <= set(tab.columns):
            continue
        both_once = int(((tab["case"] == 1) & (tab["control"] == 1)).sum())
        if both_once >= 3 and both_once / len(tab) >= 0.8:
            found.append(col)
    # fields that partition the samples identically (e.g. patient id and a per-patient age) are one candidate
    unique, seen = [], set()
    for col in found:
        v = meta.loc[labels.index, col].fillna("").astype(str)
        partition = frozenset(frozenset(idx) for idx in v.groupby(v).groups.values())
        if partition not in seen:
            seen.add(partition)
            unique.append(col)
    return unique


_MISSING = {"", "na", "nan", "n/a", "none", "unknown", "null"}


def build_design(meta, labels: pd.Series, covariates, paired_by, log: AmbiguityLog) -> Design:
    labels = labels.copy()
    covariates = [covariates] if isinstance(covariates, str) else list(covariates or [])
    pair_on = None if paired_by in (None, "none", False) else paired_by

    # covariates with missing values: drop those samples
    cov_cols = {}
    for name in covariates:
        col = metadata_field(meta, name)
        raw = meta.loc[labels.index, col]
        missing = raw.isna() | raw.astype(str).str.strip().str.lower().isin(_MISSING)
        if missing.any():
            log.add(
                "groups",
                f"Covariate '{col}' is missing for {int(missing.sum())} samples ({list(raw.index[missing])[:6]}).",
                "Dropped those samples from the adjusted analysis.",
                "medium",
                "statistics.covariates",
                "data",
            )
            labels = labels[~missing.reindex(labels.index).fillna(False)]
        cov_cols[name] = col

    subject = None
    if pair_on is not None:
        col = metadata_field(meta, pair_on)
        subj = meta.loc[labels.index, col].fillna("").astype(str)
        tab = pd.crosstab(subj, labels).reindex(columns=["case", "control"], fill_value=0)
        good = set(tab.index[(tab["case"] > 0) & (tab["control"] > 0) & (tab.index != "")])
        orphans = labels.index[~subj.isin(good)]
        if len(orphans):
            log.add(
                "groups",
                f"{len(orphans)} samples have no partner in the other group by '{col}': {list(orphans)[:8]}.",
                "Dropped them from the paired analysis.",
                "medium",
                "statistics.paired_by",
                "data",
            )
            labels = labels.drop(index=orphans)
        subject = subj.loc[labels.index]
        if subject.nunique() < 2:
            raise ReproError(f"Paired analysis by '{col}' needs at least 2 subjects with samples in both groups.")
        if (pd.crosstab(subject, labels) > 1).any(axis=None):
            log.add(
                "groups",
                f"Some subjects have several samples in one group (by '{col}').",
                "Treated them as replicates: one subject effect, all samples kept.",
                "low",
                "statistics.paired_by",
                "data",
            )

    n_case, n_ctrl = int((labels == "case").sum()), int((labels == "control").sum())
    if min(n_case, n_ctrl) < 2:
        raise ReproError(f"After design filtering only {n_case} case / {n_ctrl} control samples remain.")

    blocks = []
    if subject is not None:
        blocks.append(pd.get_dummies(subject, prefix="subj", drop_first=True).astype(float))
    is_case = (labels == "case").astype(float)
    for col in cov_cols.values():
        s = meta.loc[labels.index, col]
        num = pd.to_numeric(s, errors="coerce")
        if np.isfinite(num).all():
            std = float(num.std(ddof=0))
            if num.nunique() < 2 or not np.isfinite(std) or std == 0.0:
                log.add("groups", f"Covariate '{col}' is constant in the analysed samples.", "Ignored it.", "low", "statistics.covariates", "data")
                continue
            block = ((num - num.mean()) / std).to_frame(col)
        else:
            raw_cat = s.astype(str)
            norm_cat = raw_cat.map(_norm)
            variants = raw_cat.groupby(norm_cat).agg(lambda vals: sorted(set(vals)))
            merged_cat = {k: v for k, v in variants.items() if len(v) > 1}
            if merged_cat:
                log.add(
                    "groups",
                    f"Covariate '{col}' has case/whitespace variants: {list(merged_cat.values())[:4]}.",
                    "Normalized them before encoding.",
                    "low",
                    "statistics.covariates",
                    "data",
                )
            block = pd.get_dummies(norm_cat, prefix=col, drop_first=True).astype(float)
            if block.shape[1] == 0:
                log.add("groups", f"Covariate '{col}' has a single level in the analysed samples.", "Ignored it.", "low", "statistics.covariates", "data")
                continue
        for c in block.columns:
            r = np.corrcoef(block[c].to_numpy(float), is_case.to_numpy(float))[0, 1] if block[c].std() > 0 else 0.0
            if abs(r) > 0.8:
                log.add(
                    "groups",
                    f"Covariate '{c}' is strongly associated with the case/control label (r = {r:.2f}).",
                    "Kept it in the model; the group effect is estimated with little independent information, so p-values will be unstable.",
                    "high",
                    "statistics.covariates",
                    "data",
                )
        blocks.append(block)
    cov = pd.concat(blocks, axis=1) if blocks else None
    return Design(labels, cov, subject)
