"""Turn raw per-image metrics into 0-100 quality scores relative to the experiment.

Scores
------
Every dimension is converted to a "badness" z (0 = typical for the experiment, larger =
worse) and then mapped with ``score = 100 / (1 + (z / 3)**2)``. So 100 is typical, 50 is
3 robust standard deviations out (the default flag line), 20 is 6 out.

* blur          one-sided: only images *less* sharp than the experiment median are penalised
* illumination  absolute thresholds on how uneven the background field is (plus patchiness
                ``illum_resid``), combined with an experiment-relative outlier check and
                brightfield background white-balance drift (``bg_lab_*``)
* staining      two-sided: foreground stain intensity or colour too high *or* too low
                versus the median, with signed ``staining_z`` and ``staining_driver``

"Robust" means median / MAD, so a few bad images do not drag the reference with them.
Blur and staining are relative to the group unless a reference profile is provided via
:func:`fit_reference` / :func:`load_reference`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]

# feature -> (absolute scale floor, relative scale floor as fraction of |median|)
BLUR_FEATURES: Dict[str, Tuple[float, float]] = {
    "log10_lap_var": (0.03, 0.0),
    "log10_tenengrad": (0.03, 0.0),
    "log10_edge_sharp": (0.03, 0.0),
}
STAIN_FEATURES: Dict[str, Tuple[float, float]] = {
    "log10_obj_integrated": (0.03, 0.0),
    "log10_fg_od": (0.03, 0.0),
    "hed_h": (0.003, 0.05),
    "hed_e": (0.003, 0.05),
    "fg_lab_a": (1.0, 0.0),
    "fg_lab_b": (1.0, 0.0),
}
WHITE_BALANCE_FEATURES: Dict[str, Tuple[float, float]] = {
    "bg_lab_a": (0.5, 0.0),
    "bg_lab_b": (0.5, 0.0),
}


@dataclass
class ScoringConfig:
    """Tunable thresholds. Defaults are conservative starting points, not universal truths."""

    min_group_size: int = 4  # relative (blur, staining) scores need at least this many images
    flag_below: float = 50.0  # a dimension scoring below this is flagged
    blur_flag_below: Optional[float] = None
    illum_flag_below: Optional[float] = None
    staining_flag_below: Optional[float] = None
    z_half: float = 3.0  # robust z at which a dimension scores 50
    # illumination: value of each metric that counts as "bad" on its own (score 50)
    illum_cv: float = 0.10
    illum_range: float = 0.30
    illum_tilt: float = 0.20
    illum_vignette: float = 0.25
    illum_resid: float = 0.10
    saturation_frac: float = 0.005  # flag if more than this fraction of pixels is at sensor max
    clip_lo_frac: float = 0.95  # flag underexposed/dead frames if more than this fraction is <= 0
    min_snr: Optional[float] = None  # optional minimum fluorescence SNR (linear ratio)
    flag_empty: bool = False  # if True, include no_foreground in flagged=True
    # multiplies the minimum spread used for blur, staining and relative illumination z-scores.
    floor_mult: float = 1.0

    def threshold_for(self, dim: str) -> float:
        """Flagging score threshold for ``dim`` ('blur', 'illumination', or 'staining')."""
        mapping = {
            "blur": self.blur_flag_below,
            "illumination": self.illum_flag_below,
            "staining": self.staining_flag_below,
        }
        override = mapping.get(dim)
        return float(self.flag_below if override is None else override)

    def to_dict(self) -> Dict[str, object]:
        """Serialize config to a plain JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ScoringConfig":
        """Construct from a dict, rejecting unknown keys."""
        valid = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - valid)
        if unknown:
            raise ValueError(f"unknown ScoringConfig key(s): {unknown}")
        return cls(**data)

    @classmethod
    def from_file(cls, path: PathLike) -> "ScoringConfig":
        """Load config from a JSON or YAML file."""
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yml", ".yaml"):
            try:
                import yaml  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ValueError(
                    f"cannot load YAML config {p.name}: PyYAML is not installed (use JSON or install pyyaml)"
                ) from exc
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f"config file {p} must contain a mapping/object")
        return cls.from_dict(data)


def _robust_z(
    values: pd.Series,
    floor_abs: float,
    floor_rel: float = 0.0,
    mult: float = 1.0,
    ref_stats: Optional[Dict[str, float]] = None,
) -> pd.Series:
    v = values.to_numpy(dtype=float)
    ok = np.isfinite(v)
    if ref_stats is not None:
        med = float(ref_stats["median"])
        mad = float(ref_stats["mad"])
    else:
        if ok.sum() < 3:
            return pd.Series(np.nan, index=values.index)
        med = float(np.median(v[ok]))
        mad = float(1.4826 * np.median(np.abs(v[ok] - med)))
    scale = max(mad, mult * floor_abs, mult * floor_rel * abs(med), 1e-12)
    return (values - med) / scale


def _to_score(bad, half: float):
    return 100.0 / (1.0 + (bad / half) ** 2)


def _present(g: pd.DataFrame, feats: Dict[str, Tuple[float, float]], ref_group: Optional[Dict[str, dict]] = None):
    out = []
    for f in feats:
        if f not in g.columns:
            continue
        if ref_group and f in ref_group and g[f].notna().sum() >= 1:
            out.append(f)
        elif g[f].notna().sum() >= 3:
            out.append(f)
    return out


def _illum_comp(g: pd.DataFrame, cfg: ScoringConfig) -> pd.Series:
    parts = [
        g["illum_cv"] / cfg.illum_cv,
        g["illum_range"] / cfg.illum_range,
        g["illum_tilt"] / cfg.illum_tilt,
        g["illum_vignette"].abs() / cfg.illum_vignette,
    ]
    if "illum_resid" in g.columns:
        parts.append(g["illum_resid"].fillna(0.0) / cfg.illum_resid)
    return pd.Series(np.maximum.reduce(parts), index=g.index)


def _group_feature_stats(g: pd.DataFrame, cfg: ScoringConfig) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    all_feats = {**BLUR_FEATURES, **STAIN_FEATURES, **WHITE_BALANCE_FEATURES}
    for feat in all_feats:
        if feat not in g.columns:
            continue
        v = g[feat].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if len(v) >= 3:
            med = float(np.median(v))
            mad = float(1.4826 * np.median(np.abs(v - med)))
            stats[feat] = {"median": med, "mad": mad, "n": int(len(v))}
    if {"illum_cv", "illum_range", "illum_tilt", "illum_vignette"}.issubset(g.columns):
        comp = _illum_comp(g, cfg).to_numpy(dtype=float)
        comp = comp[np.isfinite(comp)]
        if len(comp) >= 3:
            med = float(np.median(comp))
            mad = float(1.4826 * np.median(np.abs(comp - med)))
            stats["illum_comp"] = {"median": med, "mad": mad, "n": int(len(comp))}
    return stats


def fit_reference(df: pd.DataFrame, config: Optional[ScoringConfig] = None) -> Dict[str, object]:
    """Compute per-group (and overall) median/MAD reference statistics from a scored table.

    ``float_scales`` holds the full-scale value each group's float images were divided by (None if it has none),
    so that a later run can use the same one. It is left out if the table does not carry that information.
    """
    cfg = config or ScoringConfig()
    good = df[df["error"].isna()] if "error" in df.columns else df
    groups: Dict[str, Dict[str, Dict[str, float]]] = {}
    if "group" in good.columns:
        for name, g in good.groupby("group", sort=False):
            st = _group_feature_stats(g, cfg)
            if st:
                groups[str(name)] = st
    overall = _group_feature_stats(good, cfg)
    ref: Dict[str, object] = {"version": 1, "groups": groups, "overall": overall}
    if "_float_scale" in good.columns:
        by_group = good.groupby("group", sort=False) if "group" in good.columns else []
        ref["float_scales"] = {str(name): _common_scale(g["_float_scale"]) for name, g in by_group}
        ref["overall_float_scale"] = _common_scale(good["_float_scale"])
    return ref


def _common_scale(scales: pd.Series) -> Optional[float]:
    """The one float scale in use, or None if there is none or more than one."""
    used = scales.dropna().unique()
    return float(used[0]) if len(used) == 1 else None


def reference_float_scale(reference: Dict[str, object], group_name: str) -> Optional[float]:
    """Float scale behind the statistics that ``group_name`` is scored against, or None if it is not known."""
    if group_name in reference.get("groups", {}):
        return reference.get("float_scales", {}).get(group_name)
    return reference.get("overall_float_scale")


def save_reference(ref: Dict[str, object], path: PathLike) -> None:
    """Save a reference profile dictionary as formatted JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ref, indent=2), encoding="utf-8")


def load_reference(path: PathLike) -> Dict[str, object]:
    """Load and validate a reference profile JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "groups" not in data or "overall" not in data:
        raise ValueError(f"invalid reference profile in {path}")
    return data


def _resolve_ref_group(reference: Optional[Dict[str, object]], group_name: str) -> Optional[Dict[str, dict]]:
    if not reference:
        return None
    groups = reference.get("groups", {})
    if group_name in groups:
        return groups[group_name]
    return reference.get("overall") or None


def score_table(
    df: pd.DataFrame,
    config: Optional[ScoringConfig] = None,
    reference: Optional[Dict[str, object]] = None,
) -> pd.DataFrame:
    """Add score, z and flag columns to a table of raw metrics (one row per image).

    ``df`` needs ``group``, ``error`` and the metric columns from
    :func:`microqc.metrics.analyze_image`. Statistics are computed within each group
    (or against ``reference`` when provided).
    """
    cfg = config or ScoringConfig()
    out = df.copy()
    for col in ("blur_z", "staining_z", "illum_index", "blur_score", "illumination_score", "staining_score"):
        out[col] = np.nan
    out["staining_driver"] = pd.Series(None, index=out.index, dtype=object)
    out["group_n"] = 0

    good = out[out["error"].isna()]
    for group_name, g in good.groupby("group", sort=False):
        idx = g.index
        n = len(g)
        out.loc[idx, "group_n"] = n
        ref_group = _resolve_ref_group(reference, str(group_name))
        relative_ok = n >= cfg.min_group_size or ref_group is not None

        # --- illumination: absolute thresholds, relative outlier check, and brightfield white balance
        comp = _illum_comp(g, cfg)
        bad = cfg.z_half * comp
        if relative_ok:
            ref_comp = ref_group.get("illum_comp") if ref_group else None
            bad = np.maximum(
                bad,
                _robust_z(comp, 0.25, mult=cfg.floor_mult, ref_stats=ref_comp).clip(lower=0).fillna(0),
            )
            wb_feats = _present(g, WHITE_BALANCE_FEATURES, ref_group)
            if wb_feats:
                wb_zs = pd.concat(
                    [
                        _robust_z(
                            g[f],
                            *WHITE_BALANCE_FEATURES[f],
                            mult=cfg.floor_mult,
                            ref_stats=ref_group.get(f) if ref_group else None,
                        )
                        for f in wb_feats
                    ],
                    axis=1,
                )
                wb_worst = wb_zs.abs().max(axis=1, skipna=True).fillna(0)
                bad = np.maximum(bad, wb_worst)

        out.loc[idx, "illum_index"] = comp
        out.loc[idx, "illumination_score"] = _to_score(bad, cfg.z_half)

        if not relative_ok:
            continue

        # --- blur: mean robust z over focus measures, penalise only the sharp->blurry side
        feats = _present(g, BLUR_FEATURES, ref_group)
        if feats:
            zs = pd.concat(
                [
                    _robust_z(
                        g[f],
                        *BLUR_FEATURES[f],
                        mult=cfg.floor_mult,
                        ref_stats=ref_group.get(f) if ref_group else None,
                    )
                    for f in feats
                ],
                axis=1,
            )
            blur_z = zs.mean(axis=1)
            out.loc[idx, "blur_z"] = blur_z
            out.loc[idx, "blur_score"] = _to_score((-blur_z).clip(lower=0), cfg.z_half)

        # --- staining: worst two-sided robust z over foreground stain features (preserving sign & driver)
        feats = _present(g, STAIN_FEATURES, ref_group)
        if feats:
            zs = pd.concat(
                [
                    _robust_z(
                        g[f],
                        *STAIN_FEATURES[f],
                        mult=cfg.floor_mult,
                        ref_stats=ref_group.get(f) if ref_group else None,
                    )
                    for f in feats
                ],
                axis=1,
            )
            zs.columns = feats
            abs_zs = zs.abs()
            all_na = abs_zs.isna().all(axis=1)
            safe_abs = abs_zs.fillna(-1.0)
            best_col = safe_abs.idxmax(axis=1)
            signed_worst = pd.Series(
                [np.nan if na else float(zs.at[r_idx, col]) for r_idx, col, na in zip(zs.index, best_col, all_na)],
                index=idx,
            )
            drivers = pd.Series(
                [None if na else str(col) for col, na in zip(best_col, all_na)],
                index=idx,
                dtype=object,
            )
            adj = 1.0 + 0.1 * float(np.log(len(feats)))
            out.loc[idx, "staining_z"] = signed_worst
            out.loc[idx, "staining_driver"] = drivers
            out.loc[idx, "staining_score"] = _to_score(signed_worst.abs() / adj, cfg.z_half)

    dims = ["blur_score", "illumination_score", "staining_score"]
    out["overall_score"] = out[dims].min(axis=1, skipna=True)

    blur_thr = cfg.threshold_for("blur")
    illum_thr = cfg.threshold_for("illumination")
    stain_thr = cfg.threshold_for("staining")
    min_log_snr = float(np.log10(cfg.min_snr)) if cfg.min_snr is not None and cfg.min_snr > 0 else None

    flags = []
    for _, r in out.iterrows():
        f = []
        if isinstance(r.get("error"), str):
            f.append("error")
        else:
            if pd.notna(r["blur_score"]) and r["blur_score"] < blur_thr:
                f.append("blur")
            if pd.notna(r["illumination_score"]) and r["illumination_score"] < illum_thr:
                f.append("illumination")
            if pd.notna(r["staining_score"]) and r["staining_score"] < stain_thr:
                f.append("staining")
            clip_hi = r.get("clip_frac_hi")
            if pd.notna(clip_hi) and float(clip_hi) > cfg.saturation_frac:
                f.append("saturation")
            clip_lo = r.get("clip_frac_lo")
            if pd.notna(clip_lo) and float(clip_lo) > cfg.clip_lo_frac:
                f.append("underexposed")
            log_snr = r.get("log10_snr")
            if min_log_snr is not None and pd.notna(log_snr) and float(log_snr) < min_log_snr:
                f.append("low_snr")
            if not bool(r.get("fg_valid", False)):
                f.append("no_foreground")
            if reference is None and r["group_n"] < cfg.min_group_size:
                f.append("small_group")
        flags.append(",".join(f))
    out["flags"] = flags
    hard = {"blur", "illumination", "staining", "saturation", "underexposed", "low_snr", "error"}
    if cfg.flag_empty:
        hard.add("no_foreground")
    out["flagged"] = [bool(hard & set(s.split(","))) for s in out["flags"]]
    return out
