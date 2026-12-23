"""Reports and the high-level `validate()` entry point."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .checks import CheckResult, Thresholds, check_plate, worst
from .geometry import PlateFormat
from .io import prepare, unreadable_wells
from .layout import recommend

ICON = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "info": "INFO", "skip": "SKIP"}


@dataclass
class PlateReport:
    plate_id: str
    fmt: PlateFormat
    n_measured: int
    results: list[CheckResult]
    recommendations: list[str] = field(default_factory=list)
    layout_request: dict | None = None
    data: pd.DataFrame | None = None
    context: dict = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        return worst(self.results)

    def get(self, name: str) -> CheckResult | None:
        return next((r for r in self.results if r.name == name), None)

    def to_text(self) -> str:
        head = (f"Plate '{self.plate_id}': {self.fmt.n_wells}-well ({self.fmt.n_rows}x{self.fmt.n_cols}), "
                f"{self.n_measured} wells with data -> {ICON[self.verdict]}")
        lines = [head, "-" * len(head)]
        for r in self.results:
            lines.append(f"  [{ICON[r.status]}] {r.name}: {r.summary}")
        if self.recommendations:
            lines.append("  What to do:")
            lines += [f"   - {x}" for x in self.recommendations]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"plate_id": self.plate_id, "format": self.fmt.n_wells, "n_measured": self.n_measured,
                "verdict": self.verdict, "checks": [r.to_dict() for r in self.results],
                "recommendations": self.recommendations}


@dataclass
class ExperimentReport:
    plates: list[PlateReport]
    experiment_results: list[CheckResult] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return worst([CheckResult("v", p.verdict, "") for p in self.plates] + self.experiment_results)

    def summary_table(self) -> pd.DataFrame:
        rows = []
        for p in self.plates:
            row = {"plate_id": p.plate_id, "wells": p.fmt.n_wells, "verdict": p.verdict}
            for r in p.results:
                row[r.name] = r.status
            rows.append(row)
        return pd.DataFrame(rows)

    def to_text(self) -> str:
        parts = [p.to_text() for p in self.plates]
        if self.experiment_results:
            parts.append("Across plates:\n" + "\n".join(f"  [{ICON[r.status]}] {r.name}: {r.summary}" for r in self.experiment_results))
        return "\n\n".join(parts)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "plates": [p.to_dict() for p in self.plates],
                "experiment": [r.to_dict() for r in self.experiment_results]}


def check_layout_reuse(plates: dict[str, pd.DataFrame]) -> CheckResult | None:
    sigs = {}
    for pid, d in plates.items():
        if "condition" not in d.columns or d["condition"].isna().all():
            return None
        s = d.sort_values(["row", "col"])
        sigs[pid] = tuple(zip(s["row"].astype(int), s["col"].astype(int), s["condition"].astype(str)))
    if len(sigs) < 2:
        return None
    n_unique = len(set(sigs.values()))
    if n_unique == 1:
        return CheckResult("layout_reuse", "warn",
                           f"all {len(sigs)} plates use the identical layout: any positional bias hits the same conditions "
                           "on every plate and will not average out. Use a fresh randomisation per plate.",
                           {"n_plates": len(sigs), "n_distinct_layouts": 1})
    if n_unique < len(sigs):
        return CheckResult("layout_reuse", "warn",
                           f"only {n_unique} distinct layouts across {len(sigs)} plates: repeated layouts let positional bias "
                           "hit the same conditions across plates. Use a fresh randomisation per plate.",
                           {"n_plates": len(sigs), "n_distinct_layouts": n_unique})
    return CheckResult("layout_reuse", "pass", f"{n_unique} distinct layouts across {len(sigs)} plates",
                       {"n_plates": len(sigs), "n_distinct_layouts": n_unique})


def check_cross_plate(reports: list[PlateReport], th: Thresholds) -> list[CheckResult]:
    """Check for cross-plate median drift and Z' degradation across multiple plates."""
    if len(reports) < 2:
        return []
    out: list[CheckResult] = []
    medians = [float(p.data["value"].median()) for p in reports if p.data is not None and len(p.data)]
    if len(medians) >= 2:
        drift_msgs = []
        drift_stats: dict[str, float] = {}
        if len(medians) >= 5:
            rho, p_val = stats.spearmanr(np.arange(len(medians)), medians)
            if np.isfinite(rho) and np.isfinite(p_val):
                drift_stats["trend_rho"] = float(rho)
                drift_stats["trend_p"] = float(p_val)
                if p_val < th.alpha and abs(rho) >= 0.7:
                    drift_msgs.append(f"plate medians trend with plate order (rho={rho:+.2f}, p={p_val:.2g})")

        # Check CV of medians across plates that share the same condition set (or all unlabeled plates)
        cond_sets = []
        for p in reports:
            if p.data is not None and "condition" in p.data.columns and p.data["condition"].notna().any():
                cond_sets.append(frozenset(p.data["condition"].dropna().astype(str).unique()))
            else:
                cond_sets.append(frozenset())
        if len(set(cond_sets)) == 1:
            med_arr = np.asarray(medians, dtype=float)
            mean_med = float(np.mean(np.abs(med_arr)))
            cv = float(np.std(med_arr) / mean_med) if mean_med > 0 else 0.0
            drift_stats["median_cv"] = cv
            if cv > 0.20:
                drift_msgs.append(f"plate-to-plate median CV is {100 * cv:.1f}% (>20%)")

        if drift_msgs:
            out.append(CheckResult("cross_plate_drift", "warn", "; ".join(drift_msgs), drift_stats))
        elif drift_stats:
            cv_txt = f"CV={100 * drift_stats['median_cv']:.1f}%" if "median_cv" in drift_stats else "no order trend"
            out.append(CheckResult("cross_plate_drift", "pass", f"plate medians are consistent across {len(medians)} plates ({cv_txt})", drift_stats))

    zps = []
    for p in reports:
        cq = p.get("control_quality")
        if cq is not None and "z_prime" in cq.stats:
            z = cq.stats["z_prime"]
            if z is not None and math.isfinite(float(z)):
                zps.append(float(z))
    if len(zps) >= 2:
        spread = max(zps) - min(zps)
        zp_stats = {"z_prime_min": min(zps), "z_prime_max": max(zps), "z_prime_spread": spread}
        if spread >= 0.3 and min(zps) < th.zprime_warn:
            out.append(CheckResult(
                "cross_plate_zprime", "warn",
                f"control Z' drops across plates (min={min(zps):.2f}, max={max(zps):.2f})",
                zp_stats,
            ))
        else:
            out.append(CheckResult(
                "cross_plate_zprime", "pass",
                f"control Z' consistent across {len(zps)} plates ({min(zps):.2f} to {max(zps):.2f})",
                zp_stats,
            ))
    return out


def validate(df: pd.DataFrame, size: int | None = None, thresholds: Thresholds | None = None) -> ExperimentReport:
    """Validate every plate in a tidy table (columns: plate_id, row, col, value [, condition, role])."""
    th = thresholds or Thresholds()
    prepped = prepare(df, size)
    unread = unreadable_wells(df)
    reports = []
    for pid, (d, fmt) in prepped.items():
        results, ctx = check_plate(d, th, fmt)
        if pid in unread or len(d) == 0:
            msg = f"wells holding text instead of a number: {unread[pid]}. They are left out; saturated wells are " \
                  "the highest signals, so the plate reads low without them" if pid in unread else "no well has a value"
            results.insert(0, CheckResult("unreadable_wells", "warn" if len(d) else "fail", msg))
        recs, req = recommend(results, ctx, d, fmt)
        reports.append(PlateReport(pid, fmt, len(d), results, recs, req, d, ctx))
    exp = []
    reuse = check_layout_reuse({pid: d for pid, (d, _) in prepped.items()})
    if reuse:
        exp.append(reuse)
    exp.extend(check_cross_plate(reports, th))
    return ExperimentReport(reports, exp)
