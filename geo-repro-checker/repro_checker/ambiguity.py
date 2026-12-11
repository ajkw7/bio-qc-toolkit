"""The ambiguity log: every place where the paper (or the data) left a choice to us.

Each entry records what was unclear, what we did about it, and which alternatives
were plausible. After the sensitivity analysis, entries tied to a tunable parameter
also carry a *measured* impact, so the log can say which ambiguities actually matter.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from .util import md_table

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


@dataclass
class Ambiguity:
    id: int
    stage: str  # methods | load | groups | preprocess | stats | compare | figure
    message: str  # what was unclear
    resolution: str  # what the checker did
    severity: str = "medium"  # a priori guess: low | medium | high
    param: str | None = None  # dotted config key this entry relates to
    source: str = "spec_missing"  # spec_missing | methods_text | data | tool_limit
    alternatives: list = field(default_factory=list)
    measured_impact: dict | None = None  # filled in by the sensitivity analysis

    @property
    def consequential(self) -> bool | None:
        if not self.measured_impact:
            return None
        return bool(self.measured_impact.get("consequential"))


class AmbiguityLog:
    def __init__(self) -> None:
        self.entries: list[Ambiguity] = []
        self._index: dict[tuple, Ambiguity] = {}

    def add(
        self,
        stage: str,
        message: str,
        resolution: str,
        severity: str = "medium",
        param: str | None = None,
        source: str = "spec_missing",
        alternatives: list | None = None,
    ) -> Ambiguity:
        key = (stage, param, message)
        if key in self._index:  # the same ambiguity is never logged twice
            return self._index[key]
        entry = Ambiguity(
            id=len(self.entries) + 1,
            stage=stage,
            message=message,
            resolution=resolution,
            severity=severity,
            param=param,
            source=source,
            alternatives=[str(a) for a in (alternatives or [])],
        )
        self.entries.append(entry)
        self._index[key] = entry
        return entry

    def __len__(self) -> int:
        return len(self.entries)

    def for_param(self, param: str) -> list[Ambiguity]:
        return [e for e in self.entries if e.param == param]

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for e in self.entries:
            mi = e.measured_impact or {}
            rows.append(
                {
                    "id": e.id,
                    "severity": e.severity,
                    "stage": e.stage,
                    "param": e.param or "",
                    "source": e.source,
                    "message": e.message,
                    "resolution": e.resolution,
                    "alternatives": "; ".join(e.alternatives),
                    "max_rel_change_n_sig": mi.get("max_rel_change_n_sig"),
                    "min_jaccard": mi.get("min_jaccard"),
                    "consequential": e.consequential,
                }
            )
        return pd.DataFrame(rows)

    def ranked_frame(self) -> pd.DataFrame:
        """Most important first: measured-consequential entries, then by a-priori severity."""
        df = self.to_frame()
        if df.empty:
            return df
        df["_c"] = df["consequential"].map({True: 0, False: 2}).fillna(1)
        df["_s"] = df["severity"].map(SEVERITY_ORDER)
        return df.sort_values(["_c", "_s", "id"]).drop(columns=["_c", "_s"]).reset_index(drop=True)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_csv(directory / "ambiguity_log.csv", index=False, encoding="utf-8")
        with open(directory / "ambiguity_log.jsonl", "w", encoding="utf-8") as fh:
            for e in self.entries:
                fh.write(json.dumps(asdict(e)) + "\n")

    def to_markdown(self) -> str:
        df = self.ranked_frame()
        if df.empty:
            return "_No ambiguities logged._\n"
        cols = ["id", "severity", "consequential", "stage", "param", "message", "resolution"]
        return md_table(df[cols])


class NullLog(AmbiguityLog):
    """Swallows entries; used for the many sensitivity re-runs so the real log stays clean."""

    def add(self, stage, message, resolution, severity="medium", param=None, source="spec_missing", alternatives=None):
        return Ambiguity(0, stage, message, resolution, severity, param, source, [])
