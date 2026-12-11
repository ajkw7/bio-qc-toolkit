"""Simulate plate-reader data with known positional artefacts and known layouts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geometry import PlateFormat, all_wells

LAYOUTS = ("random", "rowblock", "colblock", "edge_controls")


@dataclass
class Effects:
    """Multiplicative positional artefacts (fractions of the true signal)."""
    edge: float = 0.0            # outer ring change, e.g. -0.15 = 15 % lower
    edge_decay: float = 0.25     # fraction of the edge effect felt by ring 1
    corner_boost: float = 0.5    # corners get edge * (1 + corner_boost)
    row_gradient: float = 0.0    # total change from first to last row
    col_gradient: float = 0.0    # total change from first to last column
    interleave: float = 0.0      # one of the 4 interleaved sub-grids (odd row, odd col) is off by this much
    hotspot: float = 0.0         # gaussian blob amplitude
    hotspot_sigma: float = 2.0   # blob width in wells
    cv: float = 0.05             # well-to-well noise (coefficient of variation)

    def any_position_effect(self) -> bool:
        return any(abs(x) > 0 for x in (self.edge, self.row_gradient, self.col_gradient, self.interleave, self.hotspot))


def design(size: int = 96) -> dict[str, int]:
    """Default design for any standard plate format (6..1536 wells)."""
    fmt = PlateFormat.from_size(size)
    if size < 96:
        presets = {
            6: {"S01": 2, "S02": 2, "NEG": 1, "POS": 1},
            12: {"S01": 4, "S02": 4, "NEG": 2, "POS": 2},
            24: {"S01": 6, "S02": 6, "S03": 6, "NEG": 3, "POS": 3},
            48: {"S01": 9, "S02": 9, "S03": 9, "S04": 9, "NEG": 6, "POS": 6},
        }
        return presets[size]
    c = fmt.n_rows
    k = 8 if size == 96 else (16 if size == 384 else 32)
    reps = (fmt.n_wells - 2 * c) // k
    rem = fmt.n_wells - 2 * c - k * reps
    out = {f"S{i + 1:02d}": reps + (1 if i < rem else 0) for i in range(k)}
    out["NEG"] = c
    out["POS"] = c
    return out


def _labels(counts: dict[str, int]) -> list[str]:
    return [name for name, n in counts.items() for _ in range(n)]


def make_layout(size: int, layout: str, counts: dict[str, int] | None = None,
                rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Condition per well for a named layout strategy (the *bad* ones are bad on purpose)."""
    rng = rng or np.random.default_rng()
    fmt = PlateFormat.from_size(size)
    counts = counts or design(size)
    wells = all_wells(fmt)
    labs = _labels(counts)
    if len(labs) != fmt.n_wells:
        raise ValueError(f"design has {len(labs)} wells, plate has {fmt.n_wells}")
    cond = np.empty(fmt.n_wells, dtype=object)
    if layout == "random":
        cond[:] = rng.permutation(labs)
    elif layout == "rowblock":      # conditions fill the plate row by row, in order
        cond[:] = labs
    elif layout == "colblock":      # conditions fill the plate column by column, in order
        order = np.lexsort((wells["row"], wells["col"]))
        cond[order] = labs
    elif layout == "edge_controls":  # classic: NEG down the left, POS down the right, samples randomised inside
        order = np.lexsort((wells["row"], wells["col"]))             # column-major well order
        rev = order[::-1]
        n_neg, n_pos = counts["NEG"], counts["POS"]
        cond[order[:n_neg]] = "NEG"
        cond[rev[:n_pos]] = "POS"
        rest = [i for i in range(fmt.n_wells) if cond[i] is None]
        samples = [lab for lab in labs if lab not in ("NEG", "POS")]
        cond[rest] = rng.permutation(samples)
    else:
        raise ValueError(f"unknown layout {layout!r}; choose from {LAYOUTS}")
    wells["condition"] = cond
    wells["role"] = np.where(wells["condition"] == "NEG", "neg",
                             np.where(wells["condition"] == "POS", "pos", "sample"))
    return wells


def true_signal(conditions: pd.Series, neg: float = 0.1, pos: float = 1.0) -> np.ndarray:
    levels = {"NEG": neg, "POS": pos}
    samples = sorted(c for c in conditions.unique() if c not in levels)
    for i, s in enumerate(samples):
        levels[s] = 0.35 + 0.35 * i / max(len(samples) - 1, 1)
    return conditions.map(levels).to_numpy(float)


def positional_factor(wells: pd.DataFrame, fmt: PlateFormat, eff: Effects,
                      rng: np.random.Generator) -> np.ndarray:
    f = np.zeros(len(wells))
    ring = wells["ring"].to_numpy()
    edge = np.where(ring == 0, 1.0, np.where(ring == 1, eff.edge_decay, 0.0)) * eff.edge
    edge = np.where(wells["is_corner"], edge * (1 + eff.corner_boost), edge)
    f += edge
    r, c = wells["row"].to_numpy(), wells["col"].to_numpy()
    f += eff.row_gradient * (r / max(fmt.n_rows - 1, 1) - 0.5)
    f += eff.col_gradient * (c / max(fmt.n_cols - 1, 1) - 0.5)
    f += eff.interleave * (wells["subgrid"].to_numpy() == 3)
    if eff.hotspot:
        r0, c0 = rng.uniform(1, fmt.n_rows - 2), rng.uniform(1, fmt.n_cols - 2)
        f += eff.hotspot * np.exp(-((r - r0) ** 2 + (c - c0) ** 2) / (2 * eff.hotspot_sigma ** 2))
    return f


def simulate_plate(size: int = 96, layout: str | pd.DataFrame = "random", effects: Effects | None = None,
                   counts: dict[str, int] | None = None, seed: int | None = None,
                   plate_id: str = "sim") -> pd.DataFrame:
    """One simulated plate in tidy form, with ground truth columns `true_signal` and `pos_factor`."""
    rng = np.random.default_rng(seed)
    eff = effects or Effects()
    fmt = PlateFormat.from_size(size)
    wells = layout.copy() if isinstance(layout, pd.DataFrame) else make_layout(size, layout, counts, rng)
    sig = true_signal(wells["condition"])
    pf = positional_factor(wells, fmt, eff, rng)
    noise = rng.normal(0, eff.cv, len(wells))
    wells["true_signal"] = sig
    wells["pos_factor"] = pf
    wells["value"] = sig * (1 + pf) * (1 + noise)
    wells.insert(0, "plate_id", plate_id)
    return wells.reset_index(drop=True)


SCENARIOS: dict[str, Effects] = {
    "clean": Effects(),
    "edge_evaporation": Effects(edge=-0.15),
    "row_gradient": Effects(row_gradient=0.20),
    "col_gradient": Effects(col_gradient=0.20),
    "interleave": Effects(interleave=0.12),
    "hotspot": Effects(hotspot=0.20),
}
