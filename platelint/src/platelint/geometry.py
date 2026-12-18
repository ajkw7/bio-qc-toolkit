"""Plate geometry: well names, formats, rings, quadrants."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# n_wells -> (rows, cols)
FORMATS: dict[int, tuple[int, int]] = {
    6: (2, 3), 12: (3, 4), 24: (4, 6), 48: (6, 8),
    96: (8, 12), 384: (16, 24), 1536: (32, 48),
}


@dataclass(frozen=True)
class PlateFormat:
    n_rows: int
    n_cols: int

    @property
    def n_wells(self) -> int:
        return self.n_rows * self.n_cols

    @classmethod
    def from_size(cls, n_wells: int) -> "PlateFormat":
        if n_wells not in FORMATS:
            raise ValueError(f"Unsupported plate size {n_wells}; choose from {sorted(FORMATS)}")
        return cls(*FORMATS[n_wells])


def row_letters(i: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA (spreadsheet style, needed for 1536-well plates)."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def letters_to_row(s: str) -> int:
    n = 0
    for ch in s.upper():
        n = n * 26 + (ord(ch) - 64)
    return n - 1


_WELL_RE = re.compile(r"^\s*([A-Za-z]{1,2})\s*0*(\d{1,2})\s*$")


def parse_well(name: str) -> tuple[int, int]:
    """'A01', 'a1', 'P24' -> zero-based (row, col)."""
    m = _WELL_RE.match(str(name))
    if not m:
        raise ValueError(f"Cannot parse well name {name!r}")
    col = int(m.group(2))
    if col < 1:
        raise ValueError(f"Cannot parse well name {name!r}")
    return letters_to_row(m.group(1)), col - 1


def well_name(row: int, col: int) -> str:
    return f"{row_letters(row)}{col + 1:02d}"


def infer_format(max_row: int, max_col: int) -> PlateFormat:
    """Smallest standard plate that contains the zero-based indices given."""
    for n in sorted(FORMATS):
        r, c = FORMATS[n]
        if max_row < r and max_col < c:
            return PlateFormat(r, c)
    raise ValueError(f"No standard plate holds row index {max_row}, col index {max_col}")


def annotate(df: pd.DataFrame, fmt: PlateFormat) -> pd.DataFrame:
    """Add geometry columns (needs zero-based `row`, `col`).

    ring          0 = outermost wells, 1 = next one in, ...
    is_edge       ring == 0
    is_corner     the four corner wells
    quadrant      0..3 (top-left, top-right, bottom-left, bottom-right)
    subgrid       0..3 = (row%2, col%2): the 4 interleaved sub-grids of a 96->384 stamp
    """
    out = df.copy()
    r = out["row"].to_numpy()
    c = out["col"].to_numpy()
    out["ring"] = np.minimum.reduce([r, c, fmt.n_rows - 1 - r, fmt.n_cols - 1 - c])
    out["is_edge"] = out["ring"] == 0
    out["is_corner"] = np.isin(r, [0, fmt.n_rows - 1]) & np.isin(c, [0, fmt.n_cols - 1])
    out["quadrant"] = (r >= fmt.n_rows / 2).astype(int) * 2 + (c >= fmt.n_cols / 2).astype(int)
    out["subgrid"] = (r % 2) * 2 + (c % 2)
    if "well" not in out.columns:
        out["well"] = [well_name(a, b) for a, b in zip(r, c)]
    return out


def all_wells(fmt: PlateFormat) -> pd.DataFrame:
    rr, cc = np.meshgrid(np.arange(fmt.n_rows), np.arange(fmt.n_cols), indexing="ij")
    return annotate(pd.DataFrame({"row": rr.ravel(), "col": cc.ravel()}), fmt)


def neighbour_edges(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Rook-adjacent pairs among the wells given; returns (m, 2) array of positional indices."""
    lookup = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(rows, cols))}
    edges = []
    for (a, b), i in lookup.items():
        for d in ((a + 1, b), (a, b + 1)):
            j = lookup.get(d)
            if j is not None:
                edges.append((i, j))
    return np.array(edges, dtype=int).reshape(-1, 2)
