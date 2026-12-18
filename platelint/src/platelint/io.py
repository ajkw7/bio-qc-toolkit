"""Loading plate data: tidy (long) tables and plate-reader matrix exports."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import PlateFormat, annotate, infer_format, letters_to_row, parse_well, well_name

_ROLE_MAP = {
    "neg": "neg",
    "negative": "neg",
    "vehicle": "neg",
    "dmso": "neg",
    "untreated": "neg",
    "ctrl_neg": "neg",
    "ctrl-neg": "neg",
    "negative_control": "neg",
    "pos": "pos",
    "positive": "pos",
    "ctrl_pos": "pos",
    "ctrl-pos": "pos",
    "positive_control": "pos",
    "blank": "blank",
    "media": "blank",
    "empty": "blank",
    "control": "control",
    "ctrl": "control",
    "standard": "standard",
    "std": "standard",
    "buffer": "buffer",
    "excluded": "buffer",
}
CONTROL_ROLES = {"neg", "pos", "control", "blank"}


def canonical_role(role: str | pd.Series | None):
    """Normalise well role strings or a Series to canonical roles."""
    if isinstance(role, pd.Series):
        s = role.fillna("sample").astype(str).str.strip().str.lower()
        return s.map(_ROLE_MAP).fillna("sample")
    if role is None or (isinstance(role, float) and np.isnan(role)):
        return "sample"
    return _ROLE_MAP.get(str(role).strip().lower(), "sample")


def is_control(role: pd.Series) -> pd.Series:
    return canonical_role(role).isin(CONTROL_ROLES)


def _is_excel_path(src) -> bool:
    return isinstance(src, (str, Path)) and "\n" not in str(src) and Path(src).suffix.lower() in {".xlsx", ".xls"}


def _read_table(src) -> pd.DataFrame:
    if not isinstance(src, (str, Path)):
        return src.copy()
    if _is_excel_path(src):
        try:
            return pd.read_excel(src)
        except ImportError as exc:
            raise ImportError("Reading Excel files requires openpyxl: pip install 'platelint[excel]'") from exc
    return pd.read_csv(src, sep=None, engine="python")


def _detect_delimiter(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()][:20]
    if not lines:
        return ","
    counts = {sep: sum(ln.count(sep) for ln in lines) for sep in (",", "\t", ";")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def _read_text(src) -> str:
    if isinstance(src, (str, Path)) and "\n" not in str(src):
        return Path(src).read_text(encoding="utf-8-sig")
    return str(src)


def _parse_row_col(df: pd.DataFrame, one_based: bool | None = None) -> tuple[pd.Series, pd.Series]:
    row_s = df["row"]
    col_s = df["col"]
    row_is_letters = not pd.api.types.is_numeric_dtype(row_s)
    if row_is_letters:
        rows = row_s.astype(str).str.strip().map(letters_to_row)
    else:
        rows = row_s.astype(int)
    cols = col_s.astype(int)
    if one_based is None:
        if row_is_letters:
            has_zero = bool((cols == 0).any())
        else:
            has_zero = bool((rows == 0).any() or (cols == 0).any())
        one_based = not has_zero
    if one_based:
        if not row_is_letters:
            rows = rows - 1
        cols = cols - 1
    return rows, cols


def read_matrix(src, value_name: str = "value", plate_id: str | None = None) -> pd.DataFrame:
    """Read a plate-reader matrix export (title line, header of column numbers, lettered rows).

    Supports CSV, TSV, semicolon-delimited text, and Excel (.xlsx/.xls) files.
    Returns a tidy frame with plate_id, well, row, col, value.
    Several matrices stacked in one file (blank line between them) give several plates.
    """
    if _is_excel_path(src):
        try:
            raw_df = pd.read_excel(src, header=None, dtype=str).fillna("")
        except ImportError as exc:
            raise ImportError("Reading Excel files requires openpyxl: pip install 'platelint[excel]'") from exc
        rows = [[str(v) for v in row] for row in raw_df.values.tolist()]
        base = Path(src).stem
    else:
        text = _read_text(src)
        sep = _detect_delimiter(text)
        rows = list(csv.reader(io.StringIO(text), delimiter=sep))
        base = Path(src).stem if isinstance(src, (str, Path)) and "\n" not in str(src) else "plate"

    blocks: list[tuple[str, list[list[str]]]] = []
    title, header_seen, current = None, False, []
    for raw in rows:
        cells = [c.strip() for c in raw]
        if not any(cells):
            if current:
                blocks.append((title or base, current))
            title, header_seen, current = None, False, []
            continue
        nums = [c for c in cells[1:] if c]
        is_header = nums and all(c.isdigit() and int(c) >= 1 for c in nums) and not cells[0].strip().isalpha()
        if is_header and not header_seen:
            header_seen = True
            current = [cells]
        elif header_seen:
            current.append(cells)
        elif cells[0] and not any(cells[1:]):
            if current:
                blocks.append((title or base, current))
                current = []
            title = cells[0]
    if current:
        blocks.append((title or base, current))
    if not blocks:
        raise ValueError("No plate matrix found (expected a header row of column numbers 1..N)")
    frames = []
    for k, (t, block) in enumerate(blocks):
        header, body = block[0], block[1:]
        col_map = [(idx, int(h) - 1) for idx, h in enumerate(header[1:], start=1) if h.isdigit() and int(h) >= 1]
        records = []
        for line in body:
            lab = line[0]
            if not lab.isalpha():
                continue
            r = letters_to_row(lab)
            for idx, c_idx in col_map:
                if idx >= len(line):
                    continue
                val = line[idx]
                try:
                    v = float(val)
                except ValueError:
                    v = np.nan
                records.append((r, c_idx, v))
        d = pd.DataFrame(records, columns=["row", "col", value_name])
        d.insert(0, "plate_id", plate_id or (t if len(blocks) == 1 else f"{t}_{k + 1}"))
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    return finalise(out, value_name)


def read_tidy(src, value_col: str = "value", well_col: str | None = None,
              plate_col: str | None = None, one_based: bool | None = None, **rename) -> pd.DataFrame:
    """Read a long-format table (CSV, TSV, semicolon-delimited, Excel, or DataFrame).

    Needs a value column and either a well column ('A01') or zero/one-based row+col columns.
    Optional columns: plate_id, condition, role (sample/neg/pos/blank), anything else is kept.
    """
    d = _read_table(src)
    d = d.rename(columns={v: k for k, v in rename.items()})
    low = {c.lower(): c for c in d.columns}
    if value_col not in d.columns and value_col.lower() in low:
        value_col = low[value_col.lower()]
    if value_col not in d.columns:
        raise ValueError(f"value column {value_col!r} not found; columns are {list(d.columns)}")
    if value_col != "value" and "value" in d.columns:
        d = d.drop(columns=["value"])
    d = d.rename(columns={value_col: "value"})
    if plate_col:
        if plate_col != "plate_id" and "plate_id" in d.columns:
            d = d.drop(columns=["plate_id"])
        d = d.rename(columns={plate_col: "plate_id"})
    if "plate_id" not in d.columns:
        d["plate_id"] = "plate1"
    wc = well_col or next((low[k] for k in ("well", "position", "wells") if k in low), None)
    if wc is not None:
        rc = d[wc].map(parse_well)
        d["row"] = [a for a, _ in rc]
        d["col"] = [b for _, b in rc]
        d["well"] = d[wc].astype(str)
    elif "row" in d.columns and "col" in d.columns:
        d["row"], d["col"] = _parse_row_col(d, one_based=one_based)
    else:
        raise ValueError("need a well column (A01) or row and col columns")
    return finalise(d, "value")


def finalise(d: pd.DataFrame, value_name: str = "value") -> pd.DataFrame:
    if value_name != "value":
        d = d.rename(columns={value_name: "value"})
    d = d.copy()
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    return d.reset_index(drop=True)


def merge_layout(data: pd.DataFrame, layout: pd.DataFrame | str | Path,
                 condition_cols: list[str] | None = None, role_col: str | None = None,
                 one_based: bool | None = None) -> pd.DataFrame:
    """Attach layout metadata (condition / role per well) to measured data.

    `layout` may be a tidy table with row+col or well, e.g. the 'metafile' files of the bioassays package.
    `condition_cols` are joined with '|' to form the condition label; `role_col` is renamed to `role`.
    """
    lay = _read_table(layout)
    low = {c.lower(): c for c in lay.columns}
    wc = next((low[k] for k in ("well", "position", "wells") if k in low), None)
    if wc is not None:
        rc = lay[wc].map(parse_well)
        lay["row"] = [a for a, _ in rc]
        lay["col"] = [b for _, b in rc]
    elif "row" in lay.columns and "col" in lay.columns:
        lay["row"], lay["col"] = _parse_row_col(lay, one_based=one_based)
    else:
        raise ValueError("layout needs a well column (A01) or row and col columns")
    keep = ["row", "col"]
    if condition_cols:
        lay["condition"] = lay[condition_cols].astype(str).agg("|".join, axis=1)
        keep.append("condition")
    if role_col:
        lay = lay.rename(columns={role_col: "role"})
        keep.append("role")
    lay = lay[keep]
    return data.drop(columns=[c for c in keep[2:] if c in data.columns]).merge(lay, on=["row", "col"], how="left")


def prepare(df: pd.DataFrame, size: int | None = None) -> dict[str, tuple[pd.DataFrame, PlateFormat]]:
    """Split by plate, validate coordinates/duplicates, drop missing values, add geometry."""
    out = {}
    for pid, g in df.groupby("plate_id", sort=False):
        if len(g) == 0:
            continue
        r_min, c_min = int(g["row"].min()), int(g["col"].min())
        r_max, c_max = int(g["row"].max()), int(g["col"].max())
        if r_min < 0 or c_min < 0:
            raise ValueError(f"Plate {pid!r} contains negative row/col indices (min row={r_min}, col={c_min})")
        fmt = PlateFormat.from_size(size) if size else infer_format(r_max, c_max)
        if r_max >= fmt.n_rows or c_max >= fmt.n_cols:
            raise ValueError(
                f"Plate {pid!r} has coordinates ({r_max}, {c_max}) outside {fmt.n_wells}-well ({fmt.n_rows}x{fmt.n_cols}) bounds"
            )
        dups = g.duplicated(subset=["row", "col"], keep=False)
        if dups.any():
            bad_wells = sorted({well_name(int(r), int(c)) for r, c in g.loc[dups, ["row", "col"]].to_numpy()})
            raise ValueError(f"Plate {pid!r} contains duplicate wells: {', '.join(bad_wells[:10])}")
        vals = pd.to_numeric(g["value"], errors="coerce")
        g = g.loc[np.isfinite(vals)].copy()
        g["value"] = vals.loc[g.index]
        out[str(pid)] = (annotate(g, fmt).reset_index(drop=True), fmt)
    return out
