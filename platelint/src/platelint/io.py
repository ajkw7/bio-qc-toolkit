"""Loading plate data: tidy (long) tables and plate-reader matrix exports."""
from __future__ import annotations

import csv
import io
import re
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
            raise ImportError("Reading Excel files requires openpyxl: uv sync --extra excel, or uv pip install 'platelint[excel]'") from exc
    d = pd.read_csv(src, sep=None, engine="python")
    if not isinstance(d.index, pd.RangeIndex):  # pandas shifts the columns when rows are longer than the header
        raise ValueError(f"{src}: rows have more cells than the header; decimal commas need a semicolon or tab separator, or quotes")
    return d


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


_MISSING = {"", "na", "nan", "n/a", "#n/a", "null", "none", "empty", ".", "-", "--"}
_DOT_THOUSANDS = re.compile(r"[-+]?\d{1,3}(?:\.\d{3})+,\d+")
_DECIMAL_COMMA = re.compile(r"[-+]?\d*,\d+(?:e[-+]?\d+)?", re.I)
_THOUSANDS = re.compile(r"[-+]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d*)?")


def _to_numbers(cells: pd.Series, semicolon: bool = False) -> tuple[pd.Series, pd.Series]:
    """Read cells as numbers. Returns (values, unread), where `unread` holds the text of cells that are
    neither a number nor blank, such as the 'OVER' a reader writes for a saturated well.

    '0,512' is a decimal comma and '12,345,678' has thousands separators. '1,234' alone can be either: it is
    a decimal comma in a semicolon-separated file or next to a clear one, and an error otherwise.
    """
    if pd.api.types.is_numeric_dtype(cells):
        return cells.astype(float), pd.Series(None, index=cells.index, dtype=object)
    text = cells.map(lambda v: "" if pd.isna(v) else str(v).strip())
    comma = text[text.str.contains(",", regex=False)]
    decimal = comma.map(lambda t: bool(_DECIMAL_COMMA.fullmatch(t) or _DOT_THOUSANDS.fullmatch(t))).astype(bool)
    thousands = comma.map(lambda t: bool(_THOUSANDS.fullmatch(t))).astype(bool)
    only_decimal, only_thousands = comma[decimal & ~thousands], comma[thousands & ~decimal]
    if len(only_decimal) and len(only_thousands):
        raise ValueError(f"cannot tell decimal commas from thousands separators: {only_decimal.iloc[0]!r} and {only_thousands.iloc[0]!r}")
    if len(only_decimal) or (semicolon and decimal.any() and not len(only_thousands)):
        plain = text.str.fullmatch(r"[-+]?\d*\.\d+")
        if plain.any():
            raise ValueError(f"values mix decimal commas and decimal points: {comma[decimal].iloc[0]!r} and {text[plain].iloc[0]!r}")
        fixed = comma[decimal].str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    elif len(only_thousands):
        fixed = comma[thousands].str.replace(",", "", regex=False)
    elif (decimal & thousands).any():
        raise ValueError(f"{comma[decimal & thousands].iloc[0]!r} could be a decimal comma or a thousands separator; "
                         "export the values with a decimal point and no thousands separator")
    else:
        fixed = comma.iloc[0:0]
    values = pd.to_numeric(text.where(~text.index.isin(fixed.index), fixed.reindex(text.index)), errors="coerce").astype(float)
    unread = cells.astype(object).where(values.isna() & ~text.str.lower().isin(_MISSING), None)
    return values, unread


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
            raise ImportError("Reading Excel files requires openpyxl: uv sync --extra excel, or uv pip install 'platelint[excel]'") from exc
        rows = [[str(v) for v in row] for row in raw_df.values.tolist()]
        base, sep = Path(src).stem, None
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
            extra = [c for c in line[len(header):] if c]
            if len(extra) > 1:  # one is common: the wavelength or a repeated row letter
                raise ValueError(f"row {lab} has {len(extra)} more cells than the header; "
                                 "decimal commas need a semicolon or tab separator, or quotes")
            for idx, c_idx in col_map:
                if idx >= len(line):
                    continue
                records.append((r, c_idx, line[idx]))
        d = pd.DataFrame(records, columns=["row", "col", value_name])
        d.insert(0, "plate_id", plate_id or (t if len(blocks) == 1 else f"{t}_{k + 1}"))
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    return finalise(out, value_name, semicolon=sep == ";")


def read_tidy(src, value_col: str = "value", well_col: str | None = None,
              plate_col: str | None = None, one_based: bool | None = None, **rename) -> pd.DataFrame:
    """Read a long-format table (CSV, TSV, semicolon-delimited, Excel, or DataFrame).

    Needs a value column and either a well column ('A01') or zero/one-based row+col columns.
    Optional columns: plate_id, condition, role (sample/neg/pos/blank), anything else is kept.
    """
    d = _read_table(src)
    semicolon = isinstance(src, (str, Path)) and not _is_excel_path(src) and _detect_delimiter(_read_text(src)) == ";"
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
    return finalise(d, "value", semicolon=semicolon)


def finalise(d: pd.DataFrame, value_name: str = "value", semicolon: bool = False) -> pd.DataFrame:
    """Make `value` numeric. An `unread` column with the original text is added if any cell was not a number."""
    if value_name != "value":
        d = d.rename(columns={value_name: "value"})
    d = d.copy()
    d = d.reset_index(drop=True)
    d["value"], unread = _to_numbers(d["value"], semicolon)
    if unread.notna().any():
        d["unread"] = unread
    return d


def unreadable_wells(df: pd.DataFrame) -> dict[str, str]:
    """Plates with cells that hold text instead of a number -> e.g. "3 (OVER x2, ERR x1)"."""
    out = {}
    if "unread" in df.columns:
        for pid, text in df.groupby("plate_id", sort=False)["unread"]:
            counts = text.dropna().astype(str).value_counts()
            if len(counts):
                out[str(pid)] = f"{counts.sum()} ({', '.join(f'{t} x{n}' for t, n in counts.head(5).items())})"
    return out


def _plate_keys(ids: pd.Series) -> pd.Series:
    """Plate ids as text, so that 1, 1.0 (a column with blanks) and '1' are the same plate."""
    def key(v):
        if pd.isna(v):
            return None
        return str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v).strip()
    return ids.astype(object).map(key)


def _some(names) -> str:
    names = sorted(str(n) for n in names)
    return ", ".join(names[:10]) + (", ..." if len(names) > 10 else "")


def _layout_plates(data: pd.DataFrame, lay: pd.DataFrame, plate_col: str | None) -> tuple[pd.Series, pd.Series] | None:
    """Plate keys of (data, layout) if the layout is given per plate, or None if one layout serves every plate."""
    if plate_col is not None and plate_col not in lay.columns:
        raise ValueError(f"layout plate column {plate_col!r} not found; columns are {list(lay.columns)}")
    if plate_col is None:
        low = {str(c).lower(): c for c in lay.columns}
        plate_col = next((low[k] for k in ("plate_id", "plate") if k in low), None)
        if plate_col is None:
            return None
    lay_ids = _plate_keys(lay[plate_col])
    data_ids = _plate_keys(data["plate_id"]) if "plate_id" in data.columns else pd.Series(None, index=data.index, dtype=object)
    in_data, in_lay = set(data_ids.dropna()), set(lay_ids.dropna())
    if len(in_lay) <= 1 and not in_data & in_lay:  # a label on a single layout, not a key into several
        return None
    if lay_ids.isna().any():
        raise ValueError(f"layout has rows without a plate id in column {plate_col!r}")
    missing = in_data - in_lay
    if missing or data_ids.isna().any():
        raise ValueError(f"layout column {plate_col!r} has no wells for plate(s) {_some(missing) or '(no plate_id)'}; "
                         f"it describes {_some(in_lay)}. Plate ids must match, or remove the column to use one layout "
                         "for every plate")
    return data_ids, lay_ids


def merge_layout(data: pd.DataFrame, layout: pd.DataFrame | str | Path,
                 condition_cols: list[str] | None = None, role_col: str | None = None,
                 one_based: bool | None = None, plate_col: str | None = None) -> pd.DataFrame:
    """Attach layout metadata (condition / role per well) to measured data.

    `layout` may be a tidy table with row+col or well, e.g. the 'metafile' files of the bioassays package.
    `condition_cols` are joined with '|' to form the condition label; `role_col` is renamed to `role`.
    With a plate column (`plate_col`, or one called plate_id or plate) each plate gets the layout listed under its own
    plate_id; without one, the same layout is used for every plate.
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
    plates = _layout_plates(data, lay, plate_col)
    keep = ["row", "col"]
    if condition_cols:
        lay["condition"] = lay[condition_cols].astype(str).agg("|".join, axis=1)
        keep.append("condition")
    if role_col:
        lay = lay.rename(columns={role_col: "role"})
        keep.append("role")
    lay = lay[keep]
    data = data.drop(columns=[c for c in keep[2:] if c in data.columns])
    on = ["row", "col"]
    if plates is not None:
        data, lay = data.assign(_plate=plates[0]), lay.assign(_plate=plates[1])
        on = ["_plate", *on]
    lay = lay.drop_duplicates()
    dups = lay.duplicated(subset=on, keep=False)
    if dups.any():
        wells = _some({well_name(int(r), int(c)) for r, c in lay.loc[dups, ["row", "col"]].to_numpy()})
        raise ValueError(f"layout describes the same well more than once: {wells}. A layout for several plates needs a "
                         "plate_id column, or name its plate column (plate_col, --layout-plate-col)")
    return data.merge(lay, on=on, how="left").drop(columns="_plate", errors="ignore")


def prepare(df: pd.DataFrame, size: int | None = None) -> dict[str, tuple[pd.DataFrame, PlateFormat]]:
    """Split by plate, validate coordinates/duplicates, drop missing values, add geometry."""
    blank = df["plate_id"].isna() | df["plate_id"].astype(str).str.strip().eq("")
    if blank.any():
        raise ValueError(f"{int(blank.sum())} of {len(df)} wells have no plate_id (merged spreadsheet cells keep it in the "
                         "first row only); fill in the column")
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
        g = g.drop(columns="unread", errors="ignore")
        out[str(pid)] = (annotate(g, fmt).reset_index(drop=True), fmt)
    return out
