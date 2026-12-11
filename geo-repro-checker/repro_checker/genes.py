"""Gene-symbol hygiene: the quiet reason gene lists from papers and platforms do not match.

Handled:
  * symbols mangled into dates by spreadsheets ("1-Sep", "Sep-01", "1-Mar", "1-Dec")
  * HGNC renames of those families (SEPT2 -> SEPTIN2, MARCH1 -> MARCHF1, DEC1 -> DELEC1)
  * Ensembl version suffixes (ENSG00000139618.15 -> ENSG00000139618)
  * a user-supplied alias file (old,new) for anything else

Case is preserved except where a rule rewrites the symbol; matching elsewhere is case-insensitive.
Only a small, well-known set of renames is built in. This is not a full HGNC alias resolver.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .errors import ReproError

_FAMILY = {"sep": "SEPTIN", "mar": "MARCHF", "dec": "DELEC"}
_MONTH_NUM = {"9": "SEPTIN", "09": "SEPTIN", "3": "MARCHF", "03": "MARCHF", "12": "DELEC"}
_MONTHS = "|".join(_FAMILY)
_RENAMES = {"DEC1": "DELEC1", "MARC1": "MTARC1", "MARC2": "MTARC2", "H3F3A": "H3-3A", "H3F3B": "H3-3B"}


def load_alias(path: str | Path | None) -> dict[str, str]:
    """Read a two-column CSV/TSV (old,new). Keys are matched case-insensitively."""
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        raise ReproError(f"genes.alias_file does not exist: {path}")
    df = pd.read_csv(path, sep=None, engine="python", header=None, dtype=str, encoding="utf-8").dropna()
    if df.shape[1] < 2:
        raise ReproError("genes.alias_file needs two columns: old symbol, new symbol.")
    if str(df.iloc[0, 0]).strip().lower() in {"old", "alias", "from", "symbol"}:
        df = df.iloc[1:]
    return {str(a).strip().upper(): str(b).strip() for a, b in zip(df.iloc[:, 0], df.iloc[:, 1])}


def canon_symbol(symbol, alias: dict[str, str] | None = None) -> str:
    """Return the symbol with known spreadsheet mangling and renames undone."""
    s = str(symbol).strip()
    if m := re.fullmatch(rf"(\d{{1,2}})-({_MONTHS})(?:-\d{{2,4}})?", s, re.I):
        s = f"{_FAMILY[m.group(2).lower()]}{int(m.group(1))}"
    elif m := re.fullmatch(rf"({_MONTHS})-(\d{{1,2}})(?:-\d{{2,4}})?", s, re.I):
        s = f"{_FAMILY[m.group(1).lower()]}{int(m.group(2))}"
    elif m := re.fullmatch(r"\d{4}-(0?[39]|12)-(\d{1,2})", s):
        mon, day = m.group(1), int(m.group(2))
        if (mon in {"09", "9", "03", "3"} and 1 <= day <= 15) or (mon == "12" and day == 1):
            s = f"{_MONTH_NUM[mon]}{day}"
    elif m := re.fullmatch(r"(0?[39]|12)/(\d{1,2})/\d{2,4}", s):
        mon, day = m.group(1), int(m.group(2))
        if (mon in {"09", "9", "03", "3"} and 1 <= day <= 15) or (mon == "12" and day == 1):
            s = f"{_MONTH_NUM[mon]}{day}"
    up = s.upper()
    if re.fullmatch(r"SEPT\d{1,2}", up):
        s = "SEPTIN" + up[4:]
    elif re.fullmatch(r"MARCH\d{1,2}", up):
        s = "MARCHF" + up[5:]
    elif up in _RENAMES:
        s = _RENAMES[up]
    if up.startswith("ENS"):
        s = re.sub(r"\.\d+$", "", s)
    if alias:
        s = alias.get(s.upper(), s)
    return s


def canon_many(symbols, alias=None) -> tuple[list[str], list[tuple[str, str]]]:
    """Canonicalise a sequence; also return the (before, after) pairs that changed."""
    out, changed = [], []
    for s in symbols:
        c = canon_symbol(s, alias)
        out.append(c)
        if c != str(s).strip():
            changed.append((str(s), c))
    return out, changed
