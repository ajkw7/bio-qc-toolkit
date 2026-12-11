"""Small helpers shared across modules."""
from __future__ import annotations

import numpy as np
import pandas as pd


def md_table(df: pd.DataFrame | None, floatfmt: str = "{:.3g}", max_rows: int | None = None) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table (no tabulate dependency)."""
    if df is None or len(df) == 0:
        return "_none_\n"
    shown = df if max_rows is None else df.head(max_rows)

    def fmt(v) -> str:
        if isinstance(v, (float, np.floating)):
            return "" if v != v else floatfmt.format(v)
        if v is None:
            return ""
        return str(v).replace("|", "\\|").replace("\n", " ")

    cols = [str(c) for c in shown.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in shown.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row.tolist()) + " |")
    if max_rows is not None and len(df) > max_rows:
        lines.append(f"\n_{len(df) - max_rows} more rows not shown._")
    return "\n".join(lines) + "\n"
