"""End-to-end demo: simulated scenarios and public plate-reader data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .io import merge_layout, read_matrix, read_tidy
from .layout import suggest_for_report
from .plots import compare_layouts, diagnostic_figure
from .report import validate
from .simulate import SCENARIOS, simulate_plate

DATA = Path(__file__).resolve().parents[2] / "data" / "public"

# (name, size, layout, scenario)
SIM_CASES = [
    ("sim96_random_clean", 96, "random", "clean"),
    ("sim96_random_edge", 96, "random", "edge_evaporation"),
    ("sim96_random_rowgradient", 96, "random", "row_gradient"),
    ("sim96_edgecontrols_edge", 96, "edge_controls", "edge_evaporation"),
    ("sim96_rowblock_gradient", 96, "rowblock", "row_gradient"),
    ("sim384_random_interleave", 384, "random", "interleave"),
    ("sim384_random_hotspot", 384, "random", "hotspot"),
    ("sim384_colblock_edge", 384, "colblock", "edge_evaporation"),
]


def _run(name: str, df: pd.DataFrame, out: Path, size: int | None = None, suggest: bool = True) -> str:
    rep = validate(df, size=size)
    p = rep.plates[0]
    p.plate_id = name
    diagnostic_figure(p, str(out / f"{name}_diagnostics.png"))
    text = rep.to_text()
    if suggest and p.layout_request:
        new, chk = suggest_for_report(p)
        compare_layouts(p.data, new, p.fmt, str(out / f"{name}_layout.png"))
        sug = new.drop(columns=["ring", "is_edge", "is_corner", "quadrant", "subgrid"]).copy()
        sug["row"], sug["col"] = sug["row"] + 1, sug["col"] + 1
        sug.to_csv(out / f"{name}_suggested_layout.csv", index=False)
        text += "\n  Suggested layout re-checked:\n" + "\n".join(f"   [{r.status.upper()}] {r.name}: {r.summary}" for r in chk)
    (out / f"{name}.txt").write_text(text, encoding="utf-8")
    return text


def public_cases() -> list[tuple[str, pd.DataFrame, int | None]]:
    if not DATA.exists():
        print(f"Note: public example data directory not found at {DATA}; skipping public plates.")
        return []
    cases = []
    d = read_matrix(DATA / "hepg2_96_od.csv", plate_id="hepg2_96_OD")
    d = merge_layout(d, DATA / "hepg2_96_layout.csv", condition_cols=["type"], role_col="id")
    d["role"] = d["role"].map({"Sample": "sample", "STD": "standard", "Blank": "blank"})
    cases.append(("public_hepg2_96", d, 96))
    d = read_matrix(DATA / "bioassays_384_od.csv", plate_id="bioassays_384")
    d = merge_layout(d, DATA / "bioassays_384_layout.csv", condition_cols=["compound", "concentration"], role_col="type")
    d["role"] = d["role"].map(lambda t: "blank" if str(t).startswith("blank") else "sample")
    cases.append(("public_bioassays_384_toy", d, 384))
    k = read_tidy(DATA / "plater_96_killing.csv", value_col="Killing", well_col="Wells")
    cases.append(("public_plater_96_killing", k, 96))
    return cases


def run_demo(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    texts = []
    for name, size, lay, scen in SIM_CASES:
        df = simulate_plate(size, lay, SCENARIOS[scen], seed=7, plate_id=name)
        texts.append(_run(name, df, out))
    for name, df, size in public_cases():
        texts.append(_run(name, df, out, size=size))
    (out / "demo_report.txt").write_text("\n\n".join(texts), encoding="utf-8")
    print("\n\n".join(texts))
    print(f"\nFigures and reports written to {out}/")
