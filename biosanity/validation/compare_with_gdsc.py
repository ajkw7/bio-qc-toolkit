# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "openpyxl", "pandas"]
# ///
"""Fit real GDSC2 raw plates with `biosanity dose` and compare with the published fits.

    uv run validation/compare_with_gdsc.py --raw GDSC2_public_raw_data_27Oct23.csv.zip \\
        --fitted GDSC2_fitted_dose_response_27Oct23.xlsx --bin target/release/biosanity

Files: https://www.cancerrxgene.org/downloads/bulk_download (GDSC release 8.5). Viability is normalised
per plate as GDSC does: (well - blank mean) / (NC-1 mean - blank mean). Published IC50s are in ln(uM).
uv installs pandas and openpyxl from the header above.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["BARCODE", "COSMIC_ID", "TAG", "DRUG_ID", "CONC", "INTENSITY"]
KEY = ["COSMIC_ID", "DRUG_ID"]


def load_plates(path: Path, n_plates: int, seed: int) -> pd.DataFrame:
    """Viability wells from a random sample of plates."""
    codes = np.unique(np.concatenate([c["BARCODE"].unique() for c in pd.read_csv(path, usecols=["BARCODE"], chunksize=1_000_000)]))
    keep = set(np.random.default_rng(seed).choice(codes, min(n_plates, len(codes)), replace=False))
    raw = pd.concat(c[c["BARCODE"].isin(keep)] for c in pd.read_csv(path, usecols=COLS, chunksize=1_000_000, low_memory=False))
    neg = raw[raw["TAG"] == "NC-1"].groupby("BARCODE")["INTENSITY"].mean()
    blank = raw[raw["TAG"] == "B"].groupby("BARCODE")["INTENSITY"].mean()
    wells = raw[raw["TAG"].str.fullmatch(r"[LR]\d+-D\d+-S") & raw["DRUG_ID"].notna()].copy()
    lo, hi = wells["BARCODE"].map(blank), wells["BARCODE"].map(neg)
    wells["viability"] = (wells["INTENSITY"] - lo) / (hi - lo)
    wells["DRUG_ID"] = wells["DRUG_ID"].astype(int)
    return wells.dropna(subset=["viability"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--fitted", type=Path, required=True)
    ap.add_argument("--bin", default="target/release/biosanity")
    ap.add_argument("--plates", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write the merged per-curve table here")
    args = ap.parse_args()

    wells = load_plates(args.raw, args.plates, args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "wells.csv", Path(tmp) / "fits.tsv"
        wells.assign(curve=wells["COSMIC_ID"].astype(str) + "_" + wells["DRUG_ID"].astype(str)).to_csv(src, index=False)
        subprocess.run(
            [args.bin, "dose", "--input", str(src), "--group-by", "curve", "--dose-col", "CONC", "--resp-col", "viability",
             "--scale", "fraction", "--direction", "viability", "--fix-top", "1.0", "-q", "--out", str(dst)],
            check=True,
        )
        ours = pd.read_csv(dst, sep="\t")
    name = next(c for c in ours.columns if ours[c].astype(str).str.fullmatch(r"\d+_\d+").all())
    ours[KEY] = ours[name].str.split("_", expand=True).astype(int).to_numpy()
    pub = pd.read_excel(args.fitted, usecols=[*KEY, "MIN_CONC", "MAX_CONC", "LN_IC50", "AUC", "RMSE"])
    m = ours.merge(pub.drop_duplicates(KEY), on=KEY)
    m["pub_ic50"] = np.exp(m["LN_IC50"])
    m["in_range"] = m["pub_ic50"].between(m["MIN_CONC"], m["MAX_CONC"])
    m["abs_log2_ratio"] = (np.log2(pd.to_numeric(m["abs_ic50"], errors="coerce")) - np.log2(m["pub_ic50"])).abs()
    if args.out:
        m.to_csv(args.out, index=False)

    print(f"{wells['BARCODE'].nunique()} plates, {len(ours)} curves, {len(m)} with a published fit")
    print("\nshare of curves whose published IC50 lies inside the tested range:")
    print(m.groupby("verdict")["in_range"].agg(["size", "mean"]).round(3).to_string())
    print("\n|log2(our absolute IC50 / published)|, published IC50 inside the tested range:")
    g = m[m["in_range"]].dropna(subset=["abs_log2_ratio"]).groupby("verdict")["abs_log2_ratio"]
    print(pd.DataFrame({"n": g.size(), "median": g.median(), "within_2_fold": g.apply(lambda s: (s <= 1).mean())}).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
