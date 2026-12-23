"""Compare repro_checker's RMA with Bioconductor's affy::rma on the same CEL files.

    uv run validation/compare_with_affy.py --cel-dir cels/ --cdf probes.csv --reference affy_rma.csv

In R (`rma` needs a preprocessCore built with --disable-threading on some systems):

    library(affy); ab <- ReadAffy(filenames = list.files("cels", full.names = TRUE))
    write.csv(exprs(rma(ab)), "affy_rma.csv")

--cdf takes the array's CDF, or a CSV of probeset_id, x, y (from `indexProbes(ab, "pm")`).
"""
from __future__ import annotations

import argparse
import re

import pandas as pd

from repro_checker.cel import load_cel_expression


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cel-dir", required=True)
    ap.add_argument("--cdf", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--tolerance", type=float, default=0.01, help="largest allowed difference, log2 units")
    args = ap.parse_args()
    ours = load_cel_expression(args.cel_dir, args.cdf)
    ref = pd.read_csv(args.reference, index_col=0)
    ref.columns = [re.sub(r"\.cel(\.gz)?$", "", c, flags=re.I) for c in ref.columns]
    diff = (ours.loc[ref.index, ref.columns] - ref).abs().to_numpy()
    print(f"{ref.shape[0]} probesets x {ref.shape[1]} arrays: max |difference| {diff.max():.2e}, mean {diff.mean():.2e} log2 units")
    ok = diff.max() <= args.tolerance
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
