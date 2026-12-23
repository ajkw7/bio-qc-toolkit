"""Are the 10 % / 0.8 "consequential" thresholds sensible on real data?

    uv run validation/calibrate_sensitivity.py CACHE_DIR [--jobs 4] [--out results.csv]

A choice is called consequential when switching it changes the number of significant genes by more than 10 %, or
drops the overlap with the baseline hits below Jaccard 0.8. That is only useful if changes nobody should care about
stay under the thresholds. For real two-group series this script measures three kinds of change with the same metric:

  noise   the same samples with 5 % multiplicative measurement noise added, about what a repeated hybridisation gives
  sample  one sample (or subject) left out
  choice  one analysis choice switched to an alternative

and reports how often each is flagged, for the current thresholds and for others. Series are downloaded into CACHE_DIR.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from repro_checker import run_check
from repro_checker.analysis import Analyzer
from repro_checker.sensitivity import CONSEQUENTIAL_JACCARD, CONSEQUENTIAL_REL_CHANGE, _jaccard

NOISE = 0.05
NOISE_RUNS = 6
# accession -> (metadata field, case, control, extra geo keys)
CONTRASTS = {
    "GSE781": ("source_name", "regex:from Renal", "regex:from normal", {"platform": "GPL96"}),
    "GSE1297": ("group", "Severe", "Control", {}),
    "GSE3189": ("_unkeyed", "Melanoma", "Nevus", {}),
    "GSE3268": ("title", "regex:sqm", "regex:nml", {}),
    "GSE3585": ("_unkeyed", "Dilated cardiomyopathy", "Non failing", {}),
    "GSE4183": ("title", "regex:IBD", "regex:normal", {}),
    "GSE5583": ("title", "regex:knock", "regex:wild", {}),
    "GSE6344": ("title", "regex:Tumor", "regex:Normal", {"platform": "GPL96"}),
    "GSE7305": ("title", "regex:Disease", "regex:Normal", {}),
    "GSE10950": ("title", "regex:tumor", "regex:normal", {}),
    "GSE18198": ("source_name", "regex:SAHM1", "regex:DMSO", {}),
    "GSE32591": ("source_name", "Glomeruli from LN patient", "Glomeruli from control living donor", {}),
    "GSE33126": ("source_name", "tumor", "normal", {}),
    "GSE50760": ("source_name", "primary colorectal cancer", "normal colon", {}),
}


def measure(accession: str, cache: str) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    field, case, control, geo = CONTRASTS[accession]
    geo = {"accession": accession, "cache_dir": cache, **geo}
    soft = Path(cache) / f"{accession}_family.soft.gz"
    if soft.exists():
        geo["soft_path"] = str(soft)
    res = run_check({"geo": geo, "groups": {"column": field, "case": case, "control": control}}, grid=False)
    base = set(res.sig[res.sig].index)
    n = len(base)
    info = dict(accession=accession, n_samples=len(res.design.labels), baseline=n)
    rows = [dict(kind="choice", what=f"{r.param}={r.value}", param=r.param, n_sig=r.n_sig, jaccard=r.jaccard) for r in res.oat.itertuples()]
    rows += [dict(kind="sample", what=str(r.removed), n_sig=r.n_sig, jaccard=r.jaccard) for r in res.loo.itertuples()]

    rng = np.random.default_rng(0)
    ds = res.dataset
    clean, p2g = ds.expr, _p2g(res)
    is_log = not any(s.startswith("log2(") for s in res.prep.steps)
    for i in range(NOISE_RUNS):
        eps = np.log2(1 + NOISE) * rng.standard_normal(clean.shape)
        ds.expr = clean + eps if is_log else clean * 2.0**eps
        _, sig = Analyzer(ds, res.labels, p2g).significant(res.cfg)
        s = set(sig[sig].index)
        rows.append(dict(kind="noise", what=f"run {i}", n_sig=len(s), jaccard=_jaccard(s, base)))
    ds.expr = clean
    return pd.DataFrame(rows).assign(**info)


def _p2g(res):
    from repro_checker.ambiguity import NullLog
    from repro_checker.geo_loader import probe_to_gene

    return probe_to_gene(res.dataset, res.cfg["preprocessing.gene_column"], NullLog(), None, multi_gene=res.cfg["preprocessing.multi_gene"])


def flagged(d: pd.DataFrame, rel: float, jac: float, min_genes: int = 0) -> pd.Series:
    change = (d["n_sig"] - d["baseline"]).abs()
    return ((change / d["baseline"].clip(lower=1) > rel) | (d["jaccard"] < jac)) & (d["moved"] >= min_genes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--only", nargs="*", default=list(CONTRASTS))
    a = ap.parse_args()
    parts = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for acc, job in [(x, ex.submit(measure, x, a.cache)) for x in a.only]:
            try:
                parts.append(job.result())
            except Exception as exc:  # one unavailable series should not lose the others
                print(f"{acc}: FAILED {type(exc).__name__}: {str(exc)[:300]}", file=sys.stderr)
    d = pd.concat(parts, ignore_index=True)
    # genes that differ between the two hit lists, from their sizes and Jaccard overlap
    d["moved"] = ((d["n_sig"] + d["baseline"]) * (1 - d["jaccard"]) / (1 + d["jaccard"])).round()
    if a.out:
        d.to_csv(a.out, index=False)

    d["flag"] = flagged(d, CONSEQUENTIAL_REL_CHANGE, CONSEQUENTIAL_JACCARD)
    pd.set_option("display.width", 200)
    med = d.pivot_table(index=["accession", "n_samples", "baseline"], columns="kind", values=["jaccard", "flag"], aggfunc={"jaccard": "median", "flag": "mean"})
    print(f"Per series: share flagged at {CONSEQUENTIAL_REL_CHANGE:.0%} / {CONSEQUENTIAL_JACCARD}, and median Jaccard\n{med.round(2).to_string()}\n")
    print("Share of switches flagged, by choice\n" + d[d.kind == "choice"].groupby("param")["flag"].agg(["mean", "size"]).round(2).to_string() + "\n")
    rows = []
    for rel in (0.05, 0.10, 0.15, 0.20, 0.30):
        for jac in (0.9, 0.8, 0.7, 0.6):
            for k in (0, 5):
                f = flagged(d, rel, jac, k).groupby([d["kind"], d["accession"]]).mean().groupby("kind").mean()  # series weighted equally
                rows.append(dict(rel=rel, jaccard=jac, min_genes=k, **f.round(3)))
    print("Share flagged (mean over series)\n" + pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
