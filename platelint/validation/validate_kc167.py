"""Check the default thresholds on a real raw screen: the Kc167 viability RNAi screen shipped with cellHTS2.

    uv run validation/validate_kc167.py path/to/cellHTS2/inst/KcViab

Data: Boutros et al. 2004, in the Bioconductor source package cellHTS2 (inst/KcViab): 57 plates of 384 wells,
two replicates each, raw luminescence, about one dsRNA per well.

There is no artefact label for a real plate, so three things are measured instead:
  * flag rate on the plates as read;
  * false-alarm rate on the same values with well positions shuffled within each plate, which keeps the real
    (skewed, hit-containing) value distribution but destroys every positional effect;
  * whether a flagged effect is reproducible: the two replicates of a plate were dispensed and read separately,
    so the size of a genuine positional effect should agree between them. A library that is itself arranged by
    position would agree too, so this separates structure from noise, not artefact from biology.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from platelint.checks import Thresholds
from platelint.report import validate

CHECKS = ["edge_effect", "gradient", "row_col_effect", "interleave", "spatial_clusters", "hot_spot"]
EFFECT = {"edge_effect": "d", "spatial_clusters": "moran_I", "hot_spot": "d", "interleave": "eps2"}


def load_screen(root: Path) -> list[pd.DataFrame]:
    plates = []
    flagged = pd.read_csv(root / "Screenlog.txt", sep="\t")
    for f in pd.read_csv(root / "Platelist.txt", sep="\t").itertuples():
        d = pd.read_csv(root / f.Filename, sep="\t", header=None, names=["plate_id", "well", "value"])
        bad = flagged[(flagged["Plate"] == f.Plate) & (flagged["Sample"] == f.Replicate)]["Well"]
        d = d[~d["well"].isin([*bad, "A01", "A02", "B01", "B02"])].copy()  # contaminated and control wells
        d["row"] = d["well"].str[0].map(ord) - ord("A")
        d["col"] = d["well"].str[1:].astype(int) - 1
        d["plate_id"] = f"{f.Plate:02d}-{f.Replicate}"
        plates.append(d)
    return plates


def run(job: tuple[pd.DataFrame, int | None, int]) -> dict:
    d, shuffle_seed, n_perm = job
    if shuffle_seed is not None:
        d = d.assign(value=np.random.default_rng(shuffle_seed).permutation(d["value"].to_numpy()))
    rep = validate(d, size=384, thresholds=Thresholds(n_perm=n_perm)).plates[0]
    out = {"plate": d["plate_id"].iloc[0], "shuffled": shuffle_seed is not None}
    for c in CHECKS:
        r = rep.get(c)
        out[c] = r.status if r else "absent"
        out[c + "_p"] = r.p_value if r else np.nan
        if c in EFFECT and r:
            out[c + "_effect"] = r.stats.get(EFFECT[c], np.nan)
    g = rep.get("gradient")
    out["row_drift"], out["col_drift"] = (g.stats.get("row_drift_sd"), g.stats.get("col_drift_sd")) if g else (np.nan, np.nan)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--shuffles", type=int, default=5, help="shuffled copies of each plate")
    ap.add_argument("--n-perm", type=int, default=499)
    ap.add_argument("-j", "--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, help="write the per-plate table here")
    args = ap.parse_args()

    plates = load_screen(args.root)
    jobs = [(d, None, args.n_perm) for d in plates]
    jobs += [(d, 1000 * k + i, args.n_perm) for k in range(args.shuffles) for i, d in enumerate(plates)]
    with ProcessPoolExecutor(args.workers) as ex:
        t = pd.DataFrame(ex.map(run, jobs, chunksize=8))
    if args.out:
        t.to_csv(args.out, index=False)

    real, null = t[~t["shuffled"]], t[t["shuffled"]]
    print(f"{len(real)} real plates, {len(null)} position-shuffled plates\n")
    rows = []
    for c in CHECKS:
        flag = lambda x: x[c].isin(["warn", "fail"]).mean()  # noqa: E731
        rows.append({"check": c, "p<0.01 real": (real[c + "_p"] < 0.01).mean(), "warn+ real": flag(real),
                     "p<0.01 shuffled": (null[c + "_p"] < 0.01).mean(), "warn+ shuffled": flag(null)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\nagreement of the effect between the two replicates of each plate (Pearson r):")
    real = real.assign(p=real["plate"].str[:2], rep=real["plate"].str[3:])
    for c in [f"{k}_effect" for k in EFFECT] + ["row_drift", "col_drift"]:
        w = real.pivot(index="p", columns="rep", values=c).astype(float).dropna()
        print(f"  {c:26s} r = {np.corrcoef(w['1'], w['2'])[0, 1]:.2f}  (n = {len(w)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
