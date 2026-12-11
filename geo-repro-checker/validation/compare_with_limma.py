"""Compare this package's moderated t-test with R limma on simulated data.

NOT RUN in the environment where this package was written (no R there). Run it where R and limma exist:

    python validation/compare_with_limma.py

It simulates a paired experiment with a covariate, fits the same model in R (lmFit + eBayes, non-robust,
no trend) and with repro_checker.stats.linear_model_fit(moderated=True), then compares logFC, t and p.
Exit code 0 means they agree to within the tolerances below.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from repro_checker.stats import linear_model_fit

R_SCRIPT = """
suppressMessages(library(limma))
a <- commandArgs(trailingOnly = TRUE)
expr <- as.matrix(read.csv(a[1], row.names = 1, check.names = FALSE))
design <- read.csv(a[2], row.names = 1, check.names = FALSE)
X <- model.matrix(~ ., data = design)
fit <- eBayes(lmFit(expr, X))
tt <- topTable(fit, coef = "case", number = Inf, sort.by = "none")
write.csv(tt, a[3])
cat(sprintf("prior df: %.6f\\n", fit$df.prior))
"""


def main() -> int:
    if shutil.which("Rscript") is None:
        print("Rscript not found; cannot compare with limma.")
        return 2
    rng = np.random.default_rng(0)
    G, n_pairs = 3000, 6
    n = 2 * n_pairs
    case = np.array([1] * n_pairs + [0] * n_pairs)
    subject = np.array(list(range(n_pairs)) * 2)
    rin = rng.normal(8.0, 0.8, n)
    sd = rng.lognormal(np.log(0.4), 0.4, G)[:, None]
    Y = rng.normal(8, 2, (G, 1)) + 0.8 * case * (rng.random((G, 1)) < 0.2) + rng.normal(0, 1, (G, n_pairs))[:, subject] * 0.5 + 0.05 * rin + rng.normal(0, 1, (G, n)) * sd
    genes = [f"g{i}" for i in range(G)]
    cols = [f"s{i}" for i in range(n)]
    design = pd.DataFrame({"case": case}, index=cols)
    for s in range(1, n_pairs):
        design[f"subj{s}"] = (subject == s).astype(int)
    design["rin"] = rin

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pd.DataFrame(Y, index=genes, columns=cols).to_csv(tmp / "expr.csv")
        design.to_csv(tmp / "design.csv")
        (tmp / "run.R").write_text(R_SCRIPT)
        proc = subprocess.run(["Rscript", str(tmp / "run.R"), str(tmp / "expr.csv"), str(tmp / "design.csv"), str(tmp / "out.csv")], capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr)
            print("R failed (is the limma package installed?)")
            return 2
        r = pd.read_csv(tmp / "out.csv", index_col=0)
    print(proc.stdout.strip())

    cov = design.drop(columns="case").to_numpy(float)
    beta, t, p = linear_model_fit(Y, case.astype(bool), cov, moderated=True)
    checks = {
        "logFC": (np.max(np.abs(beta - r["logFC"].to_numpy())), 1e-8),
        "t": (np.max(np.abs(t - r["t"].to_numpy()) / (1 + np.abs(r["t"].to_numpy()))), 1e-5),
        "p": (np.max(np.abs(np.log10(p) - np.log10(r["P.Value"].to_numpy()))), 1e-4),
    }
    ok = True
    for name, (err, tol) in checks.items():
        status = "ok" if err <= tol else "MISMATCH"
        ok &= err <= tol
        print(f"{name:6s} max error {err:.2e} (tolerance {tol:.0e})  {status}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
