"""Generate a fake GEO series (SOFT family file) plus three specs, so the tool can be tried offline.

The series has tumour / normal pairs from the same patients (with a patient effect), a third
'adjacent' arm, numeric age, batch, a few spreadsheet-mangled gene symbols (1-Sep ...) in the platform
table, multi-gene and unannotated probes, and one sample on a second platform.

Three simulated papers use it:
  spec.yaml         unpaired Welch on RAW p < 0.05 and |log2FC| >= 1. The methods text only says "t-test",
                    "p < 0.05" and "fold change > 2". Claims are counts and a few top genes.
  spec_strict.yaml  the same paper, but the spec also holds the paper's significant-gene list and results
                    table, which tell analysis choices apart much better than counts do.
  spec_paired.yaml  a paired design (BH FDR < 0.05, fold change > 1.5). The methods say "paired" but the spec
                    does not name the pairing field; the checker finds it in the metadata.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .stats import collapse_probes, differential_expression

METHODS_UNPAIRED = (
    "Differential expression between tumour and adjacent normal tissue was assessed with a t-test. "
    "Genes with p < 0.05 and fold change > 2 were considered significant and are shown in the volcano plot (Figure 2B)."
)
METHODS_PAIRED = (
    "Tumour and matched normal samples from the same patient were compared with a paired t-test. "
    "Genes with Benjamini-Hochberg FDR < 0.05 and fold change > 1.5 were considered significant (Figure 3A)."
)
MANGLED = [("SEPTIN2", "2-Sep"), ("MARCHF1", "1-Mar"), ("DELEC1", "1-Dec")]


def _claims(de: pd.DataFrame, sig: pd.Series, tol: float) -> dict:
    top = de[sig].sort_values("pvalue").head(8)
    return {
        "n_significant": int(sig.sum()),
        "n_up": int((sig & (de["log2FC"] > 0)).sum()),
        "n_down": int((sig & (de["log2FC"] < 0)).sum()),
        "top_genes": {g: ("up" if top.loc[g, "log2FC"] > 0 else "down") for g in top.index},
        "tolerance": tol,
    }


def make_synthetic(out_dir, seed: int = 7, n_genes: int = 1800, n_pairs: int = 8, n_de: int = 140):
    """Write the series and three specs into out_dir; return the path of spec.yaml."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i:04d}" for i in range(n_genes)]
    base = rng.normal(8, 2, n_genes)
    gene_sd = rng.lognormal(np.log(0.45), 0.45, n_genes)
    lfc = np.zeros(n_genes)
    de_idx = rng.choice(n_genes, n_de, replace=False)
    lfc[de_idx] = rng.choice([-1, 1], n_de) * rng.uniform(0.6, 2.2, n_de)
    patient_effect = rng.normal(0, 1, (n_pairs, n_genes)) * (0.8 * gene_sd)

    cells = list(genes)  # what the platform table says (some symbols get mangled)
    for k, (clean, mangled) in enumerate(MANGLED):
        genes[de_idx[k]], cells[de_idx[k]] = clean, mangled

    # ---- probes: (id, annotation cell, canonical first gene, gene index or -1, mean offset)
    probes = [(f"P{i:05d}", cells[i], genes[i], i, 0.0) for i in range(n_genes)]
    for k, i in enumerate(rng.choice(n_genes, int(0.15 * n_genes), replace=False)):  # second, weaker probe
        probes.append((f"P{n_genes + k:05d}", cells[i], genes[i], int(i), -1.0))
    for k in range(20):  # probes hitting two genes
        a, b = rng.choice(n_genes, 2, replace=False)
        probes.append((f"PM{k:04d}", f"{cells[a]} /// {cells[b]}", genes[a], int(a), -0.5))
    for k in range(30):  # unannotated probes
        probes.append((f"PX{k:04d}", "---", None, -1, 0.0))
    gi = np.array([p[3] for p in probes])
    off = np.array([p[4] for p in probes])
    null_mean = rng.normal(6, 1, len(probes))
    gi_c = np.where(gi >= 0, gi, 0)

    # ---- samples
    ages = rng.integers(35, 75, n_pairs)
    samples = []
    for arm, n, dose in (("tumor", n_pairs, 1.0), ("normal", n_pairs, 0.0), ("adjacent", 4, 0.5)):
        for j in range(n):
            samples.append(dict(arm=arm, dose=dose, patient=j, offset=rng.normal(0, 0.25), batch=str(rng.choice(["b1", "b2"]))))
    for i, s in enumerate(samples, start=1):
        s["gsm"] = f"GSM{9000 + i}"

    values = {}
    for s in samples:
        mean = np.where(gi >= 0, base[gi_c] + off + lfc[gi_c] * s["dose"] + patient_effect[s["patient"], gi_c], null_mean)
        sd = np.where(gi >= 0, gene_sd[gi_c], 0.5)
        values[s["gsm"]] = mean + s["offset"] + rng.normal(0, 1, len(probes)) * sd

    # ---- write SOFT
    acc, gpl = "GSE900001", "GPL900"
    lines = [
        f"^SERIES = {acc}",
        "!Series_title = Synthetic tumour vs normal expression profiling (demo data)",
        "!Series_summary = Simulated data for the reproducibility checker. Not real.",
        f"!Series_geo_accession = {acc}",
        f"!Series_platform_id = {gpl}",
        f"^PLATFORM = {gpl}",
        f"!Platform_geo_accession = {gpl}",
        "!Platform_title = Synthetic expression array",
        "#ID = Probe ID",
        "#Gene Symbol = Gene symbol",
        "!Platform_table_begin",
        "ID\tGene Symbol",
    ]
    lines += [f"{p[0]}\t{p[1]}" for p in probes]
    lines.append("!Platform_table_end")
    for s in samples:
        lines += [
            f"^SAMPLE = {s['gsm']}",
            f"!Sample_title = {s['arm']} sample {s['gsm'][-2:]}",
            f"!Sample_geo_accession = {s['gsm']}",
            f"!Sample_source_name_ch1 = {s['arm']} tissue",
            f"!Sample_platform_id = {gpl}",
            f"!Sample_characteristics_ch1 = tissue: {s['arm']}",
            f"!Sample_characteristics_ch1 = patient: P{s['patient'] + 1:02d}",
            f"!Sample_characteristics_ch1 = age: {ages[s['patient']]}",
            f"!Sample_characteristics_ch1 = batch: {s['batch']}",
            "#ID_REF = ",
            "#VALUE = log2 expression",
            "!sample_table_begin",
            "ID_REF\tVALUE",
        ]
        lines += [f"{probes[i][0]}\t{values[s['gsm']][i]:.4f}" for i in range(len(probes))]
        lines.append("!sample_table_end")
    lines += [  # a stray sample on another platform with no table, as real series sometimes have
        "^SAMPLE = GSM9099",
        "!Sample_title = cell line control",
        "!Sample_geo_accession = GSM9099",
        "!Sample_source_name_ch1 = cell line",
        "!Sample_platform_id = GPL901",
        "!Sample_characteristics_ch1 = tissue: cell line",
        "#ID_REF = ",
        "#VALUE = ",
        "!sample_table_begin",
        "ID_REF\tVALUE",
        "!sample_table_end",
    ]
    soft = out_dir / f"{acc}_family.soft"
    soft.write_text("\n".join(lines) + "\n")

    # ---- what the simulated papers reported
    X = pd.DataFrame(values, index=[p[0] for p in probes])
    p2g = pd.Series({p[0]: p[2] for p in probes if p[2] is not None})
    keep = [s for s in samples if s["arm"] in {"tumor", "normal"}]
    cols = [s["gsm"] for s in keep]
    G = collapse_probes(X[cols], p2g, "max_mean")
    is_case = np.array([s["arm"] == "tumor" for s in keep])

    de_a = differential_expression(G, is_case, "welch", "none")  # paper A: unpaired, raw p
    sig_a = (de_a["pvalue"] < 0.05) & (de_a["log2FC"].abs() >= 1.0)
    claims_a = _claims(de_a, sig_a, 0.05)

    pat = pd.Series([f"P{s['patient']}" for s in keep], index=cols)
    dummies = pd.get_dummies(pat, prefix="subj", drop_first=True).astype(float)
    de_c = differential_expression(G, is_case, "welch", "BH", dummies)  # paper C: paired, BH
    sig_c = (de_c["padj"] < 0.05) & (de_c["log2FC"].abs() >= 0.585)
    claims_c = _claims(de_c, sig_c, 0.05)

    (out_dir / "paper_significant_genes.txt").write_text("gene\n" + "\n".join(sorted(sig_a[sig_a].index)) + "\n")
    de_a[["log2FC", "pvalue"]].rename_axis("gene").to_csv(out_dir / "paper_results.csv")

    geo = {"accession": acc, "soft_path": soft.name}
    groups = {"column": "tissue", "case": "tumor", "control": "normal"}

    def write(name, spec, header):
        (out_dir / name).write_text(header + yaml.safe_dump(spec, sort_keys=False, width=100))

    paper_a = {"title": "A synthetic tumour signature (demo)", "figure": "Figure 2B", "methods_text": METHODS_UNPAIRED, "claims": claims_a}
    write("spec.yaml", {"paper": paper_a, "geo": geo, "groups": groups, "figure": {"type": "volcano"}},
          "# Demo spec. Claims come from a simulated paper (unpaired Welch, raw p < 0.05, |log2FC| >= 1); counts only.\n")
    strict = dict(paper_a, claims=dict(claims_a, significant_genes_file="paper_significant_genes.txt", results_table="paper_results.csv"))
    write("spec_strict.yaml", {"paper": strict, "geo": geo, "groups": groups, "figure": {"type": "volcano"}},
          "# Same simulated paper, but the spec also holds its significant-gene list and results table.\n")
    paper_c = {"title": "A synthetic paired tumour signature (demo)", "figure": "Figure 3A", "methods_text": METHODS_PAIRED, "claims": claims_c}
    write("spec_paired.yaml", {"paper": paper_c, "geo": geo, "groups": groups, "figure": {"type": "volcano"}},
          "# Simulated paper with a paired design. The spec does not name the pairing field; the checker must find it.\n")
    return out_dir / "spec.yaml"
