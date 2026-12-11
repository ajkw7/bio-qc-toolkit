"""Builds notebooks/walkthrough.ipynb. Run:  python notebooks/build_notebook.py  (then execute it)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md(
        "# Reproducibility checker: walkthrough\n\n"
        "Give the checker a GEO series and a paper's methods. It recreates the headline figure, compares it with the numbers the paper reports, "
        "and logs every place where the paper left a choice open, then measures which of those choices matter.\n\n"
        "This notebook runs offline on a **synthetic** series (`examples/synthetic`) with three simulated papers:\n\n"
        "| spec | what the simulated paper did | what the spec gives the checker |\n|---|---|---|\n"
        "| `spec.yaml` | unpaired Welch test, **raw** p < 0.05, \\|log2FC\\| >= 1 | methods text (\"t-test\", \"p < 0.05\", \"fold change > 2\"), counts, top genes |\n"
        "| `spec_strict.yaml` | the same paper | the above **plus** its significant-gene list and results table |\n"
        "| `spec_paired.yaml` | paired design, BH FDR < 0.05, fold change > 1.5 | methods text that says \"paired\" but no pairing field |\n\n"
        "To use a real paper, copy `examples/spec_template.yaml`, fill it in, and point `SPEC` at it."
    ),
    code(
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from repro_checker import run_check, MethodsSpec\n"
        "from repro_checker.ambiguity import AmbiguityLog\n"
        "from repro_checker.figures import make_figure, make_diagnostics\n"
        "from repro_checker.geo_loader import load_geo\n"
        "from repro_checker.groups import describe_samples\n"
        "from repro_checker.report import likely_explanation\n\n"
        "pd.set_option('display.max_colwidth', 120)\n"
        "pd.set_option('display.width', 220)\n"
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "DATA = ROOT / 'examples' / 'synthetic'\n"
        "OUT = ROOT / 'notebooks' / 'output'\n"
        "print(MethodsSpec.load(DATA / 'spec.yaml').methods_text)"
    ),
    md("## 1. Look at the data first\n\nBefore writing `groups:` in the spec you need to know which metadata field holds the condition. This is what `repro-check inspect` prints."),
    code(
        "ds = load_geo(MethodsSpec.load(DATA / 'spec.yaml'), AmbiguityLog())\n"
        "print(ds.accession, '-', ds.title, '|', ds.expr.shape[0], 'probes x', ds.expr.shape[1], 'samples')\n"
        "describe_samples(ds.meta)"
    ),
    md("## 2. Paper A: only counts and a few genes to go on"),
    code(
        "a = run_check(DATA / 'spec.yaml', out_dir=OUT / 'paper_a')\n"
        "print('verdict:', a.verdict, '| significant genes:', a.n_significant)\n"
        "pd.DataFrame(a.checks)"
    ),
    code("for line in likely_explanation(a):\n    print('-', line)"),
    code("fig = make_figure(a)\nplt.show()"),
    md(
        "### The ambiguity log\n\n"
        "Each entry says what was unclear, what the checker did instead, and, after the sensitivity run, whether the choice **mattered**. "
        "An entry is *consequential* when varying that one choice changed the number of significant genes by more than 10%, or dropped the overlap with the baseline gene set below 0.8."
    ),
    code("log = a.log.ranked_frame()\nlog[['id','severity','consequential','stage','param','message','resolution']]"),
    md("### Which single choices change the answer?\n\nEach row changes one unpinned choice and re-runs the whole analysis."),
    code(
        "oat = a.oat.copy()\n"
        "oat['rel_change_n_sig'] = oat['rel_change_n_sig'].map('{:+.0%}'.format)\n"
        "oat[['param','baseline','value','n_sig','rel_change_n_sig','jaccard','claims_passed','claims_total','reproduces']]"
    ),
    md(
        "Note the pairing row: the checker noticed that samples pair up by `patient` in the metadata and tried a paired analysis as an alternative, "
        "even though the methods never mention pairing. Also look at the gene names in the volcano plot: three platform symbols were spreadsheet-mangled (`2-Sep`, `1-Mar`, `1-Dec`) "
        "and were repaired to `SEPTIN2`, `MARCHF1`, `DELEC1`; the log records it."
    ),
    md(
        "## 3. Paper B: the same paper, but the spec holds its gene list\n\n"
        "Counts leave many analysis variants looking alike. A gene list and a results table are much stricter."
    ),
    code(
        "b = run_check(DATA / 'spec_strict.yaml')\n"
        "pd.DataFrame(b.checks)[['name','claimed','observed','passed','detail']]"
    ),
    code(
        "print(f\"{int(b.grid['reproduces'].sum())} of {len(b.grid)} combinations of the unpinned choices reproduce every claim\")\n"
        "m = b.marginals\n"
        "m[m.groupby('param')['share_reproducing'].transform(lambda s: s.max() - s.min()) > 0.15]"
    ),
    md("A value whose share is clearly higher than its alternatives is what the authors most likely used. Here the multiple-testing choice stands out; the others do not, so the claims cannot tell them apart."),
    md("## 4. Paper C: a paired design the spec never names\n\nThe methods say \"paired t-test\" and \"matched normal samples from the same patient\". The spec has no `paired_by`."),
    code(
        "c = run_check(DATA / 'spec_paired.yaml', out_dir=OUT / 'paper_c')\n"
        "print('verdict:', c.verdict, '| paired by:', c.cfg['statistics.paired_by'], '|', c.design.subject.nunique(), 'subjects')\n"
        "pd.DataFrame(c.checks)[['name','claimed','observed','passed','detail']]"
    ),
    code("c.log.ranked_frame().query(\"param == 'statistics.paired_by' or stage == 'stability'\")[['severity','stage','message','resolution']]"),
    md(
        "### Does the result survive losing one subject?\n\n"
        "The checker re-runs the analysis leaving out each subject in turn (each sample when unpaired). Overlap with the baseline hit list tells you whether one subject drives the result, "
        "or whether the hit list is simply fragile at this sample size."
    ),
    code(
        "loo = c.loo.sort_values('jaccard')\n"
        "fig, ax = plt.subplots(figsize=(6, 3.2))\n"
        "ax.bar(loo['removed'].astype(str), loo['jaccard'], color='#0072B2')\n"
        "ax.axhline(0.8, color='k', lw=0.6, ls='--')\n"
        "ax.set_ylim(0, 1)\n"
        "ax.set_ylabel('Jaccard with baseline hits')\n"
        "ax.set_xlabel('subject removed')\n"
        "ax.set_title('Leave one subject out', fontsize=10)\n"
        "plt.show()\n"
        "c.stability"
    ),
    md("## 5. Close the loop: pin what you learned\n\nPinning a value in the spec ends the ambiguity: it is no longer logged as unknown or varied."),
    code(
        "pinned = MethodsSpec.load(DATA / 'spec.yaml')\n"
        "pinned.data['statistics'] = {'test': 'welch', 'multiple_testing': 'none', 'alpha': 0.05, 'lfc_threshold': 1.0, 'paired_by': 'none'}\n"
        "pinned.data['preprocessing'] = {'normalization': 'none', 'filter': 'none', 'probe_collapse': 'max_mean'}\n"
        "a2 = run_check(pinned)\n"
        "print('verdict:', a2.verdict)\n"
        "pd.DataFrame(a2.checks)[['name','claimed','observed','passed']]"
    ),
    md("## 6. Diagnostics\n\nA flat p-value histogram with a spike near zero, no sample whose distribution is far from the rest, and case/control separation on a leading PC are what a healthy comparison looks like."),
    code("fig = make_diagnostics(c)\nplt.show()"),
    md(
        "## Reading the result honestly\n\n"
        "- `REPRODUCED` means the numbers, lists and tables you recorded are matched within tolerance. Nothing more is checked.\n"
        "- The one-at-a-time table is the solid evidence. The full-factorial search is a hint: with loose claims some combinations match by chance.\n"
        "- Entries with `source = tool_limit` are things this tool cannot do (ComBat, count-based RNA-seq models). A failure there says more about the tool than the paper.\n"
        "- The stability analysis separates one influential sample (a candidate unreported exclusion) from general fragility at small n.\n"
        "- The data here are simulated; the point is to exercise the machinery, not to say anything about real papers."
    ),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path(__file__).with_name("walkthrough.ipynb")
nbf.write(nb, out)
print("wrote", out)
