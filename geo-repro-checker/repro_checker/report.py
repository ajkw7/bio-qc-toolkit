"""Write the report and machine-readable outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from .stability import MIN_JACCARD_OK
from .util import md_table

VERDICT_TEXT = {
    "REPRODUCED": "REPRODUCED: every stated claim is matched within tolerance.",
    "PARTIAL": "PARTIALLY REPRODUCED: some stated claims match and some do not.",
    "NOT_REPRODUCED": "NOT REPRODUCED: none of the stated claims match.",
    "NO_CLAIMS": "NO CLAIMS TO CHECK: the spec records no numbers from the paper, so there is nothing to compare against.",
}


def likely_explanation(res) -> list[str]:
    """Plain-language reading of the sensitivity runs: what would have to differ for the claims to match."""
    if res.verdict in {"REPRODUCED", "NO_CLAIMS"}:
        return []
    lines = []
    if len(res.oat):
        win = res.oat[res.oat["reproduces"]]
        for _, r in win.iterrows():
            lines.append(f"Changing `{r['param']}` from `{r['baseline']}` to `{r['value']}` alone reproduces every claim.")
        if win.empty:
            best = res.oat.sort_values(["claims_passed", "jaccard"], ascending=False).iloc[0]
            lines.append(
                f"No single change reproduces every claim (closest: `{best['param']}` = `{best['value']}`, {int(best['claims_passed'])}/{int(best['claims_total'])} claims)."
            )
    if len(res.grid):
        n_ok = int(res.grid["reproduces"].sum())
        lines.append(
            f"{n_ok} of {len(res.grid)} combinations of the unpinned choices reproduce every claim."
            if n_ok
            else "No combination of the unpinned choices reproduces every claim, so the difference is probably not one of the choices this tool varies (sample exclusions, a different platform or annotation version, or an analysis it cannot express)."
        )
    if not lines:
        lines.append("Every parameter is pinned by the spec, so there is nothing left to vary; the mismatch comes from the data or the unmodelled parts of the analysis.")
    return lines


def _design_line(res) -> str:
    bits = []
    if res.design.subject is not None:
        bits.append(f"paired by `{res.cfg['statistics.paired_by']}` ({res.design.subject.nunique()} subjects)")
    if res.cfg["preprocessing.batch_correction"] == "combat":
        bits.append(f"ComBat on `{res.cfg['preprocessing.batch_field']}`")
    elif res.prep.surrogates is not None:
        bits.append(f"{res.prep.surrogates.shape[1]} surrogate variable(s)")
    if res.cfg["statistics.covariates"]:
        bits.append("adjusted for " + ", ".join(f"`{c}`" for c in res.cfg["statistics.covariates"]))
    return "Model: " + (", ".join(bits) if bits else "unpaired two-group comparison") + f"; test `{res.cfg['statistics.test']}`.\n"


def _config_table(res) -> pd.DataFrame:
    rows = []
    for key, value in res.cfg.items():
        rows.append({"parameter": key, "value": value, "from": res.prov[key]})
    return pd.DataFrame(rows)


def _yaml_safe(v):
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, list):
        return [_yaml_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _yaml_safe(val) for k, val in v.items()}
    return str(v)


def to_markdown(res, include_images: bool = True) -> str:
    out = []
    ds = res.dataset
    out.append(f"# Reproducibility check: {ds.accession}\n")
    out.append(f"_{ds.title}_\n")
    if res.spec.get("paper.title"):
        out.append(f"Paper: {res.spec.get('paper.title')}  \nFigure: {res.spec.get('paper.figure', 'headline figure')}\n")
    out.append(f"## Verdict\n\n**{VERDICT_TEXT[res.verdict]}**\n")
    out.append(
        f"Data: {len(res.prep.matrix)} features x {res.prep.matrix.shape[1]} samples "
        f"({int(res.prep.is_case.sum())} case, {int((~res.prep.is_case).sum())} control). "
        f"Significant: {res.n_significant}.\n"
    )
    out.append(_design_line(res))
    if res.checks:
        out.append("### Claim checks\n")
        out.append(md_table(pd.DataFrame(res.checks)))
    why = likely_explanation(res)
    if why:
        out.append("### Likely explanation\n")
        out.extend(f"- {w}\n" for w in why)
    if include_images:
        out.append("![headline figure](headline_figure.png)\n")

    out.append("## Ambiguity log\n")
    n = len(res.log)
    n_cons = sum(1 for e in res.log.entries if e.consequential)
    out.append(
        f"{n} ambiguities logged"
        + (f"; **{n_cons} changed the result materially** when varied (>{10}% change in significant genes or <0.8 overlap)." if res.oat is not None and len(res.oat) else ".")
        + " Ranked: measured-consequential first, then by a-priori severity.\n"
    )
    if n_cons and len(res.oat) and res.stability and res.stability["median_jaccard"] < MIN_JACCARD_OK:
        out.append(
            f"**Read these flags with care:** the hit list already changes this much when one {res.stability['unit']} is left out "
            f"(median overlap {res.stability['median_jaccard']:.2f}), so a flag does not show that the choice itself matters.\n"
        )
    out.append(res.log.to_markdown())

    if len(res.oat):
        out.append("\n## Sensitivity: one choice at a time\n")
        out.append("Each row changes one unpinned choice from the baseline and re-runs everything.\n")
        show = res.oat.copy()
        show["rel_change_n_sig"] = show["rel_change_n_sig"].map(lambda v: f"{v:+.0%}")
        out.append(md_table(show[["param", "baseline", "value", "n_sig", "rel_change_n_sig", "jaccard", "claims_passed", "claims_total", "reproduces"]], "{:.2f}"))
        if include_images:
            out.append("\n![sensitivity](sensitivity.png)\n")
    if len(res.marginals):
        out.append("\n## Which choices the claims need\n")
        n_ok = int(res.grid["reproduces"].sum())
        m = res.marginals
        spread = m.groupby("param")["share_reproducing"].agg(lambda s: s.max() - s.min())
        informative = spread[spread > 0.15].index.tolist()
        out.append(
            f"{n_ok} of {len(res.grid)} combinations of the unpinned choices reproduce every claim "
            f"({n_ok / len(res.grid):.1%}). Claims quoted with a tolerance are matched by chance by some combinations, "
            "so this is a hint, not proof of what the authors did.\n"
        )
        if informative:
            out.append("Per value, the share of combinations that reproduce the claims (only choices where the share differs clearly between values):\n")
            out.append(md_table(m[m["param"].isin(informative)], "{:.2f}"))
        else:
            out.append(
                "No single choice stands out: the share of reproducing combinations is similar for every value. "
                "The stated claims are too loose to tell the choices apart; add more numbers from the paper (a gene list, exact counts) to the spec.\n"
            )
    elif len(res.grid) and res.checks:
        out.append("\n## Which choices the claims need\n\nNo combination of the unpinned choices reproduces every claim.\n")

    if res.stability:
        s = res.stability
        out.append(f"\n## Sample influence (leave one {s['unit']} out)\n")
        out.append(
            f"{s['n_runs']} re-runs{' (random subset)' if s['sampled'] else ''}. Significant genes ranged {s['n_sig_min']}-{s['n_sig_max']} "
            f"(baseline {s['baseline_n_sig']}); overlap with the baseline set: median Jaccard {s['median_jaccard']:.2f}, worst {s['min_jaccard']:.2f}. "
            f"{s['verdict_flips']} removals changed the verdict (count claims with tight tolerances flip easily). "
            f"{s['fragile_genes']} of {s['baseline_n_sig']} baseline hits were lost in more than 10% of re-runs.\n"
        )
        if s["min_jaccard"] < 0.8 and s["median_jaccard"] - s["min_jaccard"] >= 0.10:
            out.append(f"Most influential {s['unit']}s: {', '.join(s['most_influential'])}. One of these drives the result.\n")
        elif s["median_jaccard"] < 0.8:
            out.append("Every removal changes the hit list noticeably: with this sample size, genes near the threshold are not stable.\n")
        else:
            out.append(f"No single {s['unit']} drives the result.\n")
        out.append(md_table(res.loo.sort_values("jaccard").head(8), "{:.2f}"))
        if include_images:
            out.append("\n![stability](stability.png)\n")

    out.append("\n## Resolved configuration\n")
    out.append(md_table(_config_table(res)))
    out.append("\n## Preprocessing steps\n")
    out.extend(f"- {s}\n" for s in res.prep.steps)
    used = res.design.labels
    out.append(f"\n## Samples\n\n{len(used)} samples used. Case: {', '.join(used[used == 'case'].index[:12])}{' ...' if (used == 'case').sum() > 12 else ''}. "
               f"Control: {', '.join(used[used == 'control'].index[:12])}{' ...' if (used == 'control').sum() > 12 else ''}.\n")
    if include_images:
        out.append("\n## Diagnostics\n\n![diagnostics](diagnostics.png)\n")
    return "\n".join(out)


def write_outputs(res, out_dir: Path) -> None:
    from .pipeline import save_figures

    out_dir.mkdir(parents=True, exist_ok=True)
    res.log.save(out_dir)
    res.de.sort_values("pvalue").to_csv(out_dir / "de_results.csv", index_label="gene")
    if len(res.oat):
        res.oat.to_csv(out_dir / "sensitivity_oat.csv", index=False)
    if len(res.grid):
        res.grid.to_csv(out_dir / "sensitivity_grid.csv", index=False)
    if len(res.loo):
        res.loo.to_csv(out_dir / "stability_leave_one_out.csv", index=False)
        res.gene_stability.rename("share_of_reruns_significant").to_csv(out_dir / "gene_stability.csv", index_label="gene")
    save_figures(res, out_dir)
    with open(out_dir / "resolved_config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({"config": {k: _yaml_safe(v) for k, v in res.cfg.items()}, "provenance": res.prov}, fh, sort_keys=False)
    summary = {
        "accession": res.dataset.accession,
        "verdict": res.verdict,
        "n_significant": res.n_significant,
        "n_ambiguities": len(res.log),
        "n_consequential": sum(1 for e in res.log.entries if e.consequential),
        "likely_explanation": likely_explanation(res),
        "stability": res.stability,
        "checks": [{k: (bool(v) if isinstance(v, bool) else v) for k, v in c.items()} for c in res.checks],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    (out_dir / "report.md").write_text(to_markdown(res), encoding="utf-8")
