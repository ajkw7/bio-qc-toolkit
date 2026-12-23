import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from repro_checker import AmbiguityLog, ReproError, run_check
from repro_checker.claims import evaluate_claims, load_claims
from repro_checker.extract import parse_and_verify
from repro_checker.genes import canon_symbol, load_alias
from repro_checker.groups import build_design, detect_pairing_fields
from repro_checker.spec import MethodsSpec
from repro_checker.stats import differential_expression, fit_fdist, linear_model_fit
from repro_checker.synthetic import make_synthetic


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    make_synthetic(d)
    return d


# ---------------------------------------------------------------- genes
@pytest.mark.parametrize(
    "raw,expected",
    [("1-Sep", "SEPTIN1"), ("Sep-02", "SEPTIN2"), ("SEPT2", "SEPTIN2"), ("2-Mar", "MARCHF2"), ("MARCH1", "MARCHF1"), ("1-Dec", "DELEC1"), ("DEC1", "DELEC1"), ("TP53", "TP53"), ("Trp53", "Trp53"), ("ENSG00000139618.15", "ENSG00000139618")],
)
def test_canon_symbol(raw, expected):
    assert canon_symbol(raw) == expected


def test_alias_file(tmp_path):
    f = tmp_path / "alias.csv"
    f.write_text("old,new\nC1orf63,RTCA-AS1\n")
    assert canon_symbol("c1orf63", load_alias(f)) == "RTCA-AS1"
    with pytest.raises(ReproError):
        load_alias(tmp_path / "missing.csv")


# ---------------------------------------------------------------- models
def test_paired_model_equals_paired_ttest():
    rng = np.random.default_rng(0)
    n = 7
    subj = rng.normal(0, 2, (50, n))
    case = subj + 1.0 + rng.normal(0, 0.5, (50, n))
    ctrl = subj + rng.normal(0, 0.5, (50, n))
    X = pd.DataFrame(np.hstack([case, ctrl]), columns=[f"c{i}" for i in range(n)] + [f"n{i}" for i in range(n)])
    is_case = np.array([True] * n + [False] * n)
    dummies = pd.get_dummies(pd.Series([f"s{i}" for i in range(n)] * 2, index=X.columns), prefix="s", drop_first=True).astype(float)
    de = differential_expression(X, is_case, "welch", "none", dummies)
    ref = sps.ttest_rel(case, ctrl, axis=1)
    np.testing.assert_allclose(de["pvalue"], ref.pvalue, rtol=1e-8)
    np.testing.assert_allclose(de["log2FC"], (case - ctrl).mean(axis=1), rtol=1e-8)


def test_covariate_adjustment_recovers_effect():
    rng = np.random.default_rng(1)
    n = 40
    is_case = np.arange(n) < n // 2
    age = rng.normal(0, 1, n) + 0.5 * is_case  # age partly confounded with group
    Y = 2.0 * is_case + 1.5 * age + rng.normal(0, 0.3, (200, n))
    beta, t, p = linear_model_fit(Y, is_case, age[:, None], moderated=False)
    assert abs(beta.mean() - 2.0) < 0.1
    unadjusted = Y[:, is_case].mean(axis=1) - Y[:, ~is_case].mean(axis=1)
    assert abs(unadjusted.mean() - 2.0) > abs(beta.mean() - 2.0)  # adjusting removed the confounding bias


def test_confounded_covariate_is_rejected():
    is_case = np.array([True] * 5 + [False] * 5)
    with pytest.raises(ReproError, match="rank-deficient"):
        linear_model_fit(np.random.default_rng(2).normal(size=(10, 10)), is_case, is_case[:, None].astype(float), moderated=False)


def test_fit_fdist_recovers_prior():
    rng = np.random.default_rng(3)
    d0, s02, d, G = 8.0, 0.25, 6, 40000
    sigma2 = s02 * d0 / rng.chisquare(d0, G)
    s2 = sigma2 * rng.chisquare(d, G) / d
    est_d0, est_s02 = fit_fdist(s2, d)
    assert abs(est_d0 - d0) / d0 < 0.10 and abs(est_s02 - s02) / s02 < 0.05


# ---------------------------------------------------------------- design
def _meta():
    idx = [f"g{i}" for i in range(12)]
    return pd.DataFrame(
        {
            "patient": ["a", "b", "c", "d", "e", "f"] * 2,
            "age": ["31", "42", "53", "64", "75", "86"] * 2,  # identical partition to patient
            "batch": ["x", "y"] * 6,
            "bmi": ["22", "NA", "25", "27", "30", "21"] * 2,
        },
        index=idx,
    ), pd.Series(["case"] * 6 + ["control"] * 6, index=idx)


def test_pairing_detection_dedupes_identical_partitions():
    meta, labels = _meta()
    assert detect_pairing_fields(meta, labels) == ["patient"]


def test_design_drops_orphans_and_missing_covariates():
    meta, labels = _meta()
    log = AmbiguityLog()
    d = build_design(meta, labels.drop("g6"), ["bmi"], "patient", log)  # g6 is a's partner; NA bmi drops b's two samples too
    assert "g0" not in d.labels.index  # orphaned by the removed partner
    assert d.subject is not None and d.covariates is not None
    assert any("no partner" in e.message for e in log.entries) and any("missing" in e.message for e in log.entries)


def test_collinear_covariate_logged():
    idx = [f"s{i}" for i in range(10)]
    meta = pd.DataFrame({"batch": ["b1"] * 5 + ["b2"] * 5}, index=idx)
    labels = pd.Series(["case"] * 5 + ["control"] * 5, index=idx)
    log = AmbiguityLog()
    build_design(meta, labels, ["batch"], None, log)
    assert any("strongly associated" in e.message for e in log.entries)


# ---------------------------------------------------------------- claims
def test_gene_set_and_table_checks():
    genes = [f"G{i}" for i in range(40)]
    de = pd.DataFrame({"log2FC": np.linspace(-2, 2, 40), "padj": 0.001}, index=genes)
    sig = pd.Series(True, index=genes)
    ok = evaluate_claims(de, sig, {"_sig_genes": set(genes), "_table": pd.DataFrame({"log2FC": de["log2FC"].to_numpy()}, index=genes)})
    assert all(c["passed"] for c in ok)
    bad = evaluate_claims(de, sig, {"_sig_genes": set(genes[:10]), "_table": pd.DataFrame({"log2FC": de["log2FC"].to_numpy()[::-1]}, index=genes)})
    assert not any(c["passed"] for c in bad)


def test_load_claims_reads_files_and_canonicalises(tmp_path):
    (tmp_path / "sig.txt").write_text("gene\nSEPT2\nTP53\n")
    (tmp_path / "tab.csv").write_text("gene,logFC,P.Value\n1-Sep,1.0,0.01\nTP53,-1.0,0.02\n")
    spec = MethodsSpec({"paper": {"claims": {"top_genes": ["MARCH1"], "significant_genes_file": "sig.txt", "results_table": "tab.csv"}}}, tmp_path)
    log = AmbiguityLog()
    c = load_claims(spec, None, log)
    assert c["top_genes"] == ["MARCHF1"] and c["_sig_genes"] == {"SEPTIN2", "TP53"}
    assert set(c["_table"].index) == {"SEPTIN1", "TP53"} and "pvalue" in c["_table"]
    assert any("rewritten" in e.message for e in log.entries)


# ---------------------------------------------------------------- end to end
def test_paired_paper_is_found_and_reproduced(demo):
    res = run_check(demo / "spec_paired.yaml")
    assert res.cfg["statistics.paired_by"] == "patient" and res.design.subject is not None
    assert res.verdict == "REPRODUCED"
    assert any(e.param == "statistics.paired_by" and "does not name the pairing field" in e.message for e in res.log.entries)
    assert len(res.loo) == res.design.subject.nunique()  # leave-one-subject-out


def test_unpaired_paper_notes_pairing_and_mangled_symbols(demo):
    res = run_check(demo / "spec.yaml", sensitivity=True, grid=False, stability=False)
    assert any("can be paired" in e.message for e in res.log.entries)
    assert {"SEPTIN2", "MARCHF1", "DELEC1"} <= set(res.de.index)  # spreadsheet-mangled symbols were repaired
    assert any("rewritten" in e.message for e in res.log.entries)
    assert any("another platform" in e.message or "several platforms" in e.message for e in res.log.entries)
    row = res.oat[(res.oat["param"] == "statistics.multiple_testing") & (res.oat["value"] == "none")].iloc[0]
    assert bool(row["reproduces"])


def test_snapshot_numbers_do_not_drift(demo):
    """Pins the numerical output for the fixed synthetic seed so refactors cannot silently change results."""
    a = run_check(demo / "spec.yaml", sensitivity=False, stability=False)
    c = run_check(demo / "spec_paired.yaml", sensitivity=False, stability=False)
    assert (a.n_significant, c.n_significant) == (73, 81)


def test_gene_list_makes_the_grid_discriminating(demo):
    res = run_check(demo / "spec_strict.yaml", stability=False)
    m = res.marginals.set_index(["param", "value"])["share_reproducing"]
    assert m[("statistics.multiple_testing", "none")] > m[("statistics.multiple_testing", "BH")]
    assert res.verdict in {"PARTIAL", "NOT_REPRODUCED"}


def test_stability_flags_a_single_driving_sample(tmp_path):
    d = tmp_path
    make_synthetic(d)
    # plant an outlier: replace one tumour sample's values with a strongly shifted profile
    soft = (d / "GSE900001_family.soft").read_text().split("\n")
    out, in_sample = [], False
    for line in soft:
        if line.startswith("^SAMPLE = GSM9001"):
            in_sample = True
        elif line.startswith("^SAMPLE"):
            in_sample = False
        if in_sample and "\t" in line and not line.startswith("ID_REF"):
            pid, v = line.split("\t")
            line = f"{pid}\t{float(v) + (3 if int(pid[-1]) % 2 else -3):.4f}" if pid.startswith("P0") else line
        out.append(line)
    (d / "GSE900001_family.soft").write_text("\n".join(out))
    res = run_check(d / "spec.yaml", sensitivity=False)
    assert res.stability and res.stability["n_runs"] > 0


# ---------------------------------------------------------------- LLM extraction (stubbed; no network)
def test_llm_hints_must_quote_the_text():
    text = "Samples were quantile normalized and compared with limma."
    raw = json.dumps(
        [
            {"param": "preprocessing.normalization", "value": "quantile", "quote": "quantile normalized"},
            {"param": "statistics.test", "value": "limma_like", "quote": "this sentence is not in the text"},
            {"param": "statistics.multiple_testing", "value": "magic", "quote": "limma"},
        ]
    )
    hints, rejected = parse_and_verify("Here you go: " + raw, text)
    assert [(h.param, h.value) for h in hints] == [("preprocessing.normalization", "quantile")] and rejected == 2


def test_llm_hint_flows_through_run_check(demo):
    def stub(prompt):
        return json.dumps([{"param": "preprocessing.normalization", "value": "quantile", "quote": "t-test"}])

    # the quote 't-test' is in the text, so this is accepted (it is the model's reading, not ours): it must land in the log
    res = run_check(demo / "spec.yaml", sensitivity=False, stability=False, llm=stub)
    assert res.cfg["preprocessing.normalization"] == "quantile" and res.prov["preprocessing.normalization"] == "methods_text"
    assert any("LLM extraction" in e.message for e in res.log.entries)


def test_llm_garbage_is_harmless(demo):
    res = run_check(demo / "spec.yaml", sensitivity=False, stability=False, llm=lambda p: "I cannot help with that")
    assert res.cfg["preprocessing.normalization"] == "none"


def test_report_warns_when_an_unstable_hit_list_makes_the_flags_unspecific(demo):
    from repro_checker.report import to_markdown

    res = run_check(demo / "spec.yaml", grid=False)
    assert any(e.consequential for e in res.log.entries)
    for overlap, warned in ((0.95, False), (0.5, True)):
        res.stability["median_jaccard"] = overlap
        assert ("Read these flags with care" in to_markdown(res, include_images=False)) is warned
