import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from repro_checker import AmbiguityLog, ReproError, run_check
from repro_checker.claims import evaluate_claims, verdict
from repro_checker.groups import assign_groups
from repro_checker.spec import MethodsSpec, resolve_config, scan_methods_text
from repro_checker.stats import collapse_probes, differential_expression, moderated_t, quantile_normalize
from repro_checker.synthetic import make_synthetic


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    return make_synthetic(d), d


# ---------------------------------------------------------------- stats
def test_quantile_normalize_equalises_distributions():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 5)) * np.arange(1, 6) + np.arange(5))
    Q = quantile_normalize(X)
    ref = np.sort(Q.iloc[:, 0].to_numpy())
    for j in range(1, 5):
        np.testing.assert_allclose(np.sort(Q.iloc[:, j].to_numpy()), ref)


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(30, 10)))
    is_case = np.array([True] * 5 + [False] * 5)
    de = differential_expression(X, is_case, "welch", "none")
    ref = sps.ttest_ind(X.to_numpy()[:, :5], X.to_numpy()[:, 5:], axis=1, equal_var=False)
    np.testing.assert_allclose(de["pvalue"], ref.pvalue)
    np.testing.assert_allclose(de["log2FC"], X.iloc[:, :5].mean(axis=1) - X.iloc[:, 5:].mean(axis=1))


def test_moderated_t_shrinks_toward_prior_and_is_valid():
    rng = np.random.default_rng(2)
    sd = rng.lognormal(0, 0.4, 3000)[:, None]
    case, ctrl = rng.normal(0, 1, (3000, 4)) * sd, rng.normal(0, 1, (3000, 4)) * sd
    t, p, info = moderated_t(case, ctrl)
    assert 0 < info["prior_df"] < np.inf
    assert 0.03 < (p < 0.05).mean() < 0.07  # null p-values are roughly uniform


def test_bh_and_bonferroni_order():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(100, 8)))
    X.iloc[:10, :4] += 3
    is_case = np.array([True] * 4 + [False] * 4)
    bh = differential_expression(X, is_case, "welch", "BH")
    bon = differential_expression(X, is_case, "welch", "bonferroni")
    assert (bon["padj"] >= bh["padj"] - 1e-12).all()


def test_collapse_probes_max_mean():
    X = pd.DataFrame({"a": [1.0, 5.0, 2.0], "b": [1.0, 7.0, 2.0]}, index=["p1", "p2", "p3"])
    g = pd.Series({"p1": "G1", "p2": "G1", "p3": "G2"})
    out = collapse_probes(X, g, "max_mean")
    assert out.loc["G1", "a"] == 5.0 and out.loc["G2", "a"] == 2.0


# ---------------------------------------------------------------- spec / methods text
def test_methods_text_hints_and_notes():
    hints, notes = scan_methods_text(
        "Genes with p < 0.05 and a 2-fold change were significant by t-test; samples were quantile normalized."
    )
    got = {(h.param, h.value) for h in hints}
    assert ("statistics.alpha", 0.05) in got
    assert ("statistics.lfc_threshold", 1.0) in got
    assert ("preprocessing.normalization", "quantile") in got
    msgs = " ".join(n["message"] for n in notes)
    assert "adjusted" in msgs and "Student" in msgs


@pytest.mark.parametrize(
    "text,param,value",
    [
        ("Student\u2019s t-test was used.", "test", "student"),
        ("genes with |log2(FC)| \u2265 1.5", "lfc_threshold", 1.5),
        ("log2(fold change) > 1", "lfc_threshold", 1.0),
        ("log2 fold change (FC) > 2", "lfc_threshold", 2.0),
        ("log2FoldChange > 1", "lfc_threshold", 1.0),
        ("log2FC cutoff of 1", "lfc_threshold", 1.0),
        ("fold change (FC) greater than 2", "lfc_threshold", 1.0),
        ("a fold change of at least 2", "lfc_threshold", 1.0),
        ("|FC| > 2", "lfc_threshold", 1.0),
        ("padj < 0.01", "alpha", 0.01),
        ("p.adjust < 0.01", "alpha", 0.01),
        ("adj.P.Val < 0.01", "alpha", 0.01),
        ("adjusted p-value (padj) < 0.01", "alpha", 0.01),
        ("false discovery rate (FDR) < 0.1", "alpha", 0.1),
        ("an FDR of 1%", "alpha", 0.01),
        ("p-value cutoff of 0.01", "alpha", 0.01),
        ("p < 1 \u00d7 10\u22125", "alpha", 1e-5),
    ],
)
def test_methods_text_spellings(text, param, value):
    hints, _ = scan_methods_text(text)
    assert [h.value for h in hints if h.param == f"statistics.{param}"] == [value]


@pytest.mark.parametrize(
    "text",
    [
        "Cells were stained with anti-Fc > 2 h before sorting.",
        "TP53 had a p of 0.03 (raw p) of 0.04.",
        "P = 0.03",
        "p53 < 0.5",
        "time step < 0.05 s",
        "log2 intensity above 6",
        "log10 fold change > 1",
        "RNA with an integrity number above 7 and n > 3 per group",
        "10-fold cross-validation",
        "fold changes were computed for 2 groups",
    ],
)
def test_methods_text_does_not_invent_thresholds(text):
    hints, _ = scan_methods_text(text)
    assert not [h for h in hints if h.param in ("statistics.alpha", "statistics.lfc_threshold")]


def test_adjusted_p_threshold_is_not_reported_as_raw():
    for text, raw in (("padj < 0.05", False), ("p-value (adjusted) < 0.05", False), ("p < 0.05", True)):
        _, notes = scan_methods_text(text)
        assert any("without saying whether p-values were adjusted" in n["message"] for n in notes) is raw


def test_tool_limits_flagged():
    _, notes = scan_methods_text("A paired analysis with ComBat batch correction was done using DESeq2.")
    msgs = " ".join(n["message"] for n in notes)
    assert "batch" in msgs.lower() and "count model" in msgs  # pairing is handled by the pipeline, not flagged as a limit


def test_spec_value_beats_text_and_clash_is_logged():
    log = AmbiguityLog()
    spec = MethodsSpec({"paper": {"methods_text": "Bonferroni correction was applied."}, "statistics": {"multiple_testing": "BH"}})
    cfg, prov = resolve_config(spec, log)
    assert cfg["statistics.multiple_testing"] == "BH" and prov["statistics.multiple_testing"] == "spec"
    assert any("suggests" in e.message for e in log.entries)


def test_invalid_value_rejected():
    with pytest.raises(ReproError):
        resolve_config(MethodsSpec({"statistics": {"test": "magic"}}), AmbiguityLog())


def test_log_does_not_duplicate():
    log = AmbiguityLog()
    log.add("s", "m", "r", param="p")
    log.add("s", "m", "r", param="p")
    assert len(log) == 1


# ---------------------------------------------------------------- claims
def test_claims_pass_fail_and_verdict():
    de = pd.DataFrame({"log2FC": [2, -2, 0.1, 1.5], "padj": [0.001] * 4}, index=list("ABCD"))
    sig = pd.Series([True, True, False, True], index=de.index)
    checks = evaluate_claims(de, sig, {"n_significant": 3, "top_genes": {"A": "up", "B": "up"}, "min_gene_overlap": 1.0})
    by = {c["name"]: c for c in checks}
    assert by["n_significant"]["passed"]
    assert not by["top_genes"]["passed"] and "opposite direction" in by["top_genes"]["detail"]
    assert verdict(checks) == "PARTIAL" and verdict([]) == "NO_CLAIMS"


# ---------------------------------------------------------------- groups
def test_group_errors_list_available_fields():
    meta = pd.DataFrame({"tissue": ["a", "a", "b", "b"]}, index=list("wxyz"))
    with pytest.raises(ReproError, match="Available fields"):
        assign_groups(meta, MethodsSpec({"groups": {"column": "nope", "case": "a", "control": "b"}}), AmbiguityLog())


def test_case_variants_merged_and_third_arm_logged():
    meta = pd.DataFrame({"t": ["Tumor", "tumor", "normal", "Normal", "other"]}, index=list("abcde"))
    log = AmbiguityLog()
    labels = assign_groups(meta, MethodsSpec({"groups": {"column": "t", "case": "tumor", "control": "normal"}}), log)
    assert (labels == "case").sum() == 2 and (labels == "control").sum() == 2
    assert any("neither group" in e.message for e in log.entries)


# ---------------------------------------------------------------- end to end
def test_end_to_end_finds_the_planted_ambiguity(demo, tmp_path):
    spec_path, _ = demo
    res = run_check(spec_path, out_dir=tmp_path / "out")
    assert res.verdict in {"PARTIAL", "NOT_REPRODUCED"}  # BH default does not match the raw-p claims
    row = res.oat[(res.oat["param"] == "statistics.multiple_testing") & (res.oat["value"] == "none")].iloc[0]
    assert bool(row["reproduces"])
    mt = [e for e in res.log.entries if e.param == "statistics.multiple_testing"]
    assert mt and all(e.consequential for e in mt)
    for name in ["report.md", "ambiguity_log.csv", "headline_figure.png", "diagnostics.png", "de_results.csv", "summary.json"]:
        assert (tmp_path / "out" / name).exists()


def test_pinning_the_right_choices_reproduces(demo, tmp_path):
    spec_path, _ = demo
    spec = MethodsSpec.load(spec_path)
    spec.data["statistics"] = {"test": "welch", "multiple_testing": "none", "alpha": 0.05, "lfc_threshold": 1.0, "paired_by": "none"}
    spec.data["preprocessing"] = {"normalization": "none", "filter": "none", "probe_collapse": "max_mean", "batch_correction": "none"}
    res = run_check(spec)
    assert res.verdict == "REPRODUCED"
    assert res.oat.empty  # nothing left unpinned, so nothing to vary


def test_missing_claims_is_flagged_not_faked(demo):
    spec_path, _ = demo
    spec = MethodsSpec.load(spec_path)
    spec.data["paper"].pop("claims")
    res = run_check(spec, sensitivity=False)
    assert res.verdict == "NO_CLAIMS"
    assert any("no numerical claims" in e.message for e in res.log.entries)


def test_bad_group_label_raises_readable_error(demo):
    spec_path, _ = demo
    spec = MethodsSpec.load(spec_path)
    spec.data["groups"]["case"] = "metastasis"
    with pytest.raises(ReproError, match="Observed values"):
        run_check(spec, sensitivity=False)
