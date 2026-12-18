from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest
import yaml

matplotlib.use("Agg")

from repro_checker import AmbiguityLog, ReproError, run_check  # noqa: E402
from repro_checker.analysis import Analyzer, prepare  # noqa: E402
from repro_checker.claims import evaluate_claims  # noqa: E402
from repro_checker.cli import main as cli_main  # noqa: E402
from repro_checker.extract import llm_hints, parse_and_verify  # noqa: E402
from repro_checker.figures import heatmap, make_diagnostics, pca, sensitivity_plot, stability_plot, volcano  # noqa: E402
from repro_checker.genes import canon_symbol  # noqa: E402
from repro_checker.geo_loader import GeoDataset, _symbol_from_cell, load_geo, probe_to_gene  # noqa: E402
from repro_checker.groups import assign_groups, build_design  # noqa: E402
from repro_checker.sensitivity import attach_impacts, grid_search, one_at_a_time  # noqa: E402
from repro_checker.spec import MethodsSpec, paired_mentioned, resolve_config, scan_methods_text  # noqa: E402
from repro_checker.stats import collapse_probes, differential_expression, linear_model_fit, quantile_normalize  # noqa: E402
from repro_checker.synthetic import make_synthetic  # noqa: E402


# ---------------------------------------------------------------- stats
def test_quantile_normalize_averages_ties():
    X = pd.DataFrame({"a": [1.0, 1.0, 3.0], "b": [2.0, 4.0, 6.0]}, index=["g1", "g2", "g3"])
    Q = quantile_normalize(X)
    # sorted means: (1+2)/2=1.5, (1+4)/2=2.5, (3+6)/2=4.5; ties in col 'a' average (1.5+2.5)/2 = 2.0
    np.testing.assert_allclose(Q["a"].to_numpy(), [2.0, 2.0, 4.5])
    np.testing.assert_allclose(Q["b"].to_numpy(), [1.5, 2.5, 4.5])


def test_collapse_probes_max_var_max_iqr_and_empty():
    X = pd.DataFrame(
        {"a": [1.0, 0.0, 2.0], "b": [1.0, 10.0, 2.0], "c": [1.0, 5.0, 2.0], "d": [1.0, 2.0, 2.0]},
        index=["p1", "p2", "p3"],
    )
    g = pd.Series({"p1": "G1", "p2": "G1", "p3": "G2"})
    assert collapse_probes(X, g, "max_var").loc["G1", "b"] == 10.0
    assert collapse_probes(X, g, "max_iqr").loc["G1", "b"] == 10.0
    with pytest.raises(ReproError, match="No probes remained"):
        collapse_probes(X, pd.Series({"missing": "G1"}), "max_mean")


def test_limma_trend_holm_empty_and_partial_nans():
    rng = np.random.default_rng(42)
    A = rng.normal(8.0, 0.5, (50, 8))
    A[:5, :4] += 2.5
    X = pd.DataFrame(A, index=[f"G{i}" for i in range(50)], columns=[f"S{i}" for i in range(8)])
    is_case = np.array([True] * 4 + [False] * 4)
    de = differential_expression(X, is_case, "limma_trend", "holm")
    assert len(de) == 50 and (de["padj"].iloc[:5] < 0.05).all()

    # empty matrix returns empty DE table
    empty_de = differential_expression(X.iloc[:0], is_case, "welch", "BH")
    assert empty_de.empty and list(empty_de.columns) == ["log2FC", "mean_case", "mean_ctrl", "stat", "pvalue", "padj"]

    # partial NaNs work across tests
    X_nan = X.copy()
    X_nan.iloc[0, 0] = np.nan
    de_nan = differential_expression(X_nan, is_case, "limma_like", "BH")
    assert np.isfinite(de_nan.loc["G0", "pvalue"])


# ---------------------------------------------------------------- spec & extract
def test_methods_parser_avoids_false_positives_and_parses_new_variants(tmp_path):
    assert not paired_mentioned("Libraries were sequenced with 150-bp paired-end reads.")
    assert paired_mentioned("Tumour and matched normal tissue from the same patient were compared.")

    hints, _ = scan_methods_text(
        "Analyzed with limma-trend (not Bonferroni, using Holm-Bonferroni) on unadjusted p < 5% and 5-fold cross-validation."
    )
    got = {(h.param, h.value) for h in hints}
    assert ("statistics.test", "limma_trend") in got
    assert ("statistics.multiple_testing", "holm") in got
    assert ("statistics.alpha", 0.05) in got
    assert not any(h.param == "statistics.lfc_threshold" for h in hints)
    assert not any(h.value == "bonferroni" for h in hints)

    # UTF-8 inequalities
    spec_path = tmp_path / "utf8.yaml"
    spec_path.write_text("paper:\n  methods_text: 'Genes with |log2FC| ≥ 1.5 and FDR ≤ 0.01.'\n", encoding="utf-8")
    spec = MethodsSpec.load(spec_path)
    cfg, _ = resolve_config(spec, AmbiguityLog())
    assert cfg["statistics.lfc_threshold"] == 1.5 and cfg["statistics.alpha"] == 0.01


def test_extract_handles_brackets_and_errors():
    text = "Samples were quantile normalized."
    raw = 'Note [1] in methods: [{"param": "preprocessing.normalization", "value": "quantile", "quote": "quantile normalized"}]'
    hints, rejected = parse_and_verify(raw, text)
    assert len(hints) == 1 and rejected == 0

    def boom(_):
        raise RuntimeError("network down")

    with pytest.raises(ReproError, match="LLM extraction failed"):
        llm_hints(text, AmbiguityLog(), complete=boom)


# ---------------------------------------------------------------- geo_loader, genes & groups
def test_geo_loader_matrix_platform_and_multigene(tmp_path):
    expr = pd.DataFrame(
        [[10, 12, 2, 3], [1, 2, 10, 12], [5, 6, 5, 6], [0, 0, 1, 1]],
        index=["G1", "G2", "G3", "G4"],
        columns=["S1", "S2", "S3", "S4"],
    )
    meta = pd.DataFrame({"tissue": ["tumor", "tumor", "normal", "normal"]}, index=["S1", "S2", "S3", "S4"])
    m_path, meta_path = tmp_path / "counts.csv", tmp_path / "meta.csv"
    expr.to_csv(m_path)
    meta.to_csv(meta_path)
    spec = MethodsSpec({"geo": {"matrix_path": str(m_path), "meta_path": str(meta_path)}}, tmp_path)
    ds = load_geo(spec, AmbiguityLog())
    assert ds.platform == "matrix" and ds.expr.shape == (4, 4)

    # multi_gene='drop' and ENST gene_assignment
    assert _symbol_from_cell("ENST0000012345 // TP53 // tumor protein", "gene_assignment") == ("TP53", False)
    ann = pd.DataFrame({"Gene Symbol": ["TP53", "A /// B"]}, index=["P1", "P2"])
    ds2 = GeoDataset("GSE1", "", "", "GPL1", pd.DataFrame(index=["P1", "P2"]), pd.DataFrame(), ann)
    p2g_drop = probe_to_gene(ds2, None, AmbiguityLog(), multi_gene="drop")
    assert list(p2g_drop.index) == ["P1"]

    # platform pinning & invalid platform
    make_synthetic(tmp_path)
    bad_spec = MethodsSpec.load(tmp_path / "spec.yaml")
    bad_spec.data["geo"]["platform"] = "GPL999"
    with pytest.raises(ReproError, match="GPL999"):
        load_geo(bad_spec, AmbiguityLog())
    ok_spec = MethodsSpec.load(tmp_path / "spec.yaml")
    ok_spec.data["geo"]["platform"] = "GPL900"
    log = AmbiguityLog()
    load_geo(ok_spec, log)
    assert not any("several platforms" in e.message for e in log.entries)


def test_genes_and_groups_enhancements():
    assert canon_symbol("2020-09-01") == "SEPTIN1"
    assert canon_symbol("9/2/2020") == "SEPTIN2"
    assert canon_symbol("MARC1") == "MTARC1"

    idx = [f"s{i}" for i in range(6)]
    meta = pd.DataFrame(
        {
            "stage": ["Stage I", "Stage II", "Normal", "Normal", "Stage I", "Normal"],
            "tissue": ["liver", "liver", "liver", "liver", "lung", "liver"],
            "batch": ["B1", "b1 ", "B2", "b2", "B1", "B2"],
        },
        index=idx,
    )
    spec = MethodsSpec(
        {
            "groups": {
                "column": "stage",
                "case": ["Stage I", "regex:Stage\\s+II"],
                "control": "Normal",
                "filter": {"tissue": "liver"},
            }
        }
    )
    log = AmbiguityLog()
    labels = assign_groups(meta, spec, log)
    assert len(labels) == 5 and "s4" not in labels.index
    design = build_design(meta, labels, ["batch"], None, log)
    assert design.covariates is not None and design.covariates.shape[1] == 1


# ---------------------------------------------------------------- analysis, claims, sensitivity
def test_claims_pvalue_correlation_and_direction_validation():
    genes = [f"G{i}" for i in range(20)]
    de = pd.DataFrame(
        {"log2FC": np.linspace(-2, 2, 20), "pvalue": np.linspace(1e-4, 0.5, 20), "padj": np.linspace(1e-3, 0.6, 20)},
        index=genes,
    )
    sig = pd.Series(True, index=genes)
    tab = pd.DataFrame({"log2FC": de["log2FC"].to_numpy(), "pvalue": de["pvalue"].to_numpy()}, index=genes)
    checks = evaluate_claims(de, sig, {"_table": tab})
    by_name = {c["name"]: c for c in checks}
    assert by_name["table_pvalue_correlation"]["passed"] and "sign agreement" in by_name["table_log2FC_correlation"]["detail"]

    with pytest.raises(ReproError, match="Unrecognised direction"):
        evaluate_claims(de, sig, {"top_genes": {"G0": "sideways"}})


def test_sensitivity_resilience_tool_limit_and_log_transform(tmp_path):
    # non-negative raw expression triggers log_transform in sensitivity
    rng = np.random.default_rng(10)
    expr = pd.DataFrame(rng.uniform(1, 500, (30, 6)), index=[f"G{i}" for i in range(30)], columns=[f"S{i}" for i in range(6)])
    meta = pd.DataFrame({"tissue": ["case"] * 3 + ["ctrl"] * 3}, index=expr.columns)
    m_path, meta_path = tmp_path / "raw.csv", tmp_path / "meta.csv"
    expr.to_csv(m_path)
    meta.to_csv(meta_path)
    res = run_check(
        {
            "paper": {"methods_text": "t-test"},
            "geo": {"matrix_path": str(m_path), "meta_path": str(meta_path)},
            "groups": {"column": "tissue", "case": "case", "control": "ctrl"},
        },
        stability=False,
    )
    assert "preprocessing.log_transform" in set(res.oat["param"])

    # tool_limit entries are not overwritten by OAT attach_impacts
    log = AmbiguityLog()
    tl = log.add("methods", "DESeq2 unsupported", "Used Welch", "high", "statistics.test", "tool_limit")
    oat = pd.DataFrame([{"param": "statistics.test", "rel_change_n_sig": 0.5, "jaccard": 0.2, "reproduces": False, "value": "student"}])
    attach_impacts(log, oat)
    assert tl.measured_impact is None

    # large grid sampling without error
    an = Analyzer(GeoDataset("GSE1", "", "", "matrix", expr, meta, None), pd.Series(["case"] * 3 + ["control"] * 3, index=expr.columns), None)
    cfg = {
        "preprocessing.log_transform": "auto",
        "preprocessing.normalization": "none",
        "preprocessing.filter": "none",
        "preprocessing.probe_collapse": "max_mean",
        "preprocessing.multi_gene": "first",
        "preprocessing.max_missing": 0.0,
        "preprocessing.count_mode": "none",
        "preprocessing.gene_column": None,
        "statistics.test": "welch",
        "statistics.multiple_testing": "BH",
        "statistics.alpha": 0.05,
        "statistics.lfc_threshold": 0.0,
        "statistics.paired_by": "none",
        "statistics.covariates": [],
    }
    prov = {k: "default" for k in cfg}
    grid = grid_search(an, cfg, prov, None, max_combos=5, seed=1)
    assert len(grid) == 5

    # OAT handles ReproError gracefully (rank-deficient / low-df)
    oat_df = one_at_a_time(an, cfg, prov, None, {"statistics.test": (["welch", "invalid_test"], "high")})
    assert oat_df.empty


def test_analyzer_cache_and_prepare_count_mode(tmp_path):
    expr = pd.DataFrame(
        [[100, 120, 110, 10, 12, 11], [20, 25, 22, 200, 220, 210], [50, 50, 50, 50, 50, 50]],
        index=["G1", "G2", "G3"],
        columns=["S1", "S2", "S3", "S4", "S5", "S6"],
    )
    meta = pd.DataFrame({"tissue": ["case", "case", "case", "control", "control", "control"]}, index=expr.columns)
    ds = GeoDataset("GSE1", "", "", "matrix", expr, meta, None)
    labels = pd.Series(["case", "case", "case", "control", "control", "control"], index=expr.columns)
    cfg = {
        "preprocessing.log_transform": "auto",
        "preprocessing.normalization": "none",
        "preprocessing.filter": "none",
        "preprocessing.probe_collapse": "max_mean",
        "preprocessing.multi_gene": "first",
        "preprocessing.max_missing": 0.0,
        "preprocessing.count_mode": "log2_cpm",
        "preprocessing.gene_column": None,
        "statistics.test": "welch",
        "statistics.multiple_testing": "BH",
        "statistics.alpha": 0.05,
        "statistics.lfc_threshold": 0.0,
        "statistics.paired_by": "none",
        "statistics.covariates": [],
    }
    prep = prepare(ds, labels, cfg, None, AmbiguityLog(), keep_pre_norm=False)
    assert prep.pre_norm is None and "log2(CPM + 1)" in prep.steps

    an = Analyzer(ds, labels, None, max_pre=2, max_de=2)
    an.de(cfg, exclude=frozenset({"S1"}))
    assert len(an._pre) == 0 and len(an._de) == 0  # LOO bypasses cache


# ---------------------------------------------------------------- figures, report, cli, validation
def test_figures_report_and_cli(tmp_path, capsys):
    make_synthetic(tmp_path)
    rc_nosens = cli_main(["run", str(tmp_path / "spec.yaml"), "--no-sensitivity", "-o", str(tmp_path / "out_nosens")])
    assert rc_nosens in (0, 1, 2)
    assert "[high]" in capsys.readouterr().out  # unmeasured high-severity ambiguity no longer labeled [minor]

    out_dir = tmp_path / "out"
    rc = cli_main(["run", str(tmp_path / "spec.yaml"), "-o", str(out_dir)])
    assert rc in (0, 1, 2)
    capsys.readouterr()

    # resolved_config.yaml preserves lists
    rcfg = yaml.safe_load((out_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert isinstance(rcfg["config"]["statistics.covariates"], list)
    assert (out_dir / "sensitivity.png").exists() and (out_dir / "stability.png").exists()

    # plots render cleanly, including constant-matrix PCA guard
    res = run_check(tmp_path / "spec.yaml", sensitivity=True, grid=False, stability=True)
    volcano(res)
    heatmap(res)
    make_diagnostics(res)
    sensitivity_plot(res)
    stability_plot(res)

    const_res = SimpleNamespace(
        prep=SimpleNamespace(matrix=pd.DataFrame(np.ones((4, 4))), is_case=np.array([True, True, False, False])),
        cfg={"statistics.covariates": []},
        dataset=SimpleNamespace(meta=pd.DataFrame()),
    )
    ax = pca(const_res)
    assert any("zero variance" in t.get_text() for t in ax.texts)


def test_validation_script_design_is_full_rank():
    rng = np.random.default_rng(0)
    G, n_pairs = 50, 6
    n = 2 * n_pairs
    case = np.array([1] * n_pairs + [0] * n_pairs)
    subject = np.array(list(range(n_pairs)) * 2)
    rin = rng.normal(8.0, 0.8, n)
    Y = rng.normal(8, 1, (G, n))
    cov = np.column_stack([[(subject == s).astype(float) for s in range(1, n_pairs)]])
    cov = np.column_stack([(subject == s).astype(float) for s in range(1, n_pairs)] + [rin])
    beta, t, p = linear_model_fit(Y, case.astype(bool), cov, moderated=True)
    assert len(beta) == G and np.all(np.isfinite(p))


def test_regression_edge_cases(tmp_path):
    # 1. collapse_probes with all-NaN variance/IQR/mean group does not crash
    X = pd.DataFrame(
        {"a": [1.0, np.nan, 2.0], "b": [np.nan, np.nan, 3.0], "c": [np.nan, np.nan, 4.0]},
        index=["p1", "p2", "p3"],
    )
    g = pd.Series({"p1": "G1", "p2": "G1", "p3": "G2"})
    for m in ("max_var", "max_iqr", "max_mean"):
        out = collapse_probes(X, g, m)
        assert list(out.index) == ["G1", "G2"]

    # 2. build_design with inf covariate produces no NaNs; invalid regex raises ReproError
    meta = pd.DataFrame({"tissue": ["case", "case", "ctrl", "ctrl"], "age": ["10", "20", "inf", "40"]}, index=["s1", "s2", "s3", "s4"])
    labels = pd.Series(["case", "case", "control", "control"], index=meta.index)
    design = build_design(meta, labels, ["age"], None, AmbiguityLog())
    assert design.covariates is not None and np.isfinite(design.covariates.to_numpy(float)).all()
    with pytest.raises(ReproError, match="Invalid case regex"):
        assign_groups(meta, MethodsSpec({"groups": {"column": "tissue", "case": "regex:[unclosed", "control": "ctrl"}}), AmbiguityLog())

    # 3. evaluate_claims handles NaN in results_table log2FC; _read_gene_list skips header after comments
    from repro_checker.claims import _read_gene_list

    glist = tmp_path / "genes.txt"
    glist.write_text("# comment\n\ngene\nTP53\nEGFR\n", encoding="utf-8")
    assert _read_gene_list(glist) == ["TP53", "EGFR"]

    genes = [f"G{i}" for i in range(15)]
    de = pd.DataFrame({"log2FC": np.linspace(-2, 2, 15), "pvalue": np.linspace(0.01, 0.5, 15), "padj": np.linspace(0.01, 0.5, 15)}, index=genes)
    tab = pd.DataFrame({"log2FC": [np.nan] + list(np.linspace(-1.8, 2, 14))}, index=genes)
    checks = evaluate_claims(de, pd.Series(True, index=genes), {"_table": tab})
    assert checks[0]["passed"] and np.isfinite(checks[0]["observed"])

    # 4. duplicate sample IDs in meta.csv are deduplicated; pd.NA in platform cell returns None
    assert _symbol_from_cell(pd.NA, "Gene Symbol") == (None, False)
    expr_df = pd.DataFrame([[1, 2, 3, 4], [5, 6, 7, 8]], index=["G1", "G2"], columns=["S1", "S2", "S3", "S4"])
    meta_dup = pd.DataFrame({"tissue": ["case", "case", "case", "ctrl", "ctrl"]}, index=["S1", "S1", "S2", "S3", "S4"])
    m_p, meta_p = tmp_path / "m.csv", tmp_path / "meta.csv"
    expr_df.to_csv(m_p)
    meta_dup.to_csv(meta_p)
    log = AmbiguityLog()
    ds = load_geo(MethodsSpec({"geo": {"matrix_path": str(m_p), "meta_path": str(meta_p)}}, tmp_path), log)
    assert ds.meta.shape[0] == 4 and any("Duplicate sample IDs" in e.message for e in log.entries)

    # 5. resolve_config rejects bad numeric/int params; huge 10^N in methods text doesn't overflow
    scan_methods_text("Threshold was p < 10^500.")
    for bad in (
        {"statistics": {"alpha": 0}},
        {"statistics": {"alpha": "abc"}},
        {"statistics": {"lfc_threshold": -1}},
        {"figure": {"top_labels": -2}},
        {"figure": {"top_labels": True}},
    ):
        with pytest.raises(ReproError):
            resolve_config(MethodsSpec(bad), AmbiguityLog())
