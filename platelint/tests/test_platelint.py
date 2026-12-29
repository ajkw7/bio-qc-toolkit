import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from platelint import (
    Effects,
    SCENARIOS,
    correct_positional,
    export_worklist,
    merge_layout,
    optimise_layout,
    optimise_layouts,
    optimise_strips,
    read_matrix,
    read_tidy,
    simulate_plate,
    validate,
)
from platelint.checks import Thresholds
from platelint.cli import main
from platelint.geometry import PlateFormat, all_wells, neighbour_edges, parse_well, well_name
from platelint.layout import parse_counts, suggest_for_report
from platelint.simulate import design, make_layout

TH = Thresholds(n_perm=199)


def verdicts(df):
    rep = validate(df, thresholds=TH).plates[0]
    return rep, {r.name: r.status for r in rep.results}


# ---------------------------------------------------------------- geometry / io
def test_well_names_roundtrip():
    assert parse_well("A01") == (0, 0) and parse_well("p24") == (15, 23) and parse_well("B7") == (1, 6)
    assert well_name(15, 23) == "P24"
    with pytest.raises(ValueError):
        parse_well("??")


@pytest.mark.parametrize("size,edge,interior", [(96, 36, 60), (384, 76, 308)])
def test_edge_counts(size, edge, interior):
    w = all_wells(PlateFormat.from_size(size))
    assert w["is_edge"].sum() == edge and (~w["is_edge"]).sum() == interior
    assert w["is_corner"].sum() == 4


def test_neighbour_edges_count():
    w = all_wells(PlateFormat.from_size(96))
    assert len(neighbour_edges(w["row"].to_numpy(), w["col"].to_numpy())) == 8 * 11 + 7 * 12


def test_read_matrix(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("My plate,,\n,1,2\nA,0.5,0.6\nB,0.7,x\n", encoding="utf-8")
    d = read_matrix(f)
    assert len(d) == 4 and d.loc[(d.row == 0) & (d.col == 1), "value"].item() == 0.6
    assert np.isnan(d.loc[(d.row == 1) & (d.col == 1), "value"].item())
    assert d["plate_id"].iloc[0] == "My plate"


def test_read_matrix_tsv_and_offset_columns(tmp_path):
    f = tmp_path / "p.tsv"
    f.write_text("My TSV\n\t2\t3\nA\t0.5\t0.6\nB\t0.7\t0.8\n", encoding="utf-8")
    d = read_matrix(f)
    assert set(d["col"]) == {1, 2}
    assert d.loc[(d.row == 0) & (d.col == 1), "value"].item() == 0.5


def test_read_tidy_stringdtype_partial_one_based_and_excel(tmp_path):
    # Buffered 96-well plate starting at row=2, col=2 (1-based) and StringDtype
    df = pd.DataFrame({
        "row": pd.Series(["B", "C", "B", "C"], dtype="string"),
        "col": [2, 2, 3, 3],
        "value": [1.0, 1.1, 1.2, 1.3],
    })
    got = read_tidy(df)
    assert set(got["row"]) == {1, 2} and set(got["col"]) == {1, 2}

    df_num = pd.DataFrame({"row": [2, 3], "col": [2, 3], "value": [1.0, 2.0]})
    got_num = read_tidy(df_num)
    assert list(got_num["row"]) == [1, 2] and list(got_num["col"]) == [1, 2]

    # Excel roundtrip (optional dependency)
    pytest.importorskip("openpyxl")
    xlsx = tmp_path / "plate.xlsx"
    df_num.to_excel(xlsx, index=False)
    got_xlsx = read_tidy(xlsx)
    assert len(got_xlsx) == 2 and list(got_xlsx["row"]) == [1, 2]


def _two_plates():
    data = pd.concat([simulate_plate(96, "random", seed=i, plate_id=str(i + 1)) for i in range(2)], ignore_index=True)
    data = data[["plate_id", "row", "col", "value"]]
    lay = data[["plate_id", "row", "col"]].copy()
    lay["cmpd"] = "p" + lay["plate_id"] + "_" + (lay["row"] % 4).astype(str)
    lay["kind"] = "sample"
    lay["plate_id"] = lay["plate_id"].astype(int)    # read back from a csv, ids like '1' are integers
    lay[["row", "col"]] += 1
    return data, lay


@pytest.mark.parametrize("name", ["plate_id", "Plate", "barcode"])
def test_merge_layout_per_plate(name):
    data, lay = _two_plates()
    out = merge_layout(data, lay.rename(columns={"plate_id": name}).sample(frac=1, random_state=0), condition_cols=["cmpd"],
                       role_col="kind", plate_col="barcode" if name == "barcode" else None)
    assert list(out.columns) == ["plate_id", "row", "col", "value", "condition", "role"]
    pd.testing.assert_frame_equal(out[data.columns.to_list()], data)
    assert (out["condition"] == "p" + data["plate_id"] + "_" + (data["row"] % 4).astype(str)).all()


def test_merge_layout_single_layout_serves_every_plate():
    data, lay = _two_plates()
    one = lay[lay["plate_id"] == 1]
    for layout in (one.drop(columns="plate_id"), one.assign(plate_id="template")):
        out = merge_layout(data, layout, condition_cols=["cmpd"])
        assert len(out) == len(data) and out["condition"].str.startswith("p1_").all()


def test_merge_layout_rejects_unclear_plates():
    data, lay = _two_plates()
    with pytest.raises(ValueError, match=r"no wells for plate\(s\) 2; it describes 1"):
        merge_layout(data, lay[lay["plate_id"] == 1], condition_cols=["cmpd"])
    with pytest.raises(ValueError, match="--layout-plate-col"):
        merge_layout(data, lay.rename(columns={"plate_id": "barcode"}), condition_cols=["cmpd"])
    with pytest.raises(ValueError, match="'nope' not found"):
        merge_layout(data, lay, condition_cols=["cmpd"], plate_col="nope")


def test_cli_layout_per_plate(tmp_path):
    data, lay = _two_plates()
    data[["row", "col"]] += 1
    data.to_csv(tmp_path / "d.csv", index=False)
    lay.rename(columns={"plate_id": "barcode"}).to_csv(tmp_path / "l.csv", index=False)
    main(["correct", str(tmp_path / "d.csv"), "--layout", str(tmp_path / "l.csv"), "--layout-plate-col", "barcode",
          "--condition-cols", "cmpd", "--force", "--out", str(tmp_path / "o.csv")])
    out = pd.read_csv(tmp_path / "o.csv")
    assert (out["condition"].str[1].astype(int) == out["plate_id"]).all()


def test_cli_thresholds(tmp_path, capsys):
    f = tmp_path / "s.csv"
    main(["simulate", "--size", "96", "--scenario", "edge_evaporation", "--out", str(f)])
    args = ["check", str(f), "--condition-col", "condition", "--role-col", "role"]
    capsys.readouterr()
    main(args)
    default = capsys.readouterr().out
    assert default == validate(read_tidy(f)).to_text() + "\n"    # today's defaults
    assert "[FAIL] edge_effect" in default
    main([*args, "--edge-d-fail", "50"])
    assert "[WARN] edge_effect" in capsys.readouterr().out
    main([*args, "--edge-d-warn", "50", "--edge-d-fail", "50"])
    assert "[PASS] edge_effect" in capsys.readouterr().out
    main(["correct", str(f), "--condition-col", "condition", "--role-col", "role", "--out", str(tmp_path / "o.csv"),
          "--edge-d-warn", "50", "--edge-d-fail", "50"])
    assert "edge effect" not in capsys.readouterr().out


@pytest.mark.parametrize("bad", [["--edge-d-warn", "3"], ["--n-perm", "50"], ["--alpha", "0"], ["--zprime-fail", "0.9"],
                                 ["--min-group", "1"], ["--moran-warn", "nan"]])
def test_cli_rejects_thresholds_that_cannot_work(tmp_path, capsys, bad):
    with pytest.raises(SystemExit) as e:
        main(["check", str(tmp_path / "unused.csv"), *bad])
    assert e.value.code == 2 and bad[0][2:].replace("-", "_") in capsys.readouterr().err


def test_duplicate_wells_raise():
    df = pd.DataFrame({
        "plate_id": ["p1", "p1"],
        "row": [0, 0],
        "col": [0, 0],
        "value": [1.0, 1.1],
    })
    with pytest.raises(ValueError, match="duplicate wells"):
        validate(df)


# ---------------------------------------------------------------- detection
@pytest.mark.parametrize("size", [96, 384])
def test_clean_random_plates_rarely_flagged(size):
    flagged = 0
    for s in range(20):
        _, st = verdicts(simulate_plate(size, "random", SCENARIOS["clean"], seed=s))
        flagged += any(st.get(k) in ("warn", "fail") for k in
                       ("edge_effect", "gradient", "row_col_effect", "interleave", "spatial_clusters",
                        "randomisation_position", "randomisation_clustering", "control_placement"))
    assert flagged <= 2          # alpha = 0.01 over ~8 tests: ~8% expected


@pytest.mark.parametrize("size", [96, 384])
@pytest.mark.parametrize("scen,check", [("edge_evaporation", "edge_effect"), ("row_gradient", "gradient"),
                                        ("col_gradient", "gradient"), ("interleave", "interleave")])
def test_artefacts_detected(size, scen, check):
    hits = sum(verdicts(simulate_plate(size, "random", SCENARIOS[scen], seed=s))[1][check] in ("warn", "fail")
               for s in range(8))
    assert hits >= 7


def test_edge_effect_sign_and_size():
    rep, _ = verdicts(simulate_plate(96, "random", Effects(edge=-0.15, edge_decay=0.0), seed=3))
    r = rep.get("edge_effect")
    assert r.status == "fail" and -20 < r.stats["edge_minus_interior_pct"] < -8   # corners push it a bit below -15


def test_hotspot_detected_in_384():
    hits = sum(verdicts(simulate_plate(384, "random", Effects(hotspot=0.25), seed=s))[1]["spatial_clusters"] != "pass"
               for s in range(8))
    assert hits >= 6


def test_blocked_layout_flagged_as_confounded():
    rep, st = verdicts(simulate_plate(96, "rowblock", SCENARIOS["clean"], seed=1))
    assert st["randomisation_position"] == "fail" and st["randomisation_clustering"] == "fail"
    assert st["confounding"] in ("warn", "fail")


def test_confounding_escalates_with_edge_effect():
    rep, st = verdicts(simulate_plate(96, "colblock", SCENARIOS["edge_evaporation"], seed=1))
    assert st["edge_effect"] == "fail" and st["confounding"] == "fail"


def test_controls_on_edge_flagged():
    rep, st = verdicts(simulate_plate(96, "edge_controls", SCENARIOS["clean"], seed=2))
    assert st["control_placement"] == "fail"
    assert "outer ring" in rep.get("control_placement").summary


def test_random_controls_calibrated():
    ok = sum(verdicts(simulate_plate(96, "random", SCENARIOS["clean"], seed=s))[1]["control_placement"] == "pass"
             for s in range(40))
    assert ok >= 38


def test_role_aliases_and_robust_zprime():
    df = simulate_plate(96, "random", SCENARIOS["clean"], seed=4)
    df["role"] = df["role"].replace({"neg": "vehicle", "pos": "positive_control"})
    rep, st = verdicts(df)
    assert st["control_placement"] == "pass" and st["control_quality"] == "pass"
    cq = rep.get("control_quality")
    assert "z_prime_robust" in cq.stats and cq.stats["z_prime_robust"] > 0.5

    # Inject single 10x outlier into positive control -> classic Z' drops, robust Z' stays high
    pos_idx = df.index[df["role"] == "positive_control"][0]
    df.loc[pos_idx, "value"] *= 10.0
    rep2, st2 = verdicts(df)
    cq2 = rep2.get("control_quality")
    assert cq2.stats["z_prime"] < 0.5 and cq2.stats["z_prime_robust"] > 0.5
    assert "outlier" in cq2.summary


def test_outlier_does_not_trigger_false_gradient():
    df = simulate_plate(96, "random", SCENARIOS["clean"], seed=12)
    df.loc[40, "value"] *= 12.0
    rep, st = verdicts(df)
    assert st["gradient"] == "pass"


def test_blank_subtracted_plate_uses_log_mode():
    df = simulate_plate(96, "random", Effects(edge=-0.15), seed=5)
    # Add 4 BLANK wells with negative/zero blank-subtracted readings
    blank_idx = df.index[df["condition"] == "S01"][:4]
    df.loc[blank_idx, "condition"] = "BLANK"
    df.loc[blank_idx, "role"] = "blank"
    df.loc[blank_idx, "value"] = [-0.01, 0.0, 0.005, -0.002]
    rep, st = verdicts(df)
    assert rep.context["meta"]["scale"] == "log"
    assert st["edge_effect"] == "fail"


def test_1536_row_letters_in_row_col_effect():
    df = simulate_plate(1536, "random", SCENARIOS["clean"], seed=1)
    # Shift row 27 ('AB') strongly
    df.loc[df["row"] == 27, "value"] *= 1.4
    rep, st = verdicts(df)
    assert st["row_col_effect"] in ("warn", "fail")
    assert "row AB" in rep.get("row_col_effect").summary


def test_json_strict_no_nan_when_zprime_degenerate():
    df = simulate_plate(96, "random", SCENARIOS["clean"], seed=0)
    df.loc[df["role"].isin(["neg", "pos"]), "value"] = 1.0
    rep = validate(df, thresholds=TH)
    dumped = json.dumps(rep.to_dict(), allow_nan=False)
    assert '"z_prime": null' in dumped


def test_unlabelled_plate_never_fails_on_signal():
    d = simulate_plate(96, "rowblock", SCENARIOS["clean"], seed=4).drop(columns=["condition", "role"])
    rep, st = verdicts(d)
    assert all(v != "fail" for k, v in st.items() if k in ("edge_effect", "gradient", "row_col_effect", "spatial_clusters"))
    assert st["randomisation"] == "info"


def test_small_plate_skips_spatial_checks():
    d = simulate_plate(96, "random", seed=0).query("row < 3 and col < 4")
    rep = validate(d, size=96, thresholds=TH).plates[0]
    assert rep.get("positional_checks").status == "skip"


def test_duplicate_conditions_n2_can_fail_edge_and_gradient_unbiased():
    rng = np.random.default_rng(17)
    lay = make_layout(96, "random", rng=rng)
    # Force exact n=2 replicates per condition across all 96 wells (48 conditions).
    conds = [f"C{i // 2:02d}" for i in range(96)]
    rng.shuffle(conds)
    df = simulate_plate(96, lay, SCENARIOS["clean"], seed=17)
    df["condition"] = conds
    df["role"] = "sample"
    # Inject a strong 30% edge increase and known condition offsets.
    cond_eff = {f"C{i:02d}": 1.0 + 0.03 * (i % 5) for i in range(48)}
    df["value"] = df["condition"].map(cond_eff) * (1.0 + rng.normal(0.0, 0.04, size=96))
    df.loc[df["ring"] == 0, "value"] *= 1.30
    rep, st = verdicts(df)
    assert st["edge_effect"] == "fail", f"expected n=2 edge fail, got {rep.get('edge_effect')}"
    # Effect size should be unbiased (~+30%), not halved to ~+15%.
    pct = rep.get("edge_effect").stats["edge_minus_interior_pct"]
    assert 20.0 <= pct <= 42.0, f"expected unbiased edge %, got {pct}"


def test_duplicate_conditions_n2_clean_passes():
    rng = np.random.default_rng(23)
    lay = make_layout(96, "random", rng=rng)
    conds = [f"C{i // 2:02d}" for i in range(96)]
    rng.shuffle(conds)
    df = simulate_plate(96, lay, SCENARIOS["clean"], seed=23)
    df["condition"] = conds
    df["role"] = "sample"
    df["value"] = 100.0 * (1.0 + rng.normal(0.0, 0.03, size=96))
    _, st = verdicts(df)
    assert st["edge_effect"] == "pass"
    assert st["gradient"] == "pass"


def test_unreplicated_n1_with_controls_can_fail_edge():
    rng = np.random.default_rng(31)
    lay = make_layout(96, "random", rng=rng)
    df = simulate_plate(96, lay, SCENARIOS["clean"], seed=31)
    # 16 replicated controls spanning edge and interior, plus 80 singleton sample conditions.
    edge_idx = df.index[df["ring"] == 0][:8].tolist()
    inner_idx = df.index[df["ring"] >= 1][:8].tolist()
    ctrl_idx = set(edge_idx + inner_idx)
    df["role"] = ["neg" if i in ctrl_idx else "sample" for i in df.index]
    df["condition"] = ["DMSO" if i in ctrl_idx else f"S{i:03d}" for i in df.index]
    df["value"] = 100.0 * (1.0 + rng.normal(0.0, 0.03, size=96))
    df.loc[df["ring"] == 0, "value"] *= 1.35
    rep, st = verdicts(df)
    assert st["edge_effect"] == "fail", f"expected control-backed fail, got {rep.get('edge_effect')}"


def test_randomisation_pvalues_roughly_uniform_under_null():
    ps = []
    for s in range(40):
        rep, _ = verdicts(simulate_plate(96, "random", SCENARIOS["clean"], seed=100 + s))
        ps.append(rep.get("randomisation_position").p_value)
    assert np.mean(np.array(ps) < 0.05) < 0.25 and np.mean(ps) > 0.25


def test_layout_reuse_and_cross_plate_checks():
    lay = make_layout(96, "random", rng=np.random.default_rng(0))
    same = pd.concat([simulate_plate(96, lay, seed=i, plate_id=f"p{i}") for i in range(3)])
    exp_same = validate(same, thresholds=TH)
    by_same = {r.name: r for r in exp_same.experiment_results}
    assert by_same["layout_reuse"].status == "warn"

    # Partial reuse: 2 distinct layouts across 3 plates
    lay2 = make_layout(96, "random", rng=np.random.default_rng(1))
    partial = pd.concat([
        simulate_plate(96, lay, seed=0, plate_id="p0"),
        simulate_plate(96, lay, seed=1, plate_id="p1"),
        simulate_plate(96, lay2, seed=2, plate_id="p2"),
    ])
    exp_part = validate(partial, thresholds=TH)
    assert {r.name: r for r in exp_part.experiment_results}["layout_reuse"].status == "warn"

    # Distinct layouts + trending medians across 6 plates
    frames = []
    for i in range(6):
        f = simulate_plate(96, "random", seed=i, plate_id=f"p{i}")
        f["value"] *= (1.0 + 0.15 * i)
        frames.append(f)
    exp_trend = validate(pd.concat(frames), thresholds=TH)
    by_trend = {r.name: r for r in exp_trend.experiment_results}
    assert by_trend["layout_reuse"].status == "pass"
    assert by_trend["cross_plate_drift"].status == "warn"


# ---------------------------------------------------------------- optimiser
def test_optimiser_counts_and_no_adjacent_replicates():
    counts = design(96)
    t0 = time.perf_counter()
    lay = optimise_layout(counts, size=96, seed=1, iterations=30000)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    assert lay["condition"].value_counts().to_dict() == counts
    e = neighbour_edges(lay["row"].to_numpy(), lay["col"].to_numpy())
    c = lay["condition"].to_numpy()
    assert (c[e[:, 0]] == c[e[:, 1]]).sum() <= 2


def test_optimiser_rejects_zero_count():
    with pytest.raises(ValueError, match="positive replicate count"):
        optimise_layout({"A": 0, "B": 10}, size=96)


def test_optimiser_spreads_controls():
    lay = optimise_layout(design(96), size=96, seed=1, iterations=8000)
    for name in ("NEG", "POS"):
        g = lay[lay.condition == name]
        assert g.row.nunique() >= 6 and g.col.nunique() >= 8


def test_optimiser_buffer_edge_leaves_ring_empty():
    counts = parse_counts("A:10,B:10,C:10,NEG:6,POS:6")
    lay = optimise_layout(counts, size=96, buffer_edge=True, seed=0, iterations=5000)
    assert (lay.loc[lay.is_edge, "condition"] == "BUFFER").all()
    assert not (lay.loc[~lay.is_edge, "condition"] == "BUFFER").any()


def test_optimiser_rejects_overfull_design():
    with pytest.raises(ValueError):
        optimise_layout({"A": 70}, size=96, buffer_edge=True)


def test_suggested_layout_passes_randomisation_and_preserves_roles():
    df = simulate_plate(96, "rowblock", SCENARIOS["edge_evaporation"], seed=5)
    df["condition"] = df["condition"].replace({"NEG": "CtrlA", "POS": "CtrlB"})
    rep = validate(df, thresholds=TH).plates[0]
    new, chk = suggest_for_report(rep)
    assert new is not None and all(r.status == "pass" for r in chk)
    assert set(new.loc[new["condition"] == "CtrlA", "role"]) == {"neg"}
    assert set(new.loc[new["condition"] == "CtrlB", "role"]) == {"pos"}


def test_optimise_strips_and_export_worklist(tmp_path):
    strips = optimise_strips({"DrugA": 3, "DrugB": 3, "DMSO": 2}, steps=8, size=96, axis="col", seed=1)
    assert len(strips) == 96
    for ser in ("DrugA", "DrugB", "DMSO"):
        sub = strips[strips["series"] == ser]
        assert len(sub) == (3 if ser != "DMSO" else 2) * 8
        assert sub["step"].nunique() == 8

    for fmt_name, col_check in (("generic", "volume_ul"), ("opentrons", "Transfer Volume"), ("echo", "Sample Name")):
        out = tmp_path / f"wl_{fmt_name}.csv"
        wl = export_worklist(strips, path=out, fmt=fmt_name, volume_ul=25.0)
        assert out.exists() and col_check in wl.columns
        if fmt_name == "echo":
            assert (wl["Transfer Volume"] == 25000.0).all()


# ---------------------------------------------------------------- hot spot
def test_hotspot_located_and_detected_in_384():
    eff = Effects(hotspot=0.25, hotspot_sigma=1.5)
    hits = 0
    for s in range(10):
        df = simulate_plate(384, "random", eff, seed=s)
        r = validate(df, thresholds=TH).plates[0].get("hot_spot")
        hits += r.status in ("warn", "fail")
        if r.status != "pass":
            # the reported centre must be near the true peak of the simulated blob
            peak = df.loc[df["pos_factor"].idxmax()]
            cr, cc = (ord(r.stats["centre"][0]) - 65), int(r.stats["centre"][1:]) - 1
            assert abs(cr - peak["row"]) <= 3 and abs(cc - peak["col"]) <= 3
    assert hits >= 9


def test_hotspot_check_quiet_without_patch():
    """No false alarms from noise, from a broad edge effect, or from a plate-wide gradient."""
    flagged = 0
    for s in range(15):
        for eff in (Effects(cv=0.10), Effects(edge=-0.15), Effects(col_gradient=0.2)):
            df = simulate_plate(96, "random", eff, seed=300 + s)
            flagged += validate(df, thresholds=TH).plates[0].get("hot_spot").status != "pass"
    assert flagged <= 1


# ---------------------------------------------------------------- CLI & plotting
def test_plots_do_not_mutate_rcparams():
    before = plt.rcParams["axes.edgecolor"]
    df = simulate_plate(96, "random", SCENARIOS["edge_evaporation"], seed=0)
    rep = validate(df, thresholds=TH).plates[0]
    from platelint.plots import diagnostic_figure
    fig = diagnostic_figure(rep)
    plt.close(fig)
    assert plt.rcParams["axes.edgecolor"] == before


def test_cli_simulate_check_suggest(tmp_path, capsys):
    from platelint.cli import main
    sim = tmp_path / "sim.csv"
    assert main(["simulate", "--size", "96", "--layout-name", "rowblock", "--scenario", "edge_evaporation",
                 "--out", str(sim)]) == 0
    out = tmp_path / "report"
    code = main(["check", str(sim), "--condition-col", "condition", "--role-col", "role", "--out", str(out)])
    assert code == 1                                   # problems found -> non-zero exit for pipelines
    text = capsys.readouterr().out
    assert "edge_effect" in text and "confounding" in text
    assert (out / "report.json").exists() and (out / "summary.csv").exists()
    sug_csv = list(out.glob("*_suggested_layout.csv"))
    assert list(out.glob("*_diagnostics.png")) and sug_csv
    assert pd.read_csv(sug_csv[0])["row"].min() == 1   # consistent 1-based CSV output

    lay = tmp_path / "lay.csv"
    fig = tmp_path / "lay.png"
    wl = tmp_path / "wl.csv"
    assert main(["suggest", "--size", "96", "--conditions", "A:10,B:10,C:10,NEG:6,POS:6", "--buffer-edge",
                 "--figure", str(fig), "--worklist", str(wl), "--out", str(lay)]) == 0
    got = pd.read_csv(lay)
    assert got["condition"].value_counts()["BUFFER"] == 36
    assert fig.exists() and wl.exists()


def test_cli_check_clean_plate_exits_zero(tmp_path):
    from platelint.cli import main
    sim = tmp_path / "clean.csv"
    for seed in range(20):       # a clean random plate passes nearly always; find one deterministically
        main(["simulate", "--size", "96", "--scenario", "clean", "--seed", str(seed), "--out", str(sim)])
        if main(["check", str(sim), "--condition-col", "condition", "--role-col", "role"]) == 0:
            return
    pytest.fail("no clean plate passed in 20 tries")


# ---------------------------------------------------------------- correction
def _err(c, col):
    return float(np.sqrt(np.mean((c[col] / c["true_signal"] - 1) ** 2)))


@pytest.mark.parametrize("size", [96, 384])
def test_correction_brings_error_back_towards_noise_floor(size):
    raw_err, fix_err, clean_after = [], [], 0
    for s in range(6):
        df = simulate_plate(size, "random", Effects(edge=-0.15, col_gradient=0.2), seed=60 + s)
        c, info = correct_positional(df, thresholds=TH)
        assert info[0].applied
        clean_after += info[0].verdict_after in ("pass", "warn")
        raw_err.append(_err(c, "value_raw")); fix_err.append(_err(c, "value"))
    assert clean_after >= 5
    assert np.mean(fix_err) < 0.7 * np.mean(raw_err) and np.mean(fix_err) < 0.07      # noise floor is 0.05


def test_correction_rechecks_hotspot_and_is_finite():
    df = simulate_plate(384, "random", Effects(hotspot=0.35, hotspot_sigma=2.0), seed=3)
    c, info = correct_positional(df, thresholds=TH)
    assert info[0].applied and "local hot spot (smoothed)" in info[0].applied
    assert np.isfinite(c["value"]).all() and (c["value"] > 0).all()

    # Extreme positive surface cannot blow up to inf/nan
    df_ext = simulate_plate(96, "random", Effects(edge=-0.65, col_gradient=-0.2), seed=2)
    c_ext, _ = correct_positional(df_ext, thresholds=TH)
    assert np.isfinite(c_ext["value"]).all() and (c_ext["value"] > 0).all()


def test_correction_leaves_clean_plate_alone():
    for s in range(30):
        df = simulate_plate(96, "random", SCENARIOS["clean"], seed=s)
        c, info = correct_positional(df, thresholds=TH)
        if not info[0].applied:
            assert np.allclose(c["value"], c["value_raw"]) and (c["correction"] == 0).all()
            return
    pytest.fail("every clean plate was flagged")


def test_correction_refuses_confounded_layout():
    df = simulate_plate(96, "colblock", SCENARIOS["edge_evaporation"], seed=1)
    c, info = correct_positional(df, thresholds=TH)
    assert info[0].refused and "confounded" in info[0].refused
    assert np.allclose(c["value"], c["value_raw"])
    forced, finfo = correct_positional(df, thresholds=TH, force=True)
    assert not finfo[0].refused and not np.allclose(forced["value"], forced["value_raw"])


def test_correction_does_not_touch_condition_differences():
    """Condition means after correction must stay in the same order and spacing as the truth."""
    df = simulate_plate(384, "random", Effects(edge=-0.15, row_gradient=0.2), seed=11)
    c, _ = correct_positional(df, thresholds=TH)
    got = c.groupby("condition")["value"].mean()
    truth = c.groupby("condition")["true_signal"].mean()
    assert np.corrcoef(got, truth)[0, 1] > 0.999
    assert np.abs(got / truth - 1).max() < 0.03


def test_cli_correct(tmp_path, capsys):
    from platelint.cli import main
    sim = tmp_path / "sim.csv"
    main(["simulate", "--size", "384", "--scenario", "edge_evaporation", "--out", str(sim)])
    out = tmp_path / "fixed.csv"
    assert main(["correct", str(sim), "--condition-col", "condition", "--role-col", "role", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "removed" in text and "edge effect" in text
    got = pd.read_csv(out)
    assert {"value_raw", "value_corrected", "correction"} <= set(got.columns) and got["row"].min() == 1
    blocked = tmp_path / "blocked.csv"
    main(["simulate", "--size", "96", "--layout-name", "colblock", "--scenario", "edge_evaporation", "--out", str(blocked)])
    assert main(["correct", str(blocked), "--condition-col", "condition", "--role-col", "role", "--out", str(out)]) == 2


# ---------------------------------------------------------------- suggester options
def test_fixed_and_excluded_wells_respected():
    counts = parse_counts("A:10,B:10,C:10,NEG:8,POS:8,BLANK:4")
    lay = optimise_layout(counts, size=96, seed=3, iterations=6000,
                          fixed={"A01": "BLANK", "H12": "BLANK", "D06": "POS"}, exclude=["B03", "G10"])
    at = lay.set_index("well")["condition"]
    assert at["A01"] == "BLANK" and at["H12"] == "BLANK" and at["D06"] == "POS"
    assert at["B03"] == "EXCLUDED" and at["G10"] == "EXCLUDED"
    live = lay[lay.condition != "EXCLUDED"]["condition"].value_counts()
    assert live["A"] == 10 and live["POS"] == 8 and live["NEG"] == 8
    assert live.sum() == 94 and live["BLANK"] == 94 - 46        # unused wells become extra blanks


def test_fixed_well_errors():
    counts = parse_counts("A:10,B:10,NEG:6,POS:6")
    with pytest.raises(ValueError):
        optimise_layout(counts, size=96, fixed={"A01": "NOPE"}, iterations=10)
    with pytest.raises(ValueError):
        optimise_layout(counts, size=96, fixed={"B03": "A"}, exclude=["B03"], iterations=10)
    with pytest.raises(ValueError):
        optimise_layout(counts, size=96, buffer_edge=True, fixed={"A01": "A"}, iterations=10)


def test_one_distinct_layout_per_plate_avoids_reuse_warning():
    layouts = optimise_layouts(design(96), 3, seed=0, size=96, iterations=3000)
    frames = [simulate_plate(96, lay, SCENARIOS["clean"], seed=i, plate_id=f"p{i}") for i, lay in enumerate(layouts)]
    exp = validate(pd.concat(frames), thresholds=TH)
    assert {r.name: r.status for r in exp.experiment_results}["layout_reuse"] == "pass"


def test_cli_suggest_plates_and_pins(tmp_path):
    from platelint.cli import main
    out = tmp_path / "lay.csv"
    assert main(["suggest", "--size", "96", "--conditions", "A:10,B:10,C:10,NEG:6,POS:6,BLANK:4", "--fixed", "A01:BLANK",
                 "--exclude", "H12", "--plates", "2", "--out", str(out)]) == 0
    a, b = pd.read_csv(tmp_path / "lay_plate1.csv"), pd.read_csv(tmp_path / "lay_plate2.csv")
    assert (a.set_index("well").loc["A01", "condition"] == "BLANK") and (b.set_index("well").loc["H12", "condition"] == "EXCLUDED")
    assert not (a["condition"].to_numpy() == b["condition"].to_numpy()).all()


# ---------------------------------------------------------------- regression tests
def test_parse_well_rejects_zero_column():
    for bad in ("A0", "A00", "B00"):
        with pytest.raises(ValueError):
            parse_well(bad)


def test_read_matrix_rejects_zero_column_header(tmp_path):
    f = tmp_path / "zero_col.csv"
    f.write_text("Plate\n,0,1,2\nA,1.0,2.0,3.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No plate matrix found"):
        read_matrix(f)


def _matrix_text(sep, fmt, n_rows=8, n_cols=12):
    rng = np.random.default_rng(0)
    rows = [sep.join(["", *map(str, range(1, n_cols + 1))])]
    rows += [sep.join([chr(65 + r), *(fmt(v) for v in rng.uniform(0.2, 3.0, n_cols))]) for r in range(n_rows)]
    return "\n".join(rows) + "\n"


def test_decimal_commas_are_read(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text(_matrix_text(",", lambda v: f"{v:.3f}"), encoding="utf-8")
    want = read_matrix(f)["value"]
    for sep, fmt in ((";", lambda v: f"{v:.3f}".replace(".", ",")), ("\t", lambda v: f"{v:.3f}".replace(".", ",")),
                     (",", lambda v: '"' + f"{v:.3f}".replace(".", ",") + '"')):
        f.write_text(_matrix_text(sep, fmt), encoding="utf-8")
        d = read_matrix(f)
        assert list(d["value"]) == list(want) and "unread" not in d

    f.write_text("well;value\nA01;0,51\nA02;1,234\n", encoding="utf-8")
    assert list(read_tidy(f)["value"]) == [0.51, 1.234]


def test_ambiguous_or_shifted_numbers_are_rejected(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("\t1\t2\nA\t1,234\t5,678\n", encoding="utf-8")
    with pytest.raises(ValueError, match="thousands"):
        read_matrix(f)
    f.write_text("\t1\t2\nA\t1,234,567\t5,678\n", encoding="utf-8")
    assert list(read_matrix(f)["value"]) == [1234567, 5678]
    f.write_text("\t1\t2\nA\t0,51\t5.67\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mix"):
        read_matrix(f)
    # Unquoted decimal commas in a comma-separated file: 0,512 becomes two cells.
    f.write_text(",1,2\nA,0,512,0,604\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more cells"):
        read_matrix(f)
    f.write_text("row,col,value\nA,1,0,51\nA,2,0,49\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more cells"):
        read_tidy(f)


@pytest.mark.parametrize("cmd", ["check", "correct"])
def test_cli_fails_when_a_plate_cannot_be_read(tmp_path, capsys, cmd):
    from platelint.cli import main
    f, out = tmp_path / "p.csv", str(tmp_path / "out")
    f.write_text(_matrix_text(",", lambda v: "OVER"), encoding="utf-8")
    assert main([cmd, str(f), "--matrix", "--out", out]) == (1 if cmd == "check" else 2)
    f.write_text("well,value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no wells"):
        main([cmd, str(f), "--out", out])
    capsys.readouterr()

    # Four readable wells are too few to check, which used to end in SKIP and exit code 0.
    f.write_text("\n,1,2,3\nA,OVER,0.2,0.3\nB,OVER,0.5,0.4\n", encoding="utf-8")
    assert main([cmd, str(f), "--matrix", "--out", out]) == 1
    text = capsys.readouterr()
    assert "2 (OVER x2)" in text.out + text.err


def test_read_tidy_existing_value_and_plate_col():
    df = pd.DataFrame({
        "well": ["A01", "A02"],
        "value": ["ignore", "ignore"],
        "od": [1.5, 2.5],
        "plate_id": ["old", "old"],
        "plate": ["p1", "p1"],
    })
    got = read_tidy(df, value_col="od", plate_col="plate")
    assert list(got["value"]) == [1.5, 2.5]
    assert list(got["plate_id"]) == ["p1", "p1"]


def test_inf_and_all_nan_handled_gracefully():
    df = simulate_plate(96, "random", SCENARIOS["clean"], seed=0)
    df.loc[0, "value"] = np.inf
    df.loc[1, "value"] = -np.inf
    rep = validate(df, thresholds=TH)
    assert rep.plates[0].n_measured == 94

    all_nan = df.copy()
    all_nan["value"] = np.nan
    rep_nan = validate(all_nan, thresholds=TH)
    assert rep_nan.plates[0].n_measured == 0
    fixed_nan, infos_nan = correct_positional(all_nan, thresholds=TH)
    assert len(fixed_nan) == 0 and len(infos_nan) == 1

    empty_df = df.iloc[0:0].copy()
    fixed_empty, infos_empty = correct_positional(empty_df, thresholds=TH)
    assert len(fixed_empty) == 0 and infos_empty == []


def test_constant_plate_no_kruskal_nan():
    df = all_wells(PlateFormat.from_size(96))
    df["plate_id"] = "const"
    df["value"] = 1.0
    rep = validate(df, thresholds=TH).plates[0]
    rc = rep.get("row_col_effect")
    il = rep.get("interleave")
    assert rc.status == "pass" and il.status == "pass"
    assert il.p_value == 1.0


def test_optimiser_rejects_out_of_bounds_fixed_and_exclude():
    counts = parse_counts("A:10,B:10,NEG:6,POS:6")
    with pytest.raises(ValueError, match="outside"):
        optimise_layout(counts, size=96, exclude=["A13"], iterations=10)
    with pytest.raises(ValueError, match="outside"):
        optimise_layout(counts, size=96, fixed={"A13": "A"}, iterations=10)


def test_heatmap_diverging_all_nan_does_not_crash():
    from platelint.plots import heatmap
    fmt = PlateFormat.from_size(96)
    d = pd.DataFrame({"row": [0], "col": [0], "resid": [np.nan]})
    fig, ax = plt.subplots()
    heatmap(ax, d, "resid", fmt, "All NaN", diverging=True)
    plt.close(fig)


def test_layout_reuse_accounts_for_well_coordinates():
    p1 = pd.DataFrame({"plate_id": ["p1", "p1"], "row": [0, 0], "col": [0, 1], "value": [1.0, 2.0], "condition": ["A", "B"]})
    p2 = pd.DataFrame({"plate_id": ["p2", "p2"], "row": [0, 0], "col": [1, 2], "value": [1.0, 2.0], "condition": ["A", "B"]})
    exp = validate(pd.concat([p1, p2], ignore_index=True), size=96, thresholds=TH)
    lr = {r.name: r for r in exp.experiment_results}["layout_reuse"]
    assert lr.status == "pass"


def _hit_plate(seed, patch=0.0):
    """Unlabelled 384-well plate with 5% strong hits scattered at random and, optionally, a real 5x5 patch."""
    rng = np.random.default_rng(seed)
    rows, cols = np.divmod(np.arange(384), 24)
    value = 1000 * np.exp(rng.normal(0, 0.05, 384))
    value[rng.choice(384, 19, replace=False)] *= 0.3
    value[(abs(rows - 7) <= 2) & (abs(cols - 12) <= 2)] *= 1 + patch
    return pd.DataFrame({"plate_id": "p", "row": rows, "col": cols, "value": value})


def _hot_spot(df):
    return validate(df, size=384, thresholds=Thresholds(n_perm=199)).plates[0].get("hot_spot")


def test_scattered_hits_are_not_a_hot_spot():
    # A Gaussian null flagged 81% of position-shuffled plates of the real Kc167 screen.
    assert sum(_hot_spot(_hit_plate(s)).status != "pass" for s in range(20)) <= 2


def test_real_patch_is_found_among_scattered_hits():
    found = [_hot_spot(_hit_plate(s, patch=0.15)) for s in range(10)]  # three noise SDs
    assert sum(r.status != "pass" for r in found) >= 9


def test_wells_without_a_plate_id_are_refused(tmp_path):
    a, b = (simulate_plate(seed=s) for s in (1, 2))
    df = pd.concat([a.assign(plate_id="P1"), b.assign(plate_id=None)], ignore_index=True)
    path = tmp_path / "half.csv"
    df[["plate_id", "well", "value"]].to_csv(path, index=False)
    for text in (None, " "):
        with pytest.raises(ValueError, match="96 of 192 wells have no plate_id"):
            validate(df.fillna({"plate_id": text}) if text else df, thresholds=TH)
    with pytest.raises(ValueError, match="have no plate_id"):
        validate(read_tidy(path), thresholds=TH)
