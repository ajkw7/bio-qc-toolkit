"""Raw data paths: count tables, CEL/CDF files, ComBat and SVA."""
import gzip
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from repro_checker import AmbiguityLog, ReproError, run_check
from repro_checker.batch import combat_adjust, estimate_sv
from repro_checker.cel import load_cel_expression, median_polish, read_cel, read_probe_map
from repro_checker.supplement import _series_table, looks_like_counts, match_columns, read_table

DATA = Path(__file__).parent / "data"


def _csv(name):
    return pd.read_csv(DATA / f"sva_{name}.csv", index_col=0)


# ---------------------------------------------------------------- batch correction (references made with R's sva)
def test_combat_matches_r():
    m = _csv("m")
    ours = combat_adjust(_csv("x"), m["batch"], m["case"].to_numpy(float)[:, None])
    np.testing.assert_allclose(ours, _csv("combat"), atol=1e-9)


def test_surrogate_variable_matches_r():
    sv = estimate_sv(_csv("y"), _csv("m")["case"].to_numpy(bool), n_sv=1)
    assert abs(np.corrcoef(sv.iloc[:, 0], _csv("sv")["sv"])[0, 1]) > 1 - 1e-9


# ---------------------------------------------------------------- columns -> samples
def _gse(titles, files=None):
    files = files or {}
    return SimpleNamespace(
        gsms={g: SimpleNamespace(metadata={"title": [t], "supplementary_file_1": files.get(g, ["NONE"])}) for g, t in titles.items()},
        metadata={},
    )


def test_columns_match_by_accession_title_or_file_name():
    gse = _gse({"GSM1": "WT rep1", "GSM2": "WT rep10", "GSM3": "KO rep1"}, {"GSM3": ["ftp://x/GSM3_lane7.txt.gz"]})
    assert match_columns(["GSM1", "x_GSM2.bam"], gse) == {"GSM1": "GSM1", "x_GSM2.bam": "GSM2"}
    assert match_columns(["WT_rep1", "WT.rep10", "lane7"], gse) == {"WT_rep1": "GSM1", "WT.rep10": "GSM2", "lane7": "GSM3"}


def test_ambiguous_columns_are_not_matched():
    gse = _gse({"GSM1": "WT liver", "GSM2": "WT liver", "GSM3": "KO liver"})
    assert match_columns(["WT liver", "liver"], gse) == {}
    assert match_columns(["GSM1_a", "GSM1_b"], gse) == {}  # two columns for one sample


@pytest.mark.parametrize("gz", [False, True])
def test_read_table_layouts(tmp_path, gz):
    def write(name, text):
        p = tmp_path / (name + (".gz" if gz else ""))
        p.write_bytes(gzip.compress(text.encode()) if gz else text.encode())
        return p

    r_style = read_table(write("r.txt", "s1\ts2\ng1\t1\t2\ng2\t3\t4\n"))  # header is one field short
    assert list(r_style.columns) == ["", "s1", "s2"] and r_style.iloc[1, 2] == "4"
    commented = read_table(write("f.csv", '# program: x\n"id","s1"\n"g1","5"\n'))
    assert list(commented.columns) == ["id", "s1"] and commented.iloc[0, 1] == "5"
    assert len(read_table(write("h.txt", "g1\t7\ng2\t0\n__no_feature\t3\n"))) == 3  # htseq: no header, no row lost


def test_quoted_separators_do_not_shift_columns(tmp_path):
    p = tmp_path / "counts.csv"
    p.write_text(
        '"id","description","GSM1","GSM2"\n"g1","kinase, type 2, ""alpha""",1,2\n"g2","plain",3,4\ng3,3\' 5" probe,5,6\n'
    )
    t = read_table(p)
    assert t["GSM1"].tolist() == ["1", "3", "5"] and t["GSM2"].tolist() == ["2", "4", "6"]
    assert t["description"][0] == 'kinase, type 2, "alpha"'

    p.write_text('"s 1" "s 2"\n"gene one" 1 2\n"g2" 3 4\n')  # R's write.table default: spaces and quotes
    t = read_table(p)
    assert list(t.columns) == ["", "s 1", "s 2"] and t.iloc[0].tolist() == ["gene one", "1", "2"]


def test_a_row_with_too_many_cells_is_rejected(tmp_path):
    p = tmp_path / "counts.csv"
    p.write_text("id,description,GSM1,GSM2\ng1,plain,1,2\ng2,kinase, type 2,3,4\ng3,plain,5,6\n")
    with pytest.raises(ReproError, match="5 cells"):
        read_table(p)


def test_series_table_drops_annotation_and_summary_rows(tmp_path):
    p = tmp_path / "counts.txt"
    p.write_text(
        "gene_id\tgene_name\tLength\tA1\tA2\tB1\tB2\n"
        "E1\tTP53\t900\t10\t20\t30\t400\nE2\tMYC\t800\t1\t2\t3\t4\nE2\tMYC\t800\t1\t2\t3\t4\n__ambiguous\t\t\t9\t9\t9\t9\n"
    )
    log = AmbiguityLog()
    t = _series_table(p, _gse({"GSM1": "A1", "GSM2": "A2", "GSM3": "B1", "GSM4": "B2"}), None, log)
    assert t.is_counts and list(t.values.columns) == ["GSM1", "GSM2", "GSM3", "GSM4"] and list(t.values.index) == ["E1", "E2"]
    assert t.annotation.loc["E1", "Gene Symbol"] == "TP53"
    assert any("Duplicate feature IDs" in e.message for e in log.entries)


def test_looks_like_counts():
    d = pd.DataFrame({"a": [0.0, 500.0], "b": [3.0, 7.0]})
    assert looks_like_counts(d)
    assert not looks_like_counts(d + 0.5) and not looks_like_counts(d, "GSE1_FPKM.txt") and not looks_like_counts(-d)


# ---------------------------------------------------------------- CEL and CDF formats
ROWS, COLS = 4, 6
VALUES = np.arange(ROWS * COLS, dtype=float).reshape(ROWS, COLS) + 50


def _cel_v3(v):
    cells = "\n".join(f"{x}\t{y}\t{v[y, x]}\t1.0\t9" for y in range(ROWS) for x in range(COLS))
    return f"[CEL]\nVersion=3\n\n[HEADER]\nCols={COLS}\nRows={ROWS}\n\n[INTENSITY]\nNumberCells={v.size}\nCellHeader=X\tY\tMEAN\tSTDV\tNPIXELS\n{cells}\n\n[MASKS]\nNumberCells=0\n".encode()


def _cel_v4(v):
    text = lambda s: struct.pack("<i", len(s)) + s  # noqa: E731
    cells = np.zeros(v.size, dtype=[("mean", "<f4"), ("sd", "<f4"), ("n", "<i2")])
    cells["mean"] = v.ravel()
    return struct.pack("<5i", 64, 4, COLS, ROWS, v.size) + text(b"Cols=6\n") + text(b"Percentile") + text(b"") + struct.pack("<iIIi", 2, 0, 0, 0) + cells.tobytes()


def _cel_calvin(v):
    blob = lambda b: struct.pack(">i", len(b)) + b  # noqa: E731
    wide = lambda s: struct.pack(">i", len(s)) + s.encode("utf-16-be")  # noqa: E731
    params = [("affymetrix-cel-cols", COLS), ("affymetrix-cel-rows", ROWS)]
    head = blob(b"affymetrix-calvin-intensity") + blob(b"id") + wide("2020") + wide("en-US") + struct.pack(">i", len(params))
    head += b"".join(wide(k) + blob(struct.pack(">i", n) + b"\0" * 12) + wide("text/x-calvin-integer-32") for k, n in params) + struct.pack(">i", 0)
    group_at = 10 + len(head)
    name = wide("Default Group")
    set_at = group_at + 12 + len(name)
    body = wide("Intensity") + struct.pack(">i", 0) + struct.pack(">I", 1) + wide("Intensity") + struct.pack(">bi", 6, 4) + struct.pack(">I", v.size)
    data_at = set_at + 8 + len(body)
    data = v.astype(">f4").tobytes()
    return (
        struct.pack(">BBiI", 59, 1, 1, group_at) + head + struct.pack(">IIi", 0, set_at, 1) + name
        + struct.pack(">II", data_at, data_at + len(data)) + body + data
    )


@pytest.mark.parametrize("make", [_cel_v3, _cel_v4, _cel_calvin])
@pytest.mark.parametrize("suffix", [".CEL", ".cel.gz"])
def test_cel_formats_agree(tmp_path, make, suffix):
    p = tmp_path / f"GSM1{suffix}"
    raw = make(VALUES)
    p.write_bytes(gzip.compress(raw) if suffix.endswith("gz") else raw)
    cel = read_cel(p)
    assert (cel.nrows, cel.ncols) == (ROWS, COLS)
    np.testing.assert_allclose(cel.intensities, VALUES)


@pytest.mark.parametrize("make", [_cel_v4, _cel_calvin])
def test_truncated_cel_is_an_error(tmp_path, make):
    p = tmp_path / "x.CEL"
    p.write_bytes(make(VALUES)[:-20])
    with pytest.raises(ReproError):
        read_cel(p)


# probeset -> [(x, y, probe base, target base)]: PM/MM pairs, PM on even rows
CELLS = {"p1_at": [(0, 0, "a", "t"), (0, 1, "t", "t"), (1, 0, "c", "g"), (1, 1, "g", "g")], "p2_at": [(2, 2, "g", "c"), (2, 3, "c", "c")]}
PM = {"p1_at": [(0, 0), (1, 0)], "p2_at": [(2, 2)]}


def _cdf_ascii():
    out = [f"[CDF]\nVersion=GC3.0\n\n[Chip]\nRows={ROWS}\nCols={COLS}\n\n[QC1]\nCell1=5\t5\tN\n"]
    for i, (name, cells) in enumerate(CELLS.items(), 1):
        out.append(f"[Unit{i}]\nName=NONE\n\n[Unit{i}_Block1]\nName={name}\nCellHeader=X\tY\tPROBE\tFEAT\tQUAL\tEXPOS\tPOS\tCBASE\tPBASE\tTBASE")
        out += [f"Cell{j}={x}\t{y}\tN\tcontrol\t{name}\t0\t13\t{t}\t{p}\t{t}" for j, (x, y, p, t) in enumerate(cells, 1)]
        out.append("")
    return "\n".join(out).encode()


def _cdf_xda():
    units = []
    for name, cells in CELLS.items():
        block = struct.pack("<iiBBii", len(cells) // 2, len(cells), 2, 1, 0, 0) + name.encode().ljust(64, b"\0")
        block += b"".join(struct.pack("<iHHicc", j // 2, x, y, y * COLS + x, p.encode(), t.encode()) for j, (x, y, p, t) in enumerate(cells))
        units.append(struct.pack("<HBiiiiB", 1, 1, len(cells) // 2, 1, len(cells), len(units) + 1, 2) + block)
    head = struct.pack("<iiHHiii", 67, 1, COLS, ROWS, len(units), 0, 0) + b"\0" * 64 * len(units)
    at = np.cumsum([len(head) + 4 * len(units), *map(len, units)])[:-1]
    return head + struct.pack(f"<{len(units)}i", *at) + b"".join(units)


@pytest.mark.parametrize("make", [_cdf_ascii, _cdf_xda])
def test_cdf_formats_give_perfect_match_probes_only(tmp_path, make):
    p = tmp_path / "chip.cdf"
    p.write_bytes(make())
    assert read_probe_map(p) == PM


def test_wrong_cdf_for_the_array_is_an_error(tmp_path):
    for i in range(2):
        (tmp_path / f"GSM{i}.CEL").write_bytes(_cel_v4(VALUES))
    probes = tmp_path / "probes.csv"
    probes.write_text("probeset_id,x,y\np1,0,99\n")
    with pytest.raises(ReproError, match="wrong CDF"):
        load_cel_expression(tmp_path, probes)


def test_median_polish_stack_equals_one_at_a_time():
    stack = np.random.default_rng(0).normal(8, 1, (7, 5, 6))
    np.testing.assert_allclose(median_polish(stack), [median_polish(m) for m in stack], atol=1e-12)


# ---------------------------------------------------------------- end to end, offline
GENES = 300


def _soft(tmp_path, extra=""):
    lines = ["^SERIES = GSE1", "!Series_title = t", "!Series_geo_accession = GSE1", "^PLATFORM = GPL1", "!Platform_title = p"]
    for i in range(12):
        case = i % 2
        lines += [f"^SAMPLE = GSM{i + 1}", f"!Sample_title = {'KO' if case else 'WT'}_{i // 2 + 1}", f"!Sample_geo_accession = GSM{i + 1}", "!Sample_platform_id = GPL1",
                  f"!Sample_characteristics_ch1 = genotype: {'KO' if case else 'WT'}", f"!Sample_characteristics_ch1 = batch: b{i // 4}"]
    p = tmp_path / "GSE1_family.soft"
    p.write_text("\n".join(lines) + "\n")
    return p


@pytest.fixture
def count_series(tmp_path):
    rng = np.random.default_rng(3)
    case = np.arange(12) % 2
    mean = rng.gamma(2, 200, (GENES, 1)) + 50
    mean = mean * np.where((np.arange(GENES) < 30)[:, None], 1 + 2 * case, 1) * np.exp(rng.normal(0, 0.8, (GENES, 1)) * (np.arange(12) // 4 == 1))
    cols = [f"{'KO' if c else 'WT'}_{i // 2 + 1}" for i, c in enumerate(case)]
    pd.DataFrame(rng.poisson(mean), index=[f"GENE{i}" for i in range(GENES)], columns=cols).to_csv(tmp_path / "counts.csv")
    return {
        "geo": {"accession": "GSE1", "soft_path": str(_soft(tmp_path)), "counts_file": str(tmp_path / "counts.csv"), "source": "counts"},
        "groups": {"column": "genotype", "case": "KO", "control": "WT"},
    }


def test_count_file_to_result(count_series):
    res = run_check({**count_series, "statistics": {"lfc_threshold": 1.0}, "preprocessing": {"batch_correction": "combat", "batch_field": "batch"}}, sensitivity=False, stability=False)
    assert res.dataset.kind == "counts" and res.cfg["preprocessing.count_mode"] == "log2_cpm"
    raw = pd.read_csv(count_series["geo"]["counts_file"], index_col=0)
    np.testing.assert_array_equal(res.dataset.expr.loc[raw.index, "GSM2"], raw["KO_1"])
    hits = {int(h[4:]) for h in res.sig[res.sig].index}
    assert len(hits) >= 25 and max(hits) < 30


@pytest.mark.parametrize("method", ["combat", "sva"])
def test_batch_correction_recovers_hits(count_series, method):
    plain = run_check({**count_series, "preprocessing": {"batch_correction": "none"}}, sensitivity=False, stability=False)
    fixed = run_check({**count_series, "preprocessing": {"batch_correction": method, "batch_field": "batch"}}, sensitivity=False, stability=False)
    true = {f"GENE{i}" for i in range(30)}
    assert len(true & set(fixed.sig[fixed.sig].index)) > len(true & set(plain.sig[plain.sig].index))


def test_confounded_batch_is_refused(count_series):
    with pytest.raises(ReproError, match="confounded"):
        run_check({**count_series, "preprocessing": {"batch_correction": "combat", "batch_field": "genotype"}}, sensitivity=False, stability=False)


def test_regex_group_labels_may_use_lookarounds(count_series):
    count_series["groups"] = {"column": "title", "case": "regex:^KO(?!X)", "control": "regex:^WT"}
    res = run_check(count_series, sensitivity=False, stability=False)
    assert (res.labels == "case").sum() == 6
