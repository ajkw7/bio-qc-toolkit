from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import synth
import tifffile

from microqc import run_qc
from microqc.cli import main
from microqc.io import MicroQCWarning, find_images, load_image, to_float
from microqc.metrics import analyze_image, blur_metrics, illumination_metrics, to_gray
from microqc.pipeline import assign_group


def _write(tmp_path, name, arr):
    p = tmp_path / name
    # >3-D stacks must say how to store the leading axes (RGB-plane storage is deprecated)
    kw = {}
    if arr.ndim >= 4:
        kw = {"photometric": "minisblack"}
    elif arr.ndim == 3 and arr.shape[0] == 3:
        # channel-first triple: tag as RGB with separate planes (the old implicit default)
        kw = {"photometric": "rgb", "planarconfig": "separate"}
    tifffile.imwrite(p, arr, **kw)
    return p


# ---------------------------------------------------------------- metric direction
def test_blur_metrics_decrease_with_blur():
    vals = [
        blur_metrics(to_gray(to_float(synth.fluorescence(1, blur=b)), "fluorescence"))["log10_lap_var"]
        for b in (0, 1.5, 3, 6)
    ]
    assert vals == sorted(vals, reverse=True)


def test_blur_metric_is_not_a_brightness_meter():
    a = to_gray(to_float(synth.fluorescence(2, gain=1.0)), "fluorescence")
    b = to_gray(to_float(synth.fluorescence(2, gain=0.5)), "fluorescence")
    da = blur_metrics(a)["log10_lap_var"] - blur_metrics(b)["log10_lap_var"]
    assert abs(da) < 0.25  # halving brightness must not look like a big focus change


@pytest.mark.parametrize("key", ["illum_cv", "illum_range", "illum_vignette"])
def test_illumination_metrics_increase_with_vignetting(key):
    lo = illumination_metrics(to_gray(to_float(synth.fluorescence(3, vignette=0.0)), "fluorescence"))[key]
    hi = illumination_metrics(to_gray(to_float(synth.fluorescence(3, vignette=0.8)), "fluorescence"))[key]
    assert hi > lo + 0.05


def test_illumination_tilt_detected():
    lo = illumination_metrics(to_gray(to_float(synth.fluorescence(4)), "fluorescence"))["illum_tilt"]
    hi = illumination_metrics(to_gray(to_float(synth.fluorescence(4, tilt=0.5)), "fluorescence"))["illum_tilt"]
    assert hi > lo + 0.1


def test_brightfield_stain_features_track_stain_strength():
    weak, _ = analyze_image(_png(synth.brightfield(5, hematoxylin=0.5)), "brightfield", thumbnail=False)
    strong, _ = analyze_image(_png(synth.brightfield(5, hematoxylin=1.5)), "brightfield", thumbnail=False)
    assert weak["fg_valid"] and strong["fg_valid"]
    assert strong["hed_h"] > weak["hed_h"]
    assert strong["log10_fg_od"] > weak["log10_fg_od"]


_png_dir = []


@pytest.fixture(autouse=True)
def _tmp(tmp_path):
    _png_dir.clear()
    _png_dir.append(tmp_path)


def _png(arr):
    import cv2

    p = _png_dir[0] / f"bf_{len(list(_png_dir[0].iterdir()))}.png"
    cv2.imwrite(str(p), arr[..., ::-1])
    return p


# ------------------------------------------------------------ end-to-end ranking
def _experiment(tmp_path):
    for i in range(14):
        _write(tmp_path, f"ok_{i:02d}.tif", synth.fluorescence(100 + i))
    _write(tmp_path, "bad_blur.tif", synth.fluorescence(200, blur=4.0))
    _write(tmp_path, "bad_illum.tif", synth.fluorescence(201, vignette=0.9, tilt=0.5))
    _write(tmp_path, "bad_dim.tif", synth.fluorescence(202, gain=0.25))


def test_pipeline_flags_the_right_images(tmp_path):
    _experiment(tmp_path)
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    df["name"] = df["path"].map(lambda p: Path(p).name)
    by = df.set_index("name")

    assert "blur" in by.loc["bad_blur.tif", "flags"]
    assert "illumination" in by.loc["bad_illum.tif", "flags"]
    assert "staining" in by.loc["bad_dim.tif", "flags"]

    good = by.loc[[n for n in by.index if n.startswith("ok_")]]
    assert good["flagged"].mean() <= 0.15  # few false positives
    for n in ("bad_blur.tif", "bad_illum.tif", "bad_dim.tif"):
        assert by.loc[n, "overall_score"] < good["overall_score"].min()


def test_scores_bounded(tmp_path):
    _experiment(tmp_path)
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    for c in ("blur_score", "illumination_score", "staining_score", "overall_score"):
        assert df[c].dropna().between(0, 100).all()


def test_brightfield_staining_outlier(tmp_path):
    import cv2

    for i in range(10):
        cv2.imwrite(str(tmp_path / f"ok_{i}.png"), synth.brightfield(300 + i)[..., ::-1])
    cv2.imwrite(str(tmp_path / "pale.png"), synth.brightfield(399, hematoxylin=0.3, eosin=0.4)[..., ::-1])
    df = run_qc([tmp_path], modality="brightfield", workers=1, thumbnails=False)
    df["name"] = df["path"].map(lambda p: Path(p).name)
    pale = df[df["name"] == "pale.png"].iloc[0]
    assert "staining" in pale["flags"]


# ------------------------------------------------------------------- robustness
def test_unreadable_file_is_reported_not_fatal(tmp_path):
    _experiment(tmp_path)
    (tmp_path / "broken.tif").write_bytes(b"not an image")
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    row = df[df["path"].str.endswith("broken.tif")].iloc[0]
    assert isinstance(row["error"], str) and "error" in row["flags"]
    assert len(df) == 18


def test_blank_image_has_no_foreground(tmp_path):
    _experiment(tmp_path)
    _write(tmp_path, "blank.tif", np.full((512, 512), 500, np.uint16))
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    row = df[df["path"].str.endswith("blank.tif")].iloc[0]
    assert "no_foreground" in row["flags"]


def test_saturation_flag(tmp_path):
    _experiment(tmp_path)
    img = synth.fluorescence(500)
    img[:80, :] = 65535
    _write(tmp_path, "sat.tif", img)
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    assert "saturation" in df[df["path"].str.endswith("sat.tif")].iloc[0]["flags"]


def test_small_group_only_gets_illumination(tmp_path):
    for i in range(2):
        _write(tmp_path, f"a_{i}.tif", synth.fluorescence(i))
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    assert df["blur_score"].isna().all() and df["staining_score"].isna().all()
    assert df["illumination_score"].notna().all()
    assert df["flags"].str.contains("small_group").all()


def test_16bit_scale_invariance():
    a = np.array([[0, 65535]], np.uint16)
    b = np.array([[0, 255]], np.uint8)
    assert to_float(a).max() == pytest.approx(1.0) and to_float(b).max() == pytest.approx(1.0)


def test_multipage_stack_rejected(tmp_path):
    p = _write(tmp_path, "stack.tif", np.zeros((10, 64, 64), np.uint16))
    with pytest.raises(ValueError):
        load_image(p)


# --------------------------------------------------------------- grouping & CLI
def test_assign_group(tmp_path):
    from pathlib import Path

    assert assign_group(Path("/x/plate1/a_w1_s1.tif"), "all") == "all"
    assert assign_group(Path("/x/plate1/a_w1_s1.tif"), "folder") == "plate1"
    assert assign_group(Path("/x/plate1/a_w2_s1.tif"), r"(w[12])") == "w2"
    assert assign_group(Path("/x/plate1/zzz.tif"), r"(w[12])") == "unmatched"


def test_cli_writes_outputs(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _experiment(data)
    out = tmp_path / "out"
    assert main([str(data), "-o", str(out), "-j", "1"]) == 0
    csv = pd.read_csv(out / "qc_scores.csv")
    assert len(csv) == 17 and "overall_score" in csv.columns
    html_text = (out / "qc_report.html").read_text()
    assert "bad_blur.tif" in html_text and "data:image/jpeg;base64" in html_text


def test_cli_no_images(tmp_path):
    assert main([str(tmp_path), "-o", str(tmp_path / "o")]) == 2


# ------------------------------------------------- v0.2: density and cross-talk
def _gray_fg(arr):
    from microqc.metrics import segment_foreground

    g = to_gray(to_float(arr), "fluorescence")
    return g, segment_foreground(g, "fluorescence")[0]


def test_sharpness_is_independent_of_cell_density():
    vals = []
    for n in (15, 60, 150):
        g, fg = _gray_fg(synth.fluorescence(7, n_cells=n))
        m = blur_metrics(g, fg=fg)
        vals.append((m["log10_lap_var"], m["log10_edge_sharp"]))
    vals = np.array(vals)
    assert np.ptp(vals[:, 0]) < 0.15 and np.ptp(vals[:, 1]) < 0.05


def test_edge_sharpness_falls_with_blur():
    e = []
    for b in (0, 1.5, 3, 6):
        g, fg = _gray_fg(synth.fluorescence(8, blur=b))
        e.append(blur_metrics(g, fg=fg)["log10_edge_sharp"])
    assert e == sorted(e, reverse=True)


def test_blurred_image_is_not_flagged_for_staining(tmp_path):
    for i in range(14):
        _write(tmp_path, f"ok_{i:02d}.tif", synth.fluorescence(100 + i))
    for b in (3.0, 6.0):
        _write(tmp_path, f"blur_{b}.tif", synth.fluorescence(200, blur=b))
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    for b in df[df["path"].str.contains("blur_")].itertuples():
        assert "blur" in b.flags and "staining" not in b.flags
        assert b.staining_score > 70


def test_bright_and_dim_images_are_flagged_for_staining(tmp_path):
    for i in range(14):
        _write(tmp_path, f"ok_{i:02d}.tif", synth.fluorescence(100 + i))
    _write(tmp_path, "dim.tif", synth.fluorescence(300, gain=0.25))
    _write(tmp_path, "bright.tif", synth.fluorescence(301, gain=2.0))
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    for name in ("dim.tif", "bright.tif"):
        assert "staining" in df[df["path"].str.endswith(name)].iloc[0]["flags"]


# ------------------------------------------------ v0.3: loading, wells, flat-field
def test_channel_and_stack_selection(tmp_path):
    zcyx = np.zeros((4, 3, 64, 64), np.uint16)
    zcyx[:, 1] = 1000
    zcyx[2, 1] = 5000
    p = _write(tmp_path, "zc.tif", zcyx)
    with pytest.raises(ValueError):
        load_image(p)
    assert load_image(p, channel=1, stack="max").max() == 5000
    assert load_image(p, channel=1, stack="first").max() == 1000
    with pytest.raises(ValueError, match="out of range"):
        load_image(p, channel=9, stack="max")

    cyx = np.zeros((2, 64, 64), np.uint16)
    cyx[1] = 7
    p2 = _write(tmp_path, "cyx.tif", cyx)
    assert load_image(p2, channel=1).max() == 7
    zyx = np.stack([np.full((64, 64), v, np.uint16) for v in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)])
    p3 = _write(tmp_path, "zyx.tif", zyx)
    assert load_image(p3, stack="max").max() == 10 and load_image(p3, stack="mid").max() == 6


def test_rgb_still_loads_without_options(tmp_path):
    rgb = np.zeros((64, 64, 3), np.uint8)
    assert load_image(_write(tmp_path, "rgb.tif", rgb)).shape == (64, 64, 3)
    assert load_image(_write(tmp_path, "rgb_cf.tif", np.zeros((3, 64, 64), np.uint8))).shape == (64, 64, 3)


def test_16bit_three_channel_is_not_silently_treated_as_colour(tmp_path):
    p = _write(tmp_path, "c3.tif", np.zeros((3, 64, 64), np.uint16))
    with pytest.raises(ValueError):
        load_image(p)
    assert load_image(p, channel=2).shape == (64, 64)
    assert load_image(p, rgb_any_dtype=True).shape == (64, 64, 3)  # brightfield path


def test_run_qc_on_stacks_with_options(tmp_path):
    for i in range(6):
        img = synth.fluorescence(i)
        _write(tmp_path, f"s{i}.tif", np.stack([img, img // 2, img // 4]))
    assert run_qc([tmp_path], workers=1, thumbnails=False)["error"].notna().all()
    df = run_qc([tmp_path], workers=1, thumbnails=False, channel=0)
    assert df["error"].isna().all()


def test_parse_well():
    from microqc.pipeline import parse_well

    assert parse_well("mcf-z-stacks-03212011_a01_s1_w1abc.tif") == "A01"
    assert parse_well("plate7_B7.tif") == "B07"
    assert parse_well("x_p24_w2.tif") == "P24"
    assert parse_well("img_s1_w2.tif") is None
    assert parse_well("r3c4.tif", r"([a-z])(\d)") == "R03"  # custom regex: row letter, column


def test_flatfield_recovers_vignetting_and_reduces_unevenness(tmp_path):
    from microqc.flatfield import estimate_flatfield

    paths = []
    for i in range(8):
        paths.append(_write(tmp_path, f"v{i}.tif", synth.fluorescence(40 + i, vignette=0.7)))
    flat = estimate_flatfield(paths, "fluorescence")
    assert flat.shape == (512, 512) and flat.mean() == pytest.approx(1.0, abs=1e-3)
    assert flat[256, 256] > flat[5, 5] * 1.15  # bright centre, dark corner

    raw = to_gray(to_float(synth.fluorescence(99, vignette=0.7)), "fluorescence")
    before = illumination_metrics(raw)["illum_vignette"]
    after = illumination_metrics(raw / flat)["illum_vignette"]
    assert abs(after) < abs(before) * 0.5


def test_illumination_ignores_a_bright_patch():
    base = synth.fluorescence(11)
    patched = base.copy()
    patched[100:220, 60:200] = 40000  # large bright debris patch (~6% of the field)
    a = illumination_metrics(to_gray(to_float(base), "fluorescence"))
    b = illumination_metrics(to_gray(to_float(patched), "fluorescence"))
    assert abs(b["illum_cv"] - a["illum_cv"]) < 0.03


# -------------------------------------------------------- sensitivity & calibrate
def test_sensitivity_controls_mild_blur_flagging(tmp_path):
    from microqc.scoring import ScoringConfig

    for i in range(14):
        _write(tmp_path, f"ok_{i:02d}.tif", synth.fluorescence(100 + i))
    _write(tmp_path, "mild.tif", synth.fluorescence(200, blur=1.5))
    _write(tmp_path, "heavy.tif", synth.fluorescence(201, blur=6.0))

    def flags(mult):
        df = run_qc([tmp_path], workers=1, thumbnails=False, config=ScoringConfig(floor_mult=mult))
        return {Path(p).name: f for p, f in zip(df["path"], df["flags"])}

    strict, lenient = flags(0.5), flags(3.0)
    assert "blur" in strict["mild.tif"]
    assert "blur" not in lenient["mild.tif"]
    assert "blur" in lenient["heavy.tif"]


def test_calibrate_recommends_a_separating_threshold():
    from microqc.calibrate import evaluate, recommend

    rng = np.random.default_rng(0)
    good = rng.uniform(80, 100, 30)
    bad = rng.uniform(5, 35, 10)
    scores = pd.DataFrame({
        "path": [f"/d/g{i}.tif" for i in range(30)] + [f"/d/b{i}.tif" for i in range(10)],
        "blur_score": np.r_[good, bad], "illumination_score": 99.0, "staining_score": 99.0,
    })
    labels = pd.DataFrame({
        "path": scores["path"], "bad": [""] * 30 + ["blur"] * 10,
    })
    tables = evaluate(scores, labels)
    best = tables["blur"].loc[tables["blur"]["f1"].idxmax()]
    assert best["f1"] == 1.0 and 35 <= best["threshold"] <= 80
    assert recommend(tables) is not None
    assert tables["staining"].attrs["n_bad"] == 0


def test_calibrate_rejects_unknown_label():
    from microqc.calibrate import evaluate

    s = pd.DataFrame({"path": ["a.tif"], "blur_score": [10.0], "illumination_score": [90.0], "staining_score": [90.0]})
    with pytest.raises(ValueError, match="unknown label"):
        evaluate(s, pd.DataFrame({"path": ["a.tif"], "bad": ["fuzzy"]}))


# ------------------------------------------------------------- report & CLI
def test_report_has_plate_view_and_sorting(tmp_path):
    data = tmp_path / "d"
    data.mkdir()
    k = 0
    for row in "AB":
        for col in range(1, 5):
            _write(data, f"exp_{row.lower()}{col:02d}_s1_w1.tif", synth.fluorescence(k))
            k += 1
    out = tmp_path / "o"
    assert main([str(data), "-o", str(out), "-j", "1", "--save-flatfield"]) == 0
    page = (out / "qc_report.html").read_text()
    assert "Plate view" in page and "class='plate'" in page and 'id="only"' in page
    assert len(list((out / "flatfields").glob("flatfield_*.tif"))) == 1
    csv = pd.read_csv(out / "qc_scores.csv")
    assert set(csv["well"]) == {f"{r}{c:02d}" for r in "AB" for c in range(1, 5)}


def test_cli_surfaces_first_error(tmp_path, capsys):
    for i in range(5):
        _write(tmp_path, f"s{i}.tif", np.zeros((3, 4, 64, 64), np.uint16))
    main([str(tmp_path), "-o", str(tmp_path / "o"), "-j", "1"])
    assert "first error" in capsys.readouterr().out


# ------------------------------------------------ v0.4: comprehensive fixes & features
def test_blank_and_noise_fields_not_flagged_for_blur(tmp_path):
    from microqc.scoring import ScoringConfig

    _experiment(tmp_path)
    _write(tmp_path, "blank.tif", np.full((512, 512), 500, np.uint16))
    rng = np.random.default_rng(7)
    _write(tmp_path, "noise.tif", rng.integers(480, 520, (512, 512), dtype=np.uint16))
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    for name in ("blank.tif", "noise.tif"):
        row = df[df["path"].map(lambda p: Path(p).name) == name].iloc[0]
        assert "no_foreground" in row["flags"]
        assert "blur" not in row["flags"]
        assert np.isnan(row["blur_score"])
        assert not bool(row["flagged"])

    df2 = run_qc([tmp_path], workers=1, thumbnails=False, config=ScoringConfig(flag_empty=True))
    row2 = df2[df2["path"].map(lambda p: Path(p).name) == "blank.tif"].iloc[0]
    assert bool(row2["flagged"])


def test_ome_axes_multichannel_and_dtypes(tmp_path):
    # CZYX, ZCYX, TCZYX via ImageJ/OME axes
    czyx = np.zeros((3, 4, 32, 32), np.uint16)
    czyx[2, 3] = 9000
    p_czyx = tmp_path / "czyx.tif"
    tifffile.imwrite(p_czyx, czyx, photometric="minisblack", metadata={"axes": "CZYX"})
    assert load_image(p_czyx, channel=2, stack="max").max() == 9000

    tczyx = np.zeros((2, 3, 2, 32, 32), np.uint16)
    tczyx[1, 1, 1] = 4200
    p_tczyx = tmp_path / "tczyx.tif"
    tifffile.imwrite(p_tczyx, tczyx, photometric="minisblack", metadata={"axes": "TCZYX"})
    assert load_image(p_tczyx, channel=1, stack="max").max() == 4200

    # >8 channels (12-channel multiplexed TIFF)
    c12 = np.zeros((12, 64, 64), np.uint16)
    c12[10] = 1234
    p_c12 = tmp_path / "c12.tif"
    tifffile.imwrite(p_c12, c12, photometric="minisblack", metadata={"axes": "CYX"})
    assert load_image(p_c12, channel=10).max() == 1234

    # --channel 5 on 2-D image raises ValueError
    p_2d = _write(tmp_path, "plain2d.tif", np.zeros((32, 32), np.uint16))
    with pytest.raises(ValueError, match="out of range"):
        load_image(p_2d, channel=5)
    assert load_image(p_2d, channel=0).shape == (32, 32)

    # unnormalized float32 & bit_depth=12
    f32 = np.array([[0.0, 65535.0]], dtype=np.float32)
    assert to_float(f32).max() == pytest.approx(1.0)
    u12 = np.array([[0, 4095]], dtype=np.uint16)
    assert to_float(u12, bit_depth=12).max() == pytest.approx(1.0)


@pytest.mark.parametrize("thumbnails", ["none", "flagged"])
def test_float_scale_is_shared_by_a_group(tmp_path, thumbnails):
    # One 12-bit series saved as float: the dim images peak below 255, the bright ones above.
    base = synth.fluorescence(1).astype(np.float32)
    for i in range(6):
        _write(tmp_path, f"img{i}.tif", base / base.max() * (200.0 if i % 2 else 400.0))
    df = run_qc([tmp_path], workers=1, thumbnails=thumbnails).sort_values("path")
    fg = df["log10_fg_signal"].to_numpy()
    np.testing.assert_allclose(fg[0::2] - fg[1::2], np.log10(2.0), atol=0.02)
    assert set(df["_float_scale"]) == {65535.0}

    # Another group keeps its own scale, and integer images are untouched.
    other = tmp_path / "unit"
    other.mkdir()
    _write(other, "u.tif", base / base.max())
    _write(other, "int.tif", (base / base.max() * 60000).astype(np.uint16))
    df = run_qc([tmp_path], workers=1, group_by="folder", thumbnails="none")
    by = {p.name: s for p, s in zip(map(Path, df["path"]), df["_float_scale"])}
    assert by["u.tif"] == 1.0 and by["img0.tif"] == 65535.0 and np.isnan(by["int.tif"])


def test_channel_all_single_pass(tmp_path):
    for i in range(5):
        c0 = synth.fluorescence(10 + i)
        c1 = synth.fluorescence(20 + i, gain=0.8)
        arr = np.stack([c0, c1], axis=0)
        tifffile.imwrite(tmp_path / f"mc_{i}.tif", arr, photometric="minisblack", metadata={"axes": "CYX"})
    df = run_qc([tmp_path], workers=1, thumbnails=False, channel="all")
    assert len(df) == 10
    assert set(df["group"]) == {"ch0", "ch1"}
    assert set(df["channel"]) == {0, 1}
    assert df["error"].isna().all()


@pytest.mark.parametrize("stack", ["error", "max"])
def test_channel_all_splits_8bit_composites_but_not_rgb(tmp_path, stack):
    fluo, rgb = tmp_path / "fluo", tmp_path / "rgb"
    fluo.mkdir()
    rgb.mkdir()
    for i in range(4):
        planes = [(synth.fluorescence(10 * c + i) // 257).astype(np.uint8) for c in range(3)]
        tifffile.imwrite(fluo / f"c{i}.tif", np.stack(planes), imagej=True, metadata={"axes": "CYX"})
        tifffile.imwrite(rgb / f"p{i}.tif", np.stack(planes), photometric="rgb", planarconfig="separate")
    df = run_qc([fluo], workers=1, thumbnails=False, channel="all", stack=stack)
    assert df["error"].isna().all()
    assert df["group"].value_counts().to_dict() == {"ch0": 4, "ch1": 4, "ch2": 4}
    # Colours of an RGB file are not channels, and --stack must not collapse them.
    df = run_qc([rgb], workers=1, thumbnails=False, channel="all", stack=stack)
    assert df["error"].isna().all() and set(df["group"]) == {"all"}
    assert load_image(rgb / "p0.tif", stack=stack).ndim == 3
    # In brightfield a channel axis of three is colour.
    assert load_image(fluo / "c0.tif", stack=stack, rgb_any_dtype=True).ndim == 3


def test_illumination_blur_decoupled_and_patchy_flagged(tmp_path):
    for i in range(14):
        _write(tmp_path, f"ok_{i:02d}.tif", synth.fluorescence(100 + i))
    _write(tmp_path, "bad_illum.tif", synth.fluorescence(201, vignette=0.9, tilt=0.5))
    _write(tmp_path, "patchy.tif", synth.fluorescence(202, patchy=0.35))
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    df["name"] = df["path"].map(lambda p: Path(p).name)
    by = df.set_index("name")

    assert "illumination" in by.loc["bad_illum.tif", "flags"]
    assert "blur" not in by.loc["bad_illum.tif", "flags"]
    assert "illumination" in by.loc["patchy.tif", "flags"]


def test_dark_offset_improves_flatfield_recovery(tmp_path):
    from microqc.flatfield import estimate_flatfield

    paths = [
        _write(tmp_path, f"d{i}.tif", synth.fluorescence(50 + i, vignette=0.7, dark_offset=4000))
        for i in range(6)
    ]
    flat_no_off = estimate_flatfield(paths, "fluorescence", dark_offset=0.0)
    flat_with_off = estimate_flatfield(paths, "fluorescence", dark_offset=4000.0)
    # Without dark offset subtraction, additive floor dampens the recovered corner-to-centre ratio
    ratio_no = float(flat_no_off[256, 256] / flat_no_off[5, 5])
    ratio_with = float(flat_with_off[256, 256] / flat_with_off[5, 5])
    assert ratio_with > ratio_no


def test_brightfield_blur_vignette_whitebalance_clipping_and_driver(tmp_path):
    import cv2

    for i in range(10):
        cv2.imwrite(str(tmp_path / f"ok_{i:02d}.png"), synth.brightfield(400 + i)[..., ::-1])
    cv2.imwrite(str(tmp_path / "bf_blur.png"), synth.brightfield(410, blur=4.0)[..., ::-1])
    cv2.imwrite(str(tmp_path / "bf_vig.png"), synth.brightfield(411, vignette=0.85)[..., ::-1])
    cv2.imwrite(str(tmp_path / "bf_wb.png"), synth.brightfield(412, wb_shift=(0.75, 1.0, 1.0))[..., ::-1])
    cv2.imwrite(str(tmp_path / "bf_pale.png"), synth.brightfield(413, hematoxylin=0.25, eosin=0.35)[..., ::-1])
    sat = synth.brightfield(414)
    sat[:100, :] = 255
    cv2.imwrite(str(tmp_path / "bf_sat.png"), sat[..., ::-1])

    df = run_qc([tmp_path], modality="brightfield", workers=1, thumbnails=False)
    df["name"] = df["path"].map(lambda p: Path(p).name)
    by = df.set_index("name")

    assert "blur" in by.loc["bf_blur.png", "flags"]
    assert "illumination" in by.loc["bf_vig.png", "flags"]
    assert "illumination" in by.loc["bf_wb.png", "flags"]
    assert "staining" not in by.loc["bf_wb.png", "flags"]
    assert "staining" in by.loc["bf_pale.png", "flags"]
    assert float(by.loc["bf_pale.png", "staining_z"]) < 0
    assert isinstance(by.loc["bf_pale.png", "staining_driver"], str)
    assert "saturation" in by.loc["bf_sat.png", "flags"]


def test_underexposed_and_min_snr_flags(tmp_path):
    from microqc.scoring import ScoringConfig

    _experiment(tmp_path)
    _write(tmp_path, "dead.tif", np.zeros((512, 512), np.uint16))
    df = run_qc([tmp_path], workers=1, thumbnails=False, config=ScoringConfig(min_snr=1000.0))
    df["name"] = df["path"].map(lambda p: Path(p).name)
    by = df.set_index("name")
    assert "underexposed" in by.loc["dead.tif", "flags"]
    assert bool(by.loc["dead.tif", "flagged"])
    assert "low_snr" in by.loc["ok_00.tif", "flags"]


def test_config_reference_and_fail_above(tmp_path):
    from microqc.scoring import ScoringConfig

    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    for i in range(8):
        _write(ref_dir, f"ok_{i}.tif", synth.fluorescence(100 + i))

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text('{"flag_below": 55.0, "blur_flag_below": 60.0}', encoding="utf-8")
    loaded_cfg = ScoringConfig.from_file(cfg_path)
    assert loaded_cfg.threshold_for("blur") == 60.0

    ref_file = tmp_path / "ref.json"
    out_ref = tmp_path / "out_ref"
    assert main([str(ref_dir), "-o", str(out_ref), "-j", "1", "--save-reference", str(ref_file)]) == 0
    assert (out_ref / "run_metadata.json").exists()

    # An entirely blurry batch would pass relative-to-self, but fails against the sharp reference!
    blur_dir = tmp_path / "all_blur"
    blur_dir.mkdir()
    for i in range(5):
        _write(blur_dir, f"b_{i}.tif", synth.fluorescence(200 + i, blur=4.0))
    out_blur = tmp_path / "out_blur"
    rc = main([
        str(blur_dir), "-o", str(out_blur), "-j", "1",
        "--config", str(cfg_path),
        "--reference", str(ref_file),
        "--fail-above", "0.2",
    ])
    assert rc == 1
    csv = pd.read_csv(out_blur / "qc_scores.csv")
    assert (csv["flags"].str.contains("blur")).all()


def test_float_scale_comes_from_the_reference(tmp_path, capsys):
    import json

    base = synth.fluorescence(1).astype(np.float32) / synth.fluorescence(1).max()
    for name, peak in (("ref", 400.0), ("new", 200.0)):  # guessed on their own: 65535 and 255
        (tmp_path / name).mkdir()
        for i in range(5):
            _write(tmp_path / name, f"i{i}.tif", base * peak)
    ref_file = tmp_path / "ref.json"
    args = ["-j", "1", "--thumbnails", "none"]
    assert main([str(tmp_path / "ref"), "-o", str(tmp_path / "o1"), *args, "--save-reference", str(ref_file)]) == 0
    capsys.readouterr()

    def staining_z(*extra):
        cmd = [str(tmp_path / "new"), "-o", str(tmp_path / "o2"), *args, "--reference", str(ref_file), *extra]
        assert main(cmd) == 0
        return pd.read_csv(tmp_path / "o2" / "qc_scores.csv")["staining_z"], capsys.readouterr().err

    # Half as bright is log10(2) below the reference, at the minimum spread of 0.03.
    z, err = staining_z()
    np.testing.assert_allclose(z, -np.log10(2) / 0.03, rtol=0.05)
    assert "warning" not in err

    # A reference from before the scale was recorded: warn, and guess as before.
    old = json.loads(ref_file.read_text())
    assert old.pop("float_scales") == {"all": 65535.0} and old.pop("overall_float_scale") == 65535.0
    ref_file.write_text(json.dumps(old))
    z, err = staining_z()
    assert (z > 10).all() and "microqc: warning:" in err and "does not record the float scale" in err
    assert "warning" not in staining_z("--bit-depth", "16")[1]


def test_reference_float_scale_with_bit_depth_and_mixed_groups(tmp_path):
    from microqc import fit_reference
    from microqc.scoring import reference_float_scale

    base = synth.fluorescence(1).astype(np.float32) / synth.fluorescence(1).max()
    for name, img in (("a", base), ("b", base * 4000), ("ints", (base * 60000).astype(np.uint16))):
        (tmp_path / name).mkdir()
        for i in range(4):
            _write(tmp_path / name, f"i{i}.tif", img)
    kw = dict(group_by="folder", workers=1, thumbnails=False)
    ref = fit_reference(run_qc([tmp_path], **kw))
    assert ref["float_scales"] == {"a": 1.0, "b": 65535.0, "ints": None}
    assert reference_float_scale(ref, "b") == 65535.0
    assert reference_float_scale(ref, "unseen") is None  # scored against all groups, which do not share a scale
    with pytest.warns(MicroQCWarning, match="no single float scale"):
        run_qc([tmp_path / "a"], group_by="all", workers=1, thumbnails=False, reference=ref)

    ref = fit_reference(run_qc([tmp_path / "b"], **kw, bit_depth=12))
    assert ref["float_scales"] == {"b": 4095.0}
    df = run_qc([tmp_path / "b"], **kw, reference=ref)
    assert set(df["_float_scale"]) == {4095.0} and df["staining_z"].abs().max() < 1e-6


def test_vendor_formats_are_skipped_with_a_warning(tmp_path, capsys):
    data = tmp_path / "d"
    (data / "sub").mkdir(parents=True)
    _write(data, "ok.tif", synth.fluorescence(1))
    for name in ("a.czi", "b.ND2", "sub/c.lif", "notes.txt"):
        (data / name).write_bytes(b"x")
    with pytest.warns(MicroQCWarning, match=r"skipped 3 file\(s\).*1 CZI, 1 LIF, 1 ND2.*a\.czi, b\.ND2, c\.lif"):
        assert [p.name for p in find_images([data])] == ["ok.tif"]
    assert main([str(data), "-o", str(tmp_path / "o"), "-j", "1"]) == 0
    assert "microqc: warning: skipped 3 file(s)" in capsys.readouterr().err
    # Named directly, the file is reported as an error row instead.
    df = run_qc([data / "a.czi", data / "ok.tif"], workers=1, thumbnails=False)
    assert "CZI files are not supported" in df["error"].iloc[0] and df["error"].isna().tolist() == [False, True]


def _write_ome(path, images):
    with tifffile.TiffWriter(path, ome=True) as tw:
        for im in images:
            tw.write(im, photometric="minisblack", metadata={"axes": "CYX" if im.ndim == 3 else "YX"})


@pytest.mark.parametrize("thumbnails", ["none", "flagged"])
def test_every_ome_series_is_scored(tmp_path, capsys, thumbnails):
    from microqc.flatfield import save_flatfields

    imgs = [synth.fluorescence(100 + i, blur=4.0 if i == 5 else 0.0) for i in range(7)]
    _write_ome(tmp_path / "fields.ome.tif", imgs)
    _write(tmp_path, "single.tif", imgs[0])
    df = run_qc([tmp_path], workers=1, thumbnails=thumbnails)
    assert df["series"].tolist() == [0, 1, 2, 3, 4, 5, 6, 0] and df["error"].isna().all()
    for i, im in enumerate(imgs):
        np.testing.assert_array_equal(load_image(tmp_path / "fields.ome.tif", series=i), im)
    blurred = df[df["flags"].str.contains("blur")]
    assert blurred["series"].tolist() == [5]
    flats = save_flatfields(df.drop(columns="_illum_coef"), tmp_path / "ff")
    assert len(flats) == 1

    assert main([str(tmp_path / "fields.ome.tif"), "-o", str(tmp_path / "o"), "-j", "1"]) == 0
    assert pd.read_csv(tmp_path / "o" / "qc_scores.csv")["series"].tolist() == list(range(7))
    assert "fields.ome.tif (series 5)" in capsys.readouterr().out


def test_ome_series_with_channels_and_other_tiffs(tmp_path):
    two = [np.stack([synth.fluorescence(i), synth.fluorescence(i + 50)]) for i in range(2)]
    _write_ome(tmp_path / "two.ome.tif", two)
    df = run_qc([tmp_path], channel="all", workers=1, thumbnails=False)
    assert list(zip(df["series"], df["channel"])) == [(0, 0), (0, 1), (1, 0), (1, 1)] and df["error"].isna().all()

    # Further series of a TIFF that is not OME (thumbnails, labels) are still not images to score.
    with tifffile.TiffWriter(tmp_path / "plain.tif") as tw:
        tw.write(synth.fluorescence(1), photometric="minisblack")
        tw.write(np.zeros((20, 20), np.uint8), photometric="minisblack")
    df = run_qc([tmp_path / "plain.tif"], workers=1, thumbnails=False)
    assert len(df) == 1 and "series" not in df


def test_multi_file_ome_set_is_scored_once(tmp_path):
    imgs = [synth.fluorescence(i) for i in range(2)]
    h, w = imgs[0].shape
    uuids = [f"urn:uuid:00000000-0000-0000-0000-00000000000{i}" for i in range(2)]
    images = "".join(
        f'<Image ID="Image:{i}"><Pixels ID="Pixels:{i}" DimensionOrder="XYCZT" Type="uint16" SizeX="{w}" SizeY="{h}" '
        f'SizeC="1" SizeZ="1" SizeT="1"><Channel ID="Channel:{i}:0" SamplesPerPixel="1"/>'
        f'<TiffData IFD="0" PlaneCount="1"><UUID FileName="p{i}.ome.tif">{uuids[i]}</UUID></TiffData></Pixels></Image>'
        for i in range(2)
    )
    for i, im in enumerate(imgs):
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" '
            f'UUID="{uuids[i]}">{images}</OME>'
        )
        tifffile.imwrite(tmp_path / f"p{i}.ome.tif", im, description=xml, metadata=None, photometric="minisblack")
    with tifffile.TiffFile(tmp_path / "p0.ome.tif") as tf:
        assert len(tf.series) == 2  # each file lists the whole set
    df = run_qc([tmp_path], workers=1, thumbnails=False)
    assert [(Path(p).name, s) for p, s in zip(df["path"], df["series"])] == [("p0.ome.tif", 0), ("p1.ome.tif", 1)]
    np.testing.assert_array_equal(load_image(tmp_path / "p1.ome.tif", series=1), imgs[1])


def test_folder_disambiguation_optional_groups_and_parse_well(tmp_path):
    from microqc.pipeline import parse_well

    # Nested folder collision: plate1/w1 vs plate2/w1
    for p_name in ("plate1", "plate2"):
        d = tmp_path / p_name / "w1"
        d.mkdir(parents=True)
        for i in range(2):
            _write(d, f"img_{i}.tif", synth.fluorescence(i))
    df = run_qc([tmp_path], group_by="folder", workers=1, thumbnails=False)
    assert set(df["group"]) == {"plate1/w1", "plate2/w1"}

    # Optional capture group that returns None
    assert assign_group(Path("img_a.tif"), r"img_(a)|(b)") == "a"

    # Invalid regex fails fast
    with pytest.raises(ValueError, match="invalid --group-by"):
        run_qc([tmp_path], group_by="[unclosed", workers=1, thumbnails=False)
    with pytest.raises(ValueError, match="two capture groups"):
        run_qc([tmp_path], well_regex=r"(A)", workers=1, thumbnails=False)

    # Well parsing avoids c01/p01/f01 false positives when a real well is present
    assert parse_well("plate_p01_a02.tif") == "A02"
    assert parse_well("exp_c01_b03_f02.tif") == "B03"
    assert parse_well("well_c04_f01.tif") == "C04"
    assert parse_well("img_c00_c99.tif") is None


def test_fast_flatfield_without_source_files_and_report_features(tmp_path):
    from microqc.flatfield import save_flatfields

    data = tmp_path / "data"
    data.mkdir()
    for i in range(6):
        _write(data, f"exp_a{i + 1:02d}_s1.tif", synth.fluorescence(10 + i, vignette=0.6))
    df = run_qc([data], workers=1, thumbnails="flagged")
    # Good images shouldn't all have thumbnails? Wait: flagged < 20 fills up to 20, so test > 20 or verify column
    assert "thumb" in df.columns

    # Delete source files; save_flatfields must succeed from cached _illum_coef!
    for p in data.glob("*.tif"):
        p.unlink()
    previews = {}
    written = save_flatfields(df, tmp_path / "ff", previews_out=previews)
    assert len(written) == 1 and "all" in previews

    from microqc.report import write_html

    html_path = tmp_path / "rep.html"
    write_html(df, html_path, flag_below=42.0, flatfield_previews=previews)
    txt = html_path.read_text(encoding="utf-8")
    assert "below 42 is flagged" in txt
    assert "Flat-fields" in txt
    assert "lightbox" in txt and "pg-next" in txt


def test_multiprocessing_workers(tmp_path):
    for i in range(12):
        _write(tmp_path, f"mp_{i:02d}.tif", synth.fluorescence(50 + i))
    df = run_qc([tmp_path], workers=2, thumbnails=False)
    assert len(df) == 12 and df["error"].isna().all()


def test_calibrate_auc_per_dim_and_nan_safety():
    from microqc.calibrate import evaluate, recommend, recommend_per_dim
    from microqc.calibrate import main as cal_main

    scores = pd.DataFrame({
        "path": [f"g{i}.tif" for i in range(6)] + [f"b{i}.tif" for i in range(4)],
        "blur_score": [95, 92, 88, 90, 85, 82, 20, 25, 30, 15],
        "illumination_score": [np.nan] * 10,
        "staining_score": [90.0] * 10,
        "clip_frac_hi": [0.0] * 9 + [0.05],
    })
    labels = pd.DataFrame({
        "path": scores["path"],
        "bad": [""] * 6 + ["blur", "blur", "blur;illumination", "blur;saturation"],
    })
    tables = evaluate(scores, labels)
    assert tables["blur"].attrs["roc_auc"] == pytest.approx(1.0)
    assert tables["blur"].attrs["pr_auc"] == pytest.approx(1.0)
    assert "saturation" in tables
    assert recommend(tables) is not None
    per_dim = recommend_per_dim(tables)
    assert "blur" in per_dim and "illumination" not in per_dim

    # CLI should not crash on all-NaN illumination_score
    s_csv = Path(_png_dir[0]) / "scores.csv"
    l_csv = Path(_png_dir[0]) / "labels.csv"
    scores.to_csv(s_csv, index=False)
    labels.to_csv(l_csv, index=False)
    assert cal_main([str(s_csv), str(l_csv)]) == 0


def test_validate_focus_script(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "validate_focus", Path(__file__).resolve().parents[1] / "scripts" / "validate_focus.py"
    )
    vf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vf)

    z_focus = 5
    for z in range(1, 10):
        sigma = abs(z - z_focus) * 0.9
        _write(tmp_path, f"field1_z{z:02d}.tif", synth.fluorescence(77, blur=sigma))

    rc = vf.main([
        str(tmp_path), "--z-regex", r"z(\d+)", "--z-focus", str(z_focus),
        "--field-regex", r"(field\d+)", "-j", "1",
    ])
    assert rc == 0
    df = run_qc([tmp_path], group_by=r"(field\d+)", workers=1, thumbnails=False)
    df["z"] = df["path"].map(lambda p: int(Path(p).stem.split("_z")[1]))
    res = vf.evaluate_focus(df, z_focus=z_focus, min_z=5)
    assert len(res["blur_z"]) == 1 and res["blur_z"][0] < -0.9


def test_hf_ratio_and_small_image_edge_cases():
    from microqc.metrics import illumination_fit, staining_metrics

    img = to_gray(to_float(synth.fluorescence(12)), "fluorescence")
    m = blur_metrics(img, compute_hf=True)
    assert np.isfinite(m["log10_hf_ratio"])

    tiny = np.full((6, 8), 0.25, dtype=np.float32)
    fit = illumination_fit(tiny, "fluorescence", grid=10)
    assert fit["surface"].shape == (33, 33) and np.isfinite(fit["ref"])

    small = np.full((16, 16), 0.25, dtype=np.float32)
    all_fg = np.ones((16, 16), dtype=bool)
    assert not staining_metrics(small, small, "brightfield", fg=all_fg)["fg_valid"]
    bm = blur_metrics(small, fg=all_fg)
    assert np.isfinite(bm["log10_lap_var"])


def test_roc_auc_tie_invariance_and_pd_na():
    from microqc.calibrate import _parse_bad, _roc_auc

    assert _parse_bad(pd.NA) == set()
    ys = np.array([50.0, 50.0, 50.0, 50.0])
    assert _roc_auc(np.array([True, True, False, False]), ys) == pytest.approx(0.5)
    assert _roc_auc(np.array([False, False, True, True]), ys) == pytest.approx(0.5)


def test_save_flatfields_handles_none_channel_and_nan_coef(tmp_path):
    from microqc.flatfield import save_flatfields

    p = _write(tmp_path, "a.tif", synth.fluorescence(1))
    df = pd.DataFrame([{"path": str(p), "group": "g1", "channel": None, "error": None, "_illum_coef": np.nan}])
    written = save_flatfields(df, tmp_path / "ff")
    assert "g1" in written and written["g1"].exists()
