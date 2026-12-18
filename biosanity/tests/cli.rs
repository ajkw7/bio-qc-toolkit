use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_biosanity")
}

#[test]
fn cli_fail_on_and_stdout_json() {
    let dir = std::env::temp_dir().join(format!("bs_cli_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let st = Command::new(bin())
        .args(["demo", "--out", dir.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success());

    // expr --fail-on swap should exit 2 on injected demo data
    let st_swap = Command::new(bin())
        .args([
            "expr",
            "--matrix",
            dir.join("expr_matrix.tsv").to_str().unwrap(),
            "--meta",
            dir.join("expr_meta.tsv").to_str().unwrap(),
            "--fail-on",
            "swap",
            "--quiet",
        ])
        .output()
        .unwrap();
    assert_eq!(st_swap.status.code(), Some(2));
    assert!(
        st_swap.stdout.is_empty(),
        "expected empty stdout with --quiet"
    );

    // clean negative control should exit 0 with --fail-on review
    let st_clean = Command::new(bin())
        .args([
            "expr",
            "--matrix",
            dir.join("clean_matrix.tsv").to_str().unwrap(),
            "--meta",
            dir.join("clean_meta.tsv").to_str().unwrap(),
            "--fail-on",
            "review",
            "--quiet",
        ])
        .status()
        .unwrap();
    assert_eq!(st_clean.code(), Some(0));

    // dose --json - should write valid JSON to stdout without banner text
    let out_dose = Command::new(bin())
        .args([
            "dose",
            "--input",
            dir.join("dose.csv").to_str().unwrap(),
            "--group-by",
            "drug",
            "--json",
            "-",
            "--fail-on",
            "unreliable",
        ])
        .output()
        .unwrap();
    assert_eq!(out_dose.status.code(), Some(2));
    let json_text = String::from_utf8(out_dose.stdout).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json_text).expect("stdout must be pure JSON");
    assert!(v.is_array() && !v.as_array().unwrap().is_empty());

    // pdb --fail-on high should exit 2 on 1xyz_validation.xml
    let st_pdb = Command::new(bin())
        .args([
            "pdb",
            "--report",
            dir.join("1xyz_validation.xml").to_str().unwrap(),
            "--fail-on",
            "high",
            "--quiet",
        ])
        .status()
        .unwrap();
    assert_eq!(st_pdb.code(), Some(2));

    let _ = std::fs::remove_dir_all(&dir);
}

/// Runs the binary and returns (exit code, stderr).
fn run_err(args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(bin()).args(args).output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn cli_rejects_malformed_ids_without_panicking() {
    // Non-ASCII ID used to panic on a byte-slice inside a multi-byte char.
    let (code, err) = run_err(&["fetch", "pdb", "éé"]);
    assert_eq!(code, Some(1), "stderr: {err}");
    assert!(err.contains("PDB ID"), "stderr: {err}");
    assert!(!err.contains("panicked"), "stderr: {err}");

    let (code, err) = run_err(&["fetch", "pdb", "../.."]);
    assert_eq!(code, Some(1), "stderr: {err}");

    // Must be rejected before any network request is built.
    for bad in ["GSE1/../x", "GSE", "GSEabc", "GSE12 3"] {
        let (code, err) = run_err(&["fetch", "geo", bad]);
        assert_eq!(code, Some(1), "{bad}: {err}");
        assert!(err.contains("GEO series accession"), "{bad}: {err}");
    }
}

#[test]
fn cli_rejects_invalid_option_values() {
    // clap usage errors exit with code 2.
    for args in [
        &["expr", "--matrix", "m.tsv", "--input-scale", "bogus"][..],
        &["expr", "--matrix", "m.tsv", "--knn-frac", "5"],
        &["expr", "--matrix", "m.tsv", "--dup-r", "0"],
        &["dose", "--input", "d.csv", "--scale", "bogus"],
        &["dose", "--input", "d.csv", "--ci-fatal", "-1"],
        &["calibrate", "--ci-scale", "nan"],
    ] {
        let (code, err) = run_err(args);
        assert_eq!(code, Some(2), "{args:?}: {err}");
    }

    let (code, err) = run_err(&["calibrate", "--n", "1", "--min-pts", "12", "--max-pts", "4"]);
    assert_eq!(code, Some(1), "stderr: {err}");
    assert!(err.contains("--min-pts"), "stderr: {err}");
}

#[test]
fn cli_pdb_fail_on_high_needs_a_report() {
    let dir = std::env::temp_dir().join(format!("bs_cli_pdbgate_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let st = Command::new(bin())
        .args(["demo", "--out", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success());

    // A coords-only run has no residue scores; silently exiting 0 would make the gate a no-op.
    let coords = dir.join("toy.pdb");
    for level in ["high", "medium"] {
        let (code, err) = run_err(&[
            "pdb",
            "--coords",
            coords.to_str().unwrap(),
            "--fail-on",
            level,
            "--quiet",
        ]);
        assert_eq!(code, Some(1), "{level}: {err}");
        assert!(err.contains("--fail-on any"), "{level}: {err}");
    }

    let (code, err) = run_err(&[
        "pdb",
        "--coords",
        coords.to_str().unwrap(),
        "--fail-on",
        "any",
        "--quiet",
    ]);
    assert_eq!(code, Some(2), "stderr: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_errors_when_input_yields_nothing() {
    let dir = std::env::temp_dir().join(format!("bs_cli_empty_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, body: &str| {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p.to_str().unwrap().to_string()
    };

    // A QC tool must not report a clean pass for input it could not read.
    let hdr = write("hdr.csv", "drug,dose,response\n");
    let junk = write("junk.csv", "drug,dose,response\nA,1,x\nA,2,y\n");
    let empty_pdb = write("empty.pdb", "");
    let not_report = write(
        "r.xml",
        "<wwPDB-validation-information><Entry/></wwPDB-validation-information>",
    );
    for (args, needle) in [
        (vec!["dose", "--input", &hdr], "no dose-response curves"),
        (vec!["dose", "--input", &junk], "no dose-response curves"),
        (vec!["pdb", "--coords", &empty_pdb], "ATOM/HETATM"),
        (vec!["pdb", "--report", &not_report], "validation report"),
        (vec!["calibrate", "--n", "0"], "--n"),
    ] {
        let (code, err) = run_err(&args);
        assert_eq!(code, Some(1), "{args:?}: {err}");
        assert!(err.contains(needle), "{args:?}: {err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_survives_closed_stdout() {
    use std::process::Stdio;
    let dir = std::env::temp_dir().join(format!("bs_cli_pipe_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let st = Command::new(bin())
        .args(["demo", "--out", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success());

    // Emulates `biosanity ... | head -0`: the reader goes away before output is written.
    // The run must not panic (exit 101), still write files, and keep the --fail-on exit code.
    let html = dir.join("out.html");
    let mut child = Command::new(bin())
        .args([
            "pdb",
            "--report",
            dir.join("1xyz_validation.xml").to_str().unwrap(),
            "--html",
            html.to_str().unwrap(),
            "--fail-on",
            "high",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains("panicked"), "stderr: {err}");
    assert_eq!(out.status.code(), Some(2), "stderr: {err}");
    assert!(html.exists(), "html report must still be written");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_dose_does_not_hang_on_astronomical_responses() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let dir = std::env::temp_dir().join(format!("bs_cli_hang_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // The fit runs off to ~1e198 asymptotes; the SVD used for standard errors used to spin forever.
    let mut csv = String::from("drug,dose,response\n");
    for i in 0..10 {
        let resp = if i < 5 { 1e200 } else { 1e195 };
        csv.push_str(&format!(
            "A,{:e},{resp:e}\n",
            10f64.powf(-9.0 + i as f64 * 0.5)
        ));
    }
    let input = dir.join("huge.csv");
    std::fs::write(&input, csv).unwrap();

    let mut child = Command::new(bin())
        .args([
            "dose",
            "--input",
            input.to_str().unwrap(),
            "--json",
            "-",
            "--boot",
            "20",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        if start.elapsed() > Duration::from_secs(60) {
            let _ = child.kill();
            panic!("biosanity dose hung on extreme response values");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_expr_errors_instead_of_panicking_on_overflowing_values() {
    let dir = std::env::temp_dir().join(format!("bs_cli_overflow_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Declared log-scale but astronomically large: the PCA Gram matrix overflows to inf/NaN.
    let mut m = String::from("gene\tS0\tS1\tS2\tS3\tS4\tS5\tS6\tS7\n");
    for g in 0..80 {
        let cells: Vec<String> = (0..8)
            .map(|s| {
                let v = [1e150, -1e150, 1e154, 3.0][(g + s) % 4] * (1.0 + (g * s) as f64 / 7.0);
                v.to_string()
            })
            .collect();
        m.push_str(&format!("G{g}\t{}\n", cells.join("\t")));
    }
    let path = dir.join("m.tsv");
    std::fs::write(&path, m).unwrap();
    let (code, err) = run_err(&[
        "expr",
        "--matrix",
        path.to_str().unwrap(),
        "--input-scale",
        "log",
        "--quiet",
    ]);
    assert!(!err.contains("panicked"), "stderr: {err}");
    assert!(code == Some(1) || code == Some(0), "code {code:?}: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}
