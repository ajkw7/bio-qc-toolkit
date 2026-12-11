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
