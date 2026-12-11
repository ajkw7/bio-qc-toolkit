//! Synthetic example data with known, injected problems, so every tool can be
//! exercised (and verified) offline.

use crate::util::*;
use anyhow::Result;
use std::fmt::Write as _;

pub fn write_all(dir: &str) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    expr_demo(dir, "expr", true)?;
    expr_demo(dir, "clean", false)?;
    paired_demo(dir)?;
    dose_demo(dir)?;
    pdb_demo(dir)?;
    std::fs::write(
        format!("{dir}/TRUTH.txt"),
        "Injected problems\n\
         expr: S07 is truly male but metadata says female (sex mismatch)\n\
         expr: S12 (truly liver) and S25 (truly muscle) have their tissue labels swapped in metadata\n\
         expr: S33 expression is a near-copy of S35 (duplicate)\n\
         clean: same design as expr with nothing injected (negative control; expect zero flags)\n\
         paired: tumour samples of subjects 3 and 9 are swapped (use --subject-col subject)\n\
         dose: A_good reliable; B_four_points too few; C_no_lower_plateau and F_extrapolated: IC50 outside range;\n\
               D_flat no effect; E_noisy poor; G_six_points caution\n\
         pdb : 1xyz chain A 45-47 bad region (Rama+RSRZ), A112 severe clash, A201 poor density, ligand A301 poor fit\n\
         pdb : 2abc_nmr (3 models) A5 outlier in all models, A9 in one; toy_h.pdb clash at A10/A30 (A12/A40 is a normal H-bond)\n",
    )?;
    Ok(())
}

fn expr_demo(dir: &str, prefix: &str, inject: bool) -> Result<()> {
    let mut rng = Rng::new(42);
    let n = 40;
    let ng = 3000;
    let samples: Vec<String> = (1..=n).map(|i| format!("S{i:02}")).collect();
    let male = |i: usize| i % 2 == 1; // 1-based sample number
    let liver = |i: usize| i <= 20;
    let lib: Vec<f64> = (0..n).map(|_| (0.2 * rng.norm()).exp()).collect();
    let base: Vec<f64> = (0..ng).map(|_| (5.0 + 1.5 * rng.norm()).exp()).collect();
    let mut cols: Vec<Vec<u64>> = vec![];
    for s in 1..=n {
        let mut c = vec![0u64; ng + 12];
        for g in 0..ng {
            let eff = if (g < 300 && liver(s)) || ((300..600).contains(&g) && !liver(s)) {
                1.5
            } else {
                0.0
            };
            c[g] = (base[g] * lib[s - 1] * (eff + 0.3 * rng.norm()).exp()).round() as u64;
        }
        for k in 0..11 {
            c[ng + k] = if male(s) {
                (300.0 * lib[s - 1] * (0.3 * rng.norm()).exp()).round() as u64
            } else {
                (rng.uni() * 1.5) as u64
            };
        }
        c[ng + 11] = if male(s) {
            (rng.uni() * 2.0) as u64
        } else {
            (2000.0 * lib[s - 1] * (0.3 * rng.norm()).exp()).round() as u64
        };
        cols.push(c);
    }
    if inject {
        cols[32] = cols[34].clone(); // S33 := S35
    }
    let y_names = [
        "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY", "ZFY", "USP9Y", "TXLNGY", "NLGN4Y", "TMSB4Y",
        "EIF2S3Y",
    ];
    let mut out = String::from("gene\t") + &samples.join("\t") + "\n";
    for g in 0..ng + 12 {
        let name = if g < ng {
            format!("GENE{:04}", g + 1)
        } else if g < ng + 11 {
            y_names[g - ng].to_string()
        } else {
            "XIST".to_string()
        };
        out += &name;
        for c in &cols {
            let _ = write!(out, "\t{}", c[g]);
        }
        out += "\n";
    }
    std::fs::write(format!("{dir}/{prefix}_matrix.tsv"), out)?;

    let mut meta = String::from("sample\tsex\ttissue\n");
    for s in 1..=n {
        let mut sex = if male(s) { "male" } else { "female" };
        let mut tissue = if liver(s) { "liver" } else { "muscle" };
        if inject && s == 7 {
            sex = "female";
        }
        if inject && s == 12 {
            tissue = "muscle";
        }
        if inject && s == 25 {
            tissue = "liver";
        }
        let _ = writeln!(meta, "S{s:02}\t{sex}\t{tissue}");
    }
    std::fs::write(format!("{dir}/{prefix}_meta.tsv"), meta)?;
    Ok(())
}

/// 12 subjects x (normal, tumour); subjects 3 and 9 have their tumour samples swapped.
fn paired_demo(dir: &str) -> Result<()> {
    let mut rng = Rng::new(99);
    let (ns, ng) = (12usize, 3000usize);
    let base: Vec<f64> = (0..ng).map(|_| (5.0 + 1.5 * rng.norm()).exp()).collect();
    let subj_eff: Vec<Vec<f64>> = (0..ns)
        .map(|_| {
            (0..ng)
                .map(|g| {
                    if (300..900).contains(&g) {
                        0.8 * rng.norm()
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let y_names = [
        "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY", "ZFY", "USP9Y", "TXLNGY", "NLGN4Y", "TMSB4Y",
        "EIF2S3Y",
    ];
    // sample order: N1..N12, T1..T12 ; expression of tumour of subject i comes from subject src(i)
    let src = |i: usize| {
        if i == 2 {
            8
        } else if i == 8 {
            2
        } else {
            i
        }
    };
    let male = |subject: usize| subject.is_multiple_of(2);
    let mut cols: Vec<Vec<u64>> = vec![];
    let mut names: Vec<String> = vec![];
    let mut meta = String::from("sample\tsubject\tsex\tcondition\n");
    for tumour in [false, true] {
        for i in 0..ns {
            let from = if tumour { src(i) } else { i };
            let lib = (0.2 * rng.norm()).exp();
            let mut c = vec![0u64; ng + 12];
            for g in 0..ng {
                let eff = subj_eff[from][g] + if tumour && g < 300 { 1.5 } else { 0.0 };
                c[g] = (base[g] * lib * (eff + 0.25 * rng.norm()).exp()).round() as u64;
            }
            for k in 0..11 {
                c[ng + k] = if male(from) {
                    (300.0 * lib * (0.3 * rng.norm()).exp()).round() as u64
                } else {
                    (rng.uni() * 1.5) as u64
                };
            }
            c[ng + 11] = if male(from) {
                (rng.uni() * 2.0) as u64
            } else {
                (2000.0 * lib * (0.3 * rng.norm()).exp()).round() as u64
            };
            let name = format!("{}{:02}", if tumour { "T" } else { "N" }, i + 1);
            let _ = writeln!(
                meta,
                "{name}\t{}\t{}\t{}",
                i + 1,
                if male(i) { "male" } else { "female" },
                if tumour { "tumour" } else { "normal" }
            );
            names.push(name);
            cols.push(c);
        }
    }
    let mut out = String::from("gene\t") + &names.join("\t") + "\n";
    for g in 0..ng + 12 {
        let name = if g < ng {
            format!("GENE{:04}", g + 1)
        } else if g < ng + 11 {
            y_names[g - ng].to_string()
        } else {
            "XIST".to_string()
        };
        out += &name;
        for c in &cols {
            let _ = write!(out, "\t{}", c[g]);
        }
        out += "\n";
    }
    std::fs::write(format!("{dir}/paired_matrix.tsv"), out)?;
    std::fs::write(format!("{dir}/paired_meta.tsv"), meta)?;
    Ok(())
}

fn dose_demo(dir: &str) -> Result<()> {
    let mut rng = Rng::new(3);
    let mut out = String::from("drug,dose_uM,viability\n");
    let mut add = |name: &str,
                   concs: Vec<f64>,
                   ic50: f64,
                   hill: f64,
                   top: f64,
                   bot: f64,
                   noise: f64,
                   rng: &mut Rng| {
        for c in concs {
            let v = bot + (top - bot) / (1.0 + (c / ic50).powf(hill)) + noise * rng.norm();
            let _ = writeln!(out, "{name},{c:.6},{:.2}", v * 100.0);
        }
    };
    let ser = |lo: f64, hi: f64, n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| 10f64.powf(lo.log10() + (hi.log10() - lo.log10()) * i as f64 / (n - 1) as f64))
            .collect()
    };
    add(
        "A_good",
        ser(0.001, 10.0, 10),
        0.3,
        1.1,
        1.0,
        0.05,
        0.02,
        &mut rng,
    );
    add(
        "B_four_points",
        ser(0.01, 10.0, 4),
        0.3,
        1.0,
        1.0,
        0.05,
        0.02,
        &mut rng,
    );
    add(
        "C_no_lower_plateau",
        ser(0.001, 1.0, 9),
        20.0,
        1.0,
        1.0,
        0.0,
        0.02,
        &mut rng,
    );
    add(
        "D_flat",
        ser(0.001, 10.0, 9),
        1.0,
        1.0,
        1.0,
        0.97,
        0.02,
        &mut rng,
    );
    add(
        "E_noisy",
        ser(0.001, 10.0, 8),
        0.5,
        1.0,
        1.0,
        0.1,
        0.22,
        &mut rng,
    );
    add(
        "F_extrapolated",
        ser(0.01, 100.0, 9),
        0.0005,
        1.0,
        1.0,
        0.1,
        0.02,
        &mut rng,
    );
    add(
        "G_six_points",
        ser(0.003, 10.0, 6),
        0.2,
        1.2,
        1.0,
        0.05,
        0.03,
        &mut rng,
    );
    std::fs::write(format!("{dir}/dose.csv"), out)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn atom_line_pub(
    serial: usize,
    name: &str,
    res: &str,
    chain: &str,
    seq: i64,
    p: [f64; 3],
    b: f64,
    el: &str,
    het: bool,
) -> String {
    let rec = if het { "HETATM" } else { "ATOM  " };
    let nm = if name.len() < 4 {
        format!(" {name:<3}")
    } else {
        name.to_string()
    };
    format!(
        "{rec}{serial:>5} {nm} {res:>3} {chain}{seq:>4}    {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {el:>2}",
        p[0], p[1], p[2], 1.0, b
    )
}

#[allow(clippy::too_many_arguments)]
fn atom_line(
    serial: usize,
    name: &str,
    res: &str,
    chain: &str,
    seq: i64,
    p: [f64; 3],
    b: f64,
    el: &str,
) -> String {
    atom_line_pub(serial, name, res, chain, seq, p, b, el, false)
}

fn pdb_demo(dir: &str) -> Result<()> {
    // Validation report fixture, modelled on the wwPDB XML schema.
    let mut x = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<wwPDB-validation-information>\n",
    );
    x += "<Entry pdbid=\"1xyz\" PDB-resolution=\"2.4\" PDB-R=\"0.19\" PDB-Rfree=\"0.29\" clashscore=\"14.2\" absolute-percentile-clashscore=\"8.0\" percent-rama-outliers=\"1.9\" percent-rota-outliers=\"4.0\" percent-RSRZ-outliers=\"3.1\"/>\n";
    for i in 40..=50 {
        let (rama, rsrz, rscc) = match i {
            45 => ("OUTLIER", 3.8, 0.62),
            46 => ("OUTLIER", 3.1, 0.71),
            47 => ("Allowed", 2.4, 0.78),
            _ => ("Favored", 0.3, 0.95),
        };
        let _ = writeln!(
            x,
            "<ModelledSubgroup model=\"1\" chain=\"A\" resname=\"ALA\" resnum=\"{i}\" icode=\" \" altcode=\" \" rama=\"{rama}\" rota=\"OUTLIER_NA\" rsrz=\"{rsrz}\" rscc=\"{rscc}\" rsr=\"0.2\"/>"
        );
    }
    x += "<ModelledSubgroup model=\"1\" chain=\"A\" resname=\"LEU\" resnum=\"112\" icode=\" \" altcode=\" \" rama=\"Favored\" rota=\"OUTLIER\" rsrz=\"1.1\" rscc=\"0.9\">\n  <clash cid=\"1\" clashmag=\"1.12\" atom=\"CD1\" dist=\"1.9\"/>\n  <clash cid=\"2\" clashmag=\"0.62\" atom=\"CG\" dist=\"2.2\"/>\n  <angle-outlier atom0=\"N\" atom1=\"CA\" atom2=\"C\" mean=\"111\" obs=\"121\" stdev=\"2.7\" z=\"3.7\" link=\"no\"/>\n</ModelledSubgroup>\n";
    x += "<ModelledSubgroup model=\"1\" chain=\"A\" resname=\"TYR\" resnum=\"201\" icode=\" \" altcode=\" \" rama=\"Favored\" rota=\"Favored\" rsrz=\"2.6\" rscc=\"0.74\"/>\n";
    x += "<ModelledSubgroup model=\"1\" chain=\"B\" resname=\"GLY\" resnum=\"7\" icode=\" \" altcode=\" \" rama=\"Favored\" rota=\"Favored\" rsrz=\"0.1\" rscc=\"0.97\"/>\n";
    x += "<ModelledSubgroup model=\"1\" chain=\"A\" resname=\"LIG\" resnum=\"301\" icode=\" \" altcode=\" \" rscc=\"0.55\" rsr=\"0.36\" rsrz=\"4.1\" mogul_bonds_rmsz=\"2.6\" mogul_angles_rmsz=\"1.1\">\n  <mog-bond-outlier atom0=\"C1\" atom1=\"C2\" mean=\"1.39\" obs=\"1.58\" stdev=\"0.02\" z=\"9.0\" link=\"no\"/>\n</ModelledSubgroup>\n";
    x += "</wwPDB-validation-information>\n";
    std::fs::write(format!("{dir}/1xyz_validation.xml"), x)?;

    // NMR-style report: three models; A5 is an outlier in all of them, A9 in one only.
    let mut n = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<wwPDB-validation-information>\n<Entry pdbid=\"2abc\" clashscore=\"22.0\" absolute-percentile-clashscore=\"35.0\"/>\n",
    );
    for model in 1..=3 {
        for i in 1..=10 {
            let rama = if i == 5 || (i == 9 && model == 2) {
                "OUTLIER"
            } else {
                "Favored"
            };
            let _ = writeln!(
                n,
                "<ModelledSubgroup model=\"{model}\" chain=\"A\" resname=\"ALA\" resnum=\"{i}\" icode=\" \" altcode=\" \" rama=\"{rama}\" rota=\"Favored\"/>"
            );
        }
    }
    n += "</wwPDB-validation-information>\n";
    std::fs::write(format!("{dir}/2abc_nmr_validation.xml"), n)?;

    // Coordinates with hydrogens: a planted H...O clash (A10/A30), a legitimate H-bond (A12/A40), geminal Hs (A14).
    let mut h = String::new();
    for (ser, (name, res, seq, p, el)) in (1..).zip([
        ("N", "SER", 10, [0.0, 0.0, 0.0], "N"),
        ("H", "SER", 10, [1.0, 0.0, 0.0], "H"),
        ("OD1", "ASP", 30, [2.0, 0.0, 0.0], "O"),
        ("N", "LYS", 12, [10.0, 0.0, 0.0], "N"),
        ("H", "LYS", 12, [11.0, 0.0, 0.0], "H"),
        ("OE1", "GLU", 40, [12.9, 0.0, 0.0], "O"),
        ("CB", "ALA", 14, [20.0, 0.0, 0.0], "C"),
        ("HB1", "ALA", 14, [20.5, 0.9, 0.4], "H"),
        ("HB2", "ALA", 14, [20.5, -0.9, 0.4], "H"),
    ]) {
        h += &atom_line(ser, name, res, "A", seq, p, 20.0, el);
        h += "\n";
    }
    h += "END\n";
    std::fs::write(format!("{dir}/toy_h.pdb"), h)?;

    // Tiny coordinate file with one planted clash (CB of res 10 vs CG of res 30, 1.8 A apart).
    let mut p = String::new();
    p += &atom_line(1, "CA", "ALA", "A", 10, [0.0, 0.0, 0.0], 20.0, "C");
    p += "\n";
    p += &atom_line(2, "CB", "ALA", "A", 10, [1.5, 0.0, 0.0], 20.0, "C");
    p += "\n";
    p += &atom_line(3, "CA", "LEU", "A", 30, [5.0, 0.0, 0.0], 22.0, "C");
    p += "\n";
    p += &atom_line(4, "CG", "LEU", "A", 30, [3.3, 0.0, 0.0], 24.0, "C");
    p += "\n";
    for i in 0..12 {
        p += &atom_line(
            5 + i,
            "CA",
            "GLY",
            "A",
            40 + i as i64,
            [10.0 + 3.8 * i as f64, 5.0, 0.0],
            if i == 6 { 150.0 } else { 20.0 },
            "C",
        );
        p += "\n";
    }
    p += "END\n";
    std::fs::write(format!("{dir}/toy.pdb"), p)?;
    Ok(())
}
