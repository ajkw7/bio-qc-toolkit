//! Protein structure sanity: flag suspicious residues, regions and ligands from a wwPDB
//! validation report (XML), plus a hydrogen-aware coordinate-only clash / B-factor screen.

use crate::report;
use crate::util::*;
use anyhow::{Result, bail};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub struct Opts {
    pub report: Option<String>,
    pub coords: Option<String>,
    pub min_score: u32,
    pub out: Option<String>,
    pub html: Option<String>,
    pub json: Option<String>,
    pub pymol: Option<String>,
    pub quiet: bool,
}

#[derive(Clone, Debug)]
pub struct ResFlag {
    pub chain: String,
    pub resnum: i64,
    pub icode: String,
    pub resname: String,
    pub score: u32,
    pub reasons: Vec<String>,
    pub ligand: bool,
}

#[derive(Clone, Debug)]
pub struct Region {
    pub chain: String,
    pub from: i64,
    pub to: i64,
    pub n: usize,
    pub score: u32,
    pub summary: String,
}

pub struct ReportData {
    pub entry: Vec<String>,
    pub warnings: Vec<String>,
    pub nres: usize,
    pub nmodels: usize,
    pub flags: Vec<ResFlag>,
    pub regions: Vec<Region>,
    pub chain_bounds: BTreeMap<String, (i64, i64)>,
}

const STANDARD: &[&str] = &[
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE", "SEC", "PYL", "UNK", "A", "C", "G",
    "U", "I", "N", "DA", "DC", "DG", "DT", "DU", "DN",
];

pub fn sev(score: u32) -> &'static str {
    if score >= 5 {
        "HIGH"
    } else if score >= 3 {
        "MEDIUM"
    } else {
        "LOW"
    }
}

fn at<'a>(n: roxmltree::Node<'a, 'a>, k: &str) -> Option<&'a str> {
    n.attribute(k)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty() && *s != "?" && *s != "NotAvailable")
}

fn fnum(n: roxmltree::Node, k: &str) -> Option<f64> {
    at(n, k)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn first_num(n: roxmltree::Node, ks: &[&str]) -> Option<f64> {
    ks.iter().find_map(|k| fnum(n, k))
}

fn score_node(n: roxmltree::Node, ligand: bool) -> (u32, Vec<String>) {
    let mut score = 0u32;
    let mut why: Vec<String> = vec![];
    if at(n, "rama")
        .map(|v| v.eq_ignore_ascii_case("OUTLIER"))
        .unwrap_or(false)
    {
        score += 2;
        why.push("Ramachandran outlier".into());
    }
    if at(n, "rota")
        .map(|v| v.eq_ignore_ascii_case("OUTLIER"))
        .unwrap_or(false)
    {
        score += 1;
        why.push("rotamer outlier".into());
    }
    if let Some(z) = fnum(n, "rsrz") {
        if z > 3.0 {
            score += 3;
            why.push(format!("poor fit to density (RSRZ {z:.1})"));
        } else if z > 2.0 {
            score += 2;
            why.push(format!("fit to density questionable (RSRZ {z:.1})"));
        }
    }
    if let Some(c) = fnum(n, "rscc") {
        if c < 0.7 {
            score += 3;
            why.push(format!("very low real-space correlation (RSCC {c:.2})"));
        } else if c < 0.8 {
            score += 2;
            why.push(format!("low real-space correlation (RSCC {c:.2})"));
        }
    }
    if ligand {
        if let Some(z) = first_num(n, &["mogul_bonds_rmsz", "bonds_rmsz"])
            && z > 2.0
        {
            score += 2;
            why.push(format!(
                "ligand bond lengths deviate from ideal (Mogul RMSZ {z:.1})"
            ));
        }
        if let Some(z) = first_num(n, &["mogul_angles_rmsz", "angles_rmsz"])
            && z > 2.0
        {
            score += 2;
            why.push(format!(
                "ligand bond angles deviate from ideal (Mogul RMSZ {z:.1})"
            ));
        }
        if let Some(z) = first_num(n, &["LLDF", "lldf"]) {
            if z > 3.0 {
                score += 3;
                why.push(format!("very poor local ligand density fit (LLDF {z:.1})"));
            } else if z > 2.0 {
                score += 2;
                why.push(format!("poor local ligand density fit (LLDF {z:.1})"));
            }
        }
    }
    let (mut nclash, mut worst) = (0, 0.0f64);
    let (mut nbond, mut nangle, mut nother, mut nmog_tr) = (0, 0, 0, 0);
    for ch in n.children().filter(|c| c.is_element()) {
        let t = ch.tag_name().name();
        if t == "clash" || t == "symm-clash" {
            let mag = fnum(ch, "clashmag").unwrap_or(0.0);
            if mag >= 0.4 {
                nclash += 1;
                worst = worst.max(mag);
            }
        } else if t.contains("mog-torsion-outlier") || t.contains("mog-ring-outlier") {
            nmog_tr += 1;
        } else if t.contains("bond-outlier") {
            nbond += 1;
        } else if t.contains("angle-outlier") {
            nangle += 1;
        } else if t.contains("chiral") || t.contains("plane") {
            nother += 1;
        }
    }
    if nclash > 0 {
        score += if worst >= 1.0 { 3 } else { 1 } + (nclash.min(3) - 1) as u32;
        why.push(format!(
            "{nclash} serious clash(es), worst overlap {worst:.2} A"
        ));
    }
    if nbond > 0 {
        score += nbond.min(3) as u32;
        why.push(format!("{nbond} bond-length outlier(s)"));
    }
    if nangle > 0 {
        score += nangle.min(3) as u32;
        why.push(format!("{nangle} bond-angle outlier(s)"));
    }
    if nother > 0 {
        score += 2;
        why.push(format!("{nother} chirality/planarity outlier(s)"));
    }
    if nmog_tr > 0 {
        score += nmog_tr.min(2) as u32;
        why.push(format!("{nmog_tr} Mogul torsion/ring outlier(s)"));
    }
    (score, why)
}

pub fn parse_report(text: &str) -> Result<ReportData> {
    let doc = roxmltree::Document::parse_with_options(
        text,
        roxmltree::ParsingOptions {
            allow_dtd: true,
            ..Default::default()
        },
    )?;
    let mut entry_lines = vec![];
    let mut warnings = vec![];
    if let Some(e) = doc.descendants().find(|n| n.has_tag_name("Entry")) {
        let res = fnum(e, "PDB-resolution");
        let (r, rf) = (fnum(e, "PDB-R"), fnum(e, "PDB-Rfree"));
        if let Some(v) = res {
            entry_lines.push(format!("resolution {v:.2} A"));
        }
        if let Some(v) = r {
            entry_lines.push(format!("R {v:.3}"));
        }
        if let Some(v) = rf {
            entry_lines.push(format!("Rfree {v:.3}"));
        }
        if let Some(v) = fnum(e, "clashscore") {
            entry_lines.push(format!("clashscore {v:.1}"));
        }
        if let Some(v) = fnum(e, "absolute-percentile-clashscore") {
            entry_lines.push(format!("clashscore percentile {v:.0}"));
        }
        if let Some(v) = fnum(e, "percent-rama-outliers") {
            entry_lines.push(format!("Rama outliers {v:.1}%"));
        }
        if let Some(v) = fnum(e, "percent-rota-outliers") {
            entry_lines.push(format!("rotamer outliers {v:.1}%"));
        }
        if let Some(v) = fnum(e, "percent-RSRZ-outliers") {
            entry_lines.push(format!("RSRZ outliers {v:.1}%"));
        }
        if let (Some(r), Some(rf)) = (r, rf)
            && rf - r > 0.07
        {
            warnings.push(format!(
                "Rfree - R = {:.3}: large gap suggests over-fitting",
                rf - r
            ));
        }
        if let Some(v) = res
            && v > 3.5
        {
            warnings.push(format!(
                "resolution {v:.1} A is low; side-chain details are unreliable"
            ));
        }
        if let Some(v) = fnum(e, "absolute-percentile-clashscore")
            && v < 10.0
        {
            warnings.push(format!(
                "clashscore in the worst {v:.0}% of comparable PDB entries"
            ));
        }
    }

    // gather per-(model, residue) scores keeping worst altcode, then average over models
    let mut models: BTreeSet<String> = BTreeSet::new();
    let mut nres_keys: BTreeSet<(String, i64, String)> = BTreeSet::new();
    let mut chain_bounds: BTreeMap<String, (i64, i64)> = BTreeMap::new();
    type Key = (String, i64, String);
    type PerModelKey = (String, String, i64, String);
    type ResScore = (u32, Vec<String>, String, bool);
    let mut per_model: HashMap<PerModelKey, ResScore> = HashMap::new();
    for n in doc
        .descendants()
        .filter(|n| n.has_tag_name("ModelledSubgroup"))
    {
        let resname = at(n, "resname").unwrap_or("?").to_string();
        if ["HOH", "WAT", "DOD", "H2O"].contains(&resname.as_str()) {
            continue;
        }
        let model = at(n, "model").unwrap_or("1").to_string();
        models.insert(model.clone());
        let chain = at(n, "chain").unwrap_or("?").to_string();
        let resnum: i64 = at(n, "resnum").and_then(|s| s.parse().ok()).unwrap_or(0);
        let icode = at(n, "icode").unwrap_or("").to_string();
        let key: Key = (chain.clone(), resnum, icode.clone());
        nres_keys.insert(key);
        let ligand = !STANDARD.contains(&resname.as_str());
        if !ligand {
            let b = chain_bounds
                .entry(chain.clone())
                .or_insert((i64::MAX, i64::MIN));
            b.0 = b.0.min(resnum);
            b.1 = b.1.max(resnum);
        }
        let (score, why) = score_node(n, ligand);
        let mk: PerModelKey = (model, chain, resnum, icode);
        match per_model.get_mut(&mk) {
            Some(prev) => {
                if score > prev.0 {
                    *prev = (score, why, resname, ligand);
                }
            }
            None => {
                per_model.insert(mk, (score, why, resname, ligand));
            }
        }
    }
    let mut acc: HashMap<Key, Vec<ResScore>> = HashMap::new();
    for ((_, chain, resnum, icode), val) in per_model {
        acc.entry((chain, resnum, icode)).or_default().push(val);
    }
    let nmodels = models.len().max(1);
    let mut flags: Vec<ResFlag> = vec![];
    for ((chain, resnum, icode), v) in acc {
        let sum: u32 = v.iter().map(|x| x.0).sum();
        let kfl = v.iter().filter(|x| x.0 > 0).count();
        let score = (sum as f64 / nmodels as f64).round() as u32;
        if sum == 0 {
            continue;
        }
        let worst = v.iter().max_by_key(|x| x.0).unwrap();
        let mut reasons = worst.1.clone();
        if nmodels > 1 {
            reasons.push(format!("flagged in {kfl} of {nmodels} models"));
        }
        if score > 0 {
            flags.push(ResFlag {
                chain,
                resnum,
                icode,
                resname: worst.2.clone(),
                score,
                reasons,
                ligand: worst.3,
            });
        }
    }
    flags.sort_by(|a, b| (a.chain.as_str(), a.resnum).cmp(&(b.chain.as_str(), b.resnum)));

    // regions: residues with score >= 2 separated by gaps <= 1 residue
    let mut by_chain: BTreeMap<&str, Vec<&ResFlag>> = BTreeMap::new();
    for f in flags.iter().filter(|f| f.score >= 2 && !f.ligand) {
        by_chain.entry(f.chain.as_str()).or_default().push(f);
    }
    let mut regions = vec![];
    for (ch, v) in by_chain {
        let mut i = 0;
        while i < v.len() {
            let mut j = i;
            while j + 1 < v.len() && v[j + 1].resnum.saturating_sub(v[j].resnum) <= 2 {
                j += 1;
            }
            if j > i {
                let mut kinds: HashMap<String, usize> = HashMap::new();
                for f in &v[i..=j] {
                    for r in &f.reasons {
                        let k = r
                            .split(" (")
                            .next()
                            .unwrap_or(r)
                            .split(',')
                            .next()
                            .unwrap_or(r)
                            .to_string();
                        if !k.starts_with("flagged in") {
                            *kinds.entry(k).or_default() += 1;
                        }
                    }
                }
                let mut ks: Vec<_> = kinds.into_iter().collect();
                ks.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                regions.push(Region {
                    chain: ch.to_string(),
                    from: v[i].resnum,
                    to: v[j].resnum,
                    n: j - i + 1,
                    score: v[i..=j].iter().map(|f| f.score).sum(),
                    summary: ks
                        .iter()
                        .take(3)
                        .map(|(k, c)| format!("{k} x{c}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                });
            }
            i = j + 1;
        }
    }
    Ok(ReportData {
        entry: entry_lines,
        warnings,
        nres: nres_keys.len(),
        nmodels,
        flags,
        regions,
        chain_bounds,
    })
}

/// PyMOL and ChimeraX selection strings for the flagged parts.
pub fn selections(d: &ReportData, min_score: u32) -> (Vec<String>, Vec<String>) {
    let (mut py, mut cx) = (vec![], vec![]);
    for r in &d.regions {
        py.push(format!(
            "select region_{}_{}_{}, chain {} and resi {}-{}",
            r.chain, r.from, r.to, r.chain, r.from, r.to
        ));
        cx.push(format!("select /{}:{}-{}", r.chain, r.from, r.to));
    }
    let high: Vec<&ResFlag> = d
        .flags
        .iter()
        .filter(|f| f.score >= 5 && !f.ligand && f.score >= min_score)
        .collect();
    if !high.is_empty() {
        py.push(format!(
            "select high_risk, {}",
            high.iter()
                .map(|f| format!("(chain {} and resi {}{})", f.chain, f.resnum, f.icode))
                .collect::<Vec<_>>()
                .join(" or ")
        ));
        cx.push(format!(
            "select {}",
            high.iter()
                .map(|f| format!("/{}:{}{}", f.chain, f.resnum, f.icode))
                .collect::<Vec<_>>()
                .join(" ")
        ));
    }
    let lig: Vec<&ResFlag> = d
        .flags
        .iter()
        .filter(|f| f.ligand && f.score >= 2)
        .collect();
    if !lig.is_empty() {
        py.push(format!(
            "select flagged_ligands, {}",
            lig.iter()
                .map(|f| format!("(chain {} and resi {})", f.chain, f.resnum))
                .collect::<Vec<_>>()
                .join(" or ")
        ));
        cx.push(format!(
            "select {}",
            lig.iter()
                .map(|f| format!("/{}:{}", f.chain, f.resnum))
                .collect::<Vec<_>>()
                .join(" ")
        ));
    }
    (py, cx)
}

// ------------------------------------------------------------------ coordinates

#[derive(Clone)]
struct Atom {
    name: String,
    res: String,
    chain: String,
    seq: i64,
    icode: String,
    el: String,
    p: [f64; 3],
    b: f64,
    is_het: bool,
    parent: Option<usize>,
}

impl Atom {
    fn is_h(&self) -> bool {
        self.el == "H" || self.el == "D"
    }
    fn label(&self) -> String {
        format!(
            "{}{}{}{} {} {}",
            self.chain,
            self.seq,
            self.icode,
            if self.is_het { "*" } else { "" },
            self.res,
            self.name
        )
    }
}

fn is_water(res: &str) -> bool {
    ["HOH", "WAT", "DOD", "H2O"].contains(&res)
}

/// Splits one mmCIF line into values. A quote only closes when followed by whitespace or the end
/// of the line, so `'O5'' ` style names and values with embedded quotes survive; `#` starts a
/// comment at the beginning of a token.
fn cif_tokens(line: &str) -> Vec<String> {
    let mut out = vec![];
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let q = bytes[i];
            i += 1;
            let start = i;
            while i < bytes.len()
                && !(bytes[i] == q && bytes.get(i + 1).is_none_or(|c| c.is_ascii_whitespace()))
            {
                i += 1;
            }
            out.push(line[start..i].to_string());
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(line[start..i].to_string());
        }
    }
    out
}

/// True for a line that starts a new CIF construct (and so ends the current loop's values).
fn cif_ends_loop(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with('_')
        || t.eq_ignore_ascii_case("loop_")
        || t.get(..5).is_some_and(|h| h.eq_ignore_ascii_case("data_"))
        || t.get(..5).is_some_and(|h| h.eq_ignore_ascii_case("save_"))
}

/// Streams the values of a CIF `loop_` body starting at `lines[start]`, calling `row` with each
/// complete row of `ncols` values. Rows may wrap over several lines and values may be `;` text
/// fields spanning lines. Returns the index of the first line after the loop.
fn cif_loop_rows(
    lines: &[&str],
    start: usize,
    ncols: usize,
    mut row: impl FnMut(&[String]),
) -> usize {
    let mut cur: Vec<String> = Vec::with_capacity(ncols);
    let mut text: Option<String> = None;
    let mut j = start;
    let mut push = |v: String, cur: &mut Vec<String>| {
        cur.push(v);
        if cur.len() == ncols {
            row(cur);
            cur.clear();
        }
    };
    while j < lines.len() {
        let line = lines[j];
        if let Some(buf) = text.as_mut() {
            if let Some(rest) = line.strip_prefix(';') {
                let v = buf.trim_end_matches('\n').to_string();
                text = None;
                push(v, &mut cur);
                for t in cif_tokens(rest) {
                    push(t, &mut cur);
                }
            } else {
                buf.push_str(line);
                buf.push('\n');
            }
        } else if let Some(rest) = line.strip_prefix(';') {
            text = Some(format!("{rest}\n"));
        } else if cif_ends_loop(line) {
            break;
        } else {
            for t in cif_tokens(line) {
                push(t, &mut cur);
            }
        }
        j += 1;
    }
    j
}

fn parse_mmcif_atoms(text: &str) -> (Vec<Atom>, usize) {
    let mut atoms = vec![];
    let mut models: BTreeSet<String> = BTreeSet::new();
    let mut first_model: Option<String> = None;
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim().eq_ignore_ascii_case("loop_") {
            let mut j = i + 1;
            let mut cols: Vec<String> = vec![];
            while j < lines.len() && lines[j].trim_start().starts_with('_') {
                cols.push(lines[j].trim().to_string());
                j += 1;
            }
            if cols.iter().any(|c| c.starts_with("_atom_site.")) {
                let col =
                    |names: &[&str]| names.iter().find_map(|n| cols.iter().position(|c| c == n));
                let i_grp = col(&["_atom_site.group_PDB"]);
                let i_atom = col(&["_atom_site.label_atom_id", "_atom_site.auth_atom_id"]);
                let i_comp = col(&["_atom_site.label_comp_id", "_atom_site.auth_comp_id"]);
                let i_chain = col(&["_atom_site.auth_asym_id", "_atom_site.label_asym_id"]);
                let i_seq = col(&["_atom_site.auth_seq_id", "_atom_site.label_seq_id"]);
                let i_ins = col(&["_atom_site.pdbx_PDB_ins_code"]);
                let i_alt = col(&["_atom_site.label_alt_id"]);
                let i_el = col(&["_atom_site.type_symbol"]);
                let i_x = col(&["_atom_site.Cartn_x"]);
                let i_y = col(&["_atom_site.Cartn_y"]);
                let i_z = col(&["_atom_site.Cartn_z"]);
                let i_b = col(&["_atom_site.B_iso_or_equiv"]);
                let i_mod = col(&["_atom_site.pdbx_PDB_model_num"]);
                cif_loop_rows(&lines, j, cols.len(), |tok| {
                    let get = |idx: Option<usize>| {
                        idx.and_then(|k| tok.get(k))
                            .map(|s| s.as_str())
                            .unwrap_or(".")
                    };
                    let mod_num = get(i_mod);
                    let mod_str = if mod_num == "." || mod_num == "?" {
                        "1"
                    } else {
                        mod_num
                    };
                    models.insert(mod_str.to_string());
                    if first_model.is_none() {
                        first_model = Some(mod_str.to_string());
                    }
                    if first_model.as_deref() != Some(mod_str) {
                        return;
                    }
                    let alt = get(i_alt);
                    if alt != "." && alt != "?" && alt != "A" {
                        return;
                    }
                    let res = get(i_comp);
                    if is_water(res) {
                        return;
                    }
                    let (Some(x), Some(y), Some(z)) = (
                        get(i_x).parse::<f64>().ok().filter(|v| v.is_finite()),
                        get(i_y).parse::<f64>().ok().filter(|v| v.is_finite()),
                        get(i_z).parse::<f64>().ok().filter(|v| v.is_finite()),
                    ) else {
                        return;
                    };
                    let name = get(i_atom).to_string();
                    let el_raw = get(i_el);
                    let el = if el_raw == "." || el_raw == "?" {
                        name.chars()
                            .find(|c| c.is_alphabetic())
                            .map(|c| c.to_string())
                            .unwrap_or_default()
                    } else {
                        el_raw.to_string()
                    };
                    let ins = get(i_ins);
                    let icode = if ins == "." || ins == "?" {
                        String::new()
                    } else {
                        ins.to_string()
                    };
                    atoms.push(Atom {
                        name,
                        res: res.to_string(),
                        chain: get(i_chain).to_string(),
                        seq: get(i_seq).parse().unwrap_or(0),
                        icode,
                        el: el.to_uppercase(),
                        p: [x, y, z],
                        b: get(i_b)
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite())
                            .unwrap_or(0.0),
                        is_het: get(i_grp) == "HETATM",
                        parent: None,
                    });
                });
                break;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    (atoms, models.len().max(1))
}

fn parse_pdb_atoms(text: &str) -> (Vec<Atom>, usize) {
    let mut atoms: Vec<Atom> = vec![];
    let mut nmodels = 0usize;
    let mut stopped = false;
    for l in text.lines() {
        if l.starts_with("MODEL ") || l.trim() == "MODEL" {
            nmodels += 1;
            continue;
        }
        if l.starts_with("ENDMDL") {
            stopped = true;
            continue;
        }
        if stopped {
            continue;
        }
        let is_atom = l.starts_with("ATOM  ");
        let is_het = l.starts_with("HETATM");
        if (!is_atom && !is_het) || l.len() < 54 {
            continue;
        }
        let alt = l.get(16..17).unwrap_or(" ");
        if alt != " " && alt != "A" {
            continue;
        }
        let (Some(res_s), Some(name_s), Some(chain_s), Some(seq_s)) =
            (l.get(17..20), l.get(12..16), l.get(21..22), l.get(22..26))
        else {
            continue;
        };
        let res = res_s.trim().to_string();
        if is_water(&res) {
            continue;
        }
        let name = name_s.trim().to_string();
        let el = l
            .get(76..78)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                name.chars()
                    .find(|c| c.is_alphabetic())
                    .map(|c| c.to_string())
                    .unwrap_or_default()
            });
        let f = |a: usize, b: usize| {
            l.get(a..b)
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
        };
        let (Some(x), Some(y), Some(z)) = (f(30, 38), f(38, 46), f(46, 54)) else {
            continue;
        };
        let icode = l.get(26..27).unwrap_or(" ").trim().to_string();
        atoms.push(Atom {
            name,
            res,
            chain: chain_s.to_string(),
            seq: seq_s.trim().parse().unwrap_or(0),
            icode,
            el: el.to_uppercase(),
            p: [x, y, z],
            b: l.get(60..66)
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            is_het,
            parent: None,
        });
    }
    (atoms, nmodels.max(1))
}

fn vdw(el: &str) -> f64 {
    match el {
        "H" | "D" => 1.1,
        "C" => 1.7,
        "N" => 1.55,
        "O" => 1.52,
        "S" | "P" => 1.8,
        _ => 1.7,
    }
}

fn dist(a: &Atom, b: &Atom) -> f64 {
    ((a.p[0] - b.p[0]).powi(2) + (a.p[1] - b.p[1]).powi(2) + (a.p[2] - b.p[2]).powi(2)).sqrt()
}

pub struct Clash {
    pub overlap: f64,
    pub a: String,
    pub b: String,
}

pub struct CoordScreen {
    pub natoms: usize,
    pub models_in_file: usize,
    pub has_h: bool,
    pub clashes: Vec<Clash>,
    pub clashscore: Option<f64>,
    pub high_b: Vec<String>,
}

pub fn screen_coords(text: &str) -> CoordScreen {
    let is_cif = text
        .lines()
        .any(|l| l.trim_start().starts_with("_atom_site."));
    let (mut atoms, models_in_file) = if is_cif {
        parse_mmcif_atoms(text)
    } else {
        parse_pdb_atoms(text)
    };
    let has_h = atoms.iter().any(|a| a.is_h());
    let cell = 4.0;
    let key = |p: &[f64; 3]| {
        (
            (p[0] / cell).floor() as i64,
            (p[1] / cell).floor() as i64,
            (p[2] / cell).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (i, a) in atoms.iter().enumerate() {
        grid.entry(key(&a.p)).or_default().push(i);
    }
    let neighbours =
        |i: usize, grid: &HashMap<(i64, i64, i64), Vec<usize>>, atoms: &Vec<Atom>| -> Vec<usize> {
            let (kx, ky, kz) = key(&atoms[i].p);
            let mut out = vec![];
            for dx in -1..=1 {
                let Some(nx) = kx.checked_add(dx) else {
                    continue;
                };
                for dy in -1..=1 {
                    let Some(ny) = ky.checked_add(dy) else {
                        continue;
                    };
                    for dz in -1..=1 {
                        let Some(nz) = kz.checked_add(dz) else {
                            continue;
                        };
                        if let Some(c) = grid.get(&(nx, ny, nz)) {
                            out.extend(c.iter().cloned().filter(|&j| j > i));
                        }
                    }
                }
            }
            out
        };
    // hydrogen parents: nearest heavy atom within 1.3 A
    for i in 0..atoms.len() {
        if atoms[i].is_h() {
            let (kx, ky, kz) = key(&atoms[i].p);
            let mut best: Option<(f64, usize)> = None;
            for dx in -1..=1 {
                let Some(nx) = kx.checked_add(dx) else {
                    continue;
                };
                for dy in -1..=1 {
                    let Some(ny) = ky.checked_add(dy) else {
                        continue;
                    };
                    for dz in -1..=1 {
                        let Some(nz) = kz.checked_add(dz) else {
                            continue;
                        };
                        if let Some(c) = grid.get(&(nx, ny, nz)) {
                            for &j in c {
                                if !atoms[j].is_h() {
                                    let d = dist(&atoms[i], &atoms[j]);
                                    if d < 1.3 && best.map(|b| d < b.0).unwrap_or(true) {
                                        best = Some((d, j));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            atoms[i].parent = best.map(|b| b.1);
        }
    }
    let is_bb = |a: &Atom, atoms: &Vec<Atom>| -> bool {
        let nm = if a.is_h() {
            a.parent.map(|p| atoms[p].name.clone()).unwrap_or_default()
        } else {
            a.name.clone()
        };
        ["N", "CA", "C", "O", "OXT"].contains(&nm.as_str())
    };
    let polar = |a: &Atom| a.el == "N" || a.el == "O";
    let mut clashes: Vec<Clash> = vec![];
    for i in 0..atoms.len() {
        for j in neighbours(i, &grid, &atoms) {
            let (a, b) = (&atoms[i], &atoms[j]);
            if a.chain == b.chain && a.seq == b.seq && a.icode == b.icode {
                continue; // same residue
            }
            if !a.is_het
                && !b.is_het
                && a.chain == b.chain
                && a.icode.is_empty()
                && b.icode.is_empty()
                && a.seq.abs_diff(b.seq) == 1
                && is_bb(a, &atoms)
                && is_bb(b, &atoms)
            {
                continue; // peptide-bond neighbours
            }
            let d = dist(a, b);
            if a.el == "S" && b.el == "S" && d < 2.3 {
                continue; // disulfide
            }
            let overlap = vdw(&a.el) + vdw(&b.el) - d;
            let mut thr = 0.4;
            if has_h {
                if a.is_h() || b.is_h() {
                    let (h, o) = if a.is_h() { (a, b) } else { (b, a) };
                    let hp = h.parent;
                    if o.is_h() {
                        // H-H: skip same/bonded parents (geminal, vicinal)
                        if let (Some(p1), Some(p2)) = (a.parent, b.parent)
                            && (p1 == p2 || dist(&atoms[p1], &atoms[p2]) < 1.7)
                        {
                            continue;
                        }
                    } else if let Some(pi) = hp {
                        let oi = if a.is_h() { j } else { i };
                        if oi == pi || dist(&atoms[pi], o) < 1.9 {
                            continue; // own parent or 1-3 neighbour
                        }
                        if polar(&atoms[pi]) && polar(o) {
                            thr = 0.9; // hydrogen bond
                        }
                    }
                } else if polar(a) && polar(b) {
                    thr = 0.8; // donor/acceptor heavy-atom pair
                }
            } else {
                // heavy-atom-only fallback: a pair closer than 2.2 A
                if d >= 2.2 {
                    continue;
                }
                clashes.push(Clash {
                    overlap,
                    a: a.label(),
                    b: b.label(),
                });
                continue;
            }
            if overlap >= thr {
                clashes.push(Clash {
                    overlap,
                    a: a.label(),
                    b: b.label(),
                });
            }
        }
    }
    clashes.sort_by(|x, y| y.overlap.total_cmp(&x.overlap));
    let clashscore = if has_h && !atoms.is_empty() {
        Some(clashes.len() as f64 * 1000.0 / atoms.len() as f64)
    } else {
        None
    };
    // high-B residues per chain (robust median/MAD z > 3.5, falling back to mean/SD if MAD == 0)
    let mut rb: BTreeMap<(String, i64, String, String), Vec<f64>> = BTreeMap::new();
    for a in atoms.iter().filter(|a| !a.is_h() && !a.is_het) {
        rb.entry((a.chain.clone(), a.seq, a.icode.clone(), a.res.clone()))
            .or_default()
            .push(a.b);
    }
    let mut per_chain: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for ((c, _, _, _), v) in &rb {
        per_chain.entry(c.clone()).or_default().push(mean(v));
    }
    let mut high_b = vec![];
    for ((c, s, ic, r), v) in &rb {
        let all = &per_chain[c];
        let mb = mean(v);
        let (med, mad) = median_mad(all);
        if mad > 1e-9 {
            let mz = 0.6745 * (mb - med) / mad;
            if mz > 3.5 {
                high_b.push(format!(
                    "{c}{s}{ic} {r} mean B {mb:.0} (chain median {med:.0}, mod-z {mz:.1})"
                ));
            }
        } else {
            let (m, sdv) = (mean(all), sd(all));
            if sdv > 0.0 && (mb - m) / sdv > 3.0 {
                high_b.push(format!(
                    "{c}{s}{ic} {r} mean B {mb:.0} (chain mean {m:.0}, z {:.1})",
                    (mb - m) / sdv
                ));
            }
        }
    }
    CoordScreen {
        natoms: atoms.len(),
        models_in_file,
        has_h,
        clashes,
        clashscore,
        high_b,
    }
}

// ------------------------------------------------------------------ driver

pub fn run(o: Opts) -> Result<(Option<ReportData>, Option<CoordScreen>)> {
    if o.report.is_none() && o.coords.is_none() {
        bail!("give --report <validation.xml[.gz]> and/or --coords <file.pdb|.cif[.gz]>");
    }
    let stdout_taken = o.out.as_deref() == Some("-")
        || o.json.as_deref() == Some("-")
        || o.html.as_deref() == Some("-")
        || o.pymol.as_deref() == Some("-");
    let print_stdout = !o.quiet && !stdout_taken;
    let mut data: Option<ReportData> = None;
    let mut tsv = vec!["chain\tresnum\ticode\tresname\tkind\tscore\tseverity\treasons".to_string()];
    if let Some(rp) = &o.report {
        let d = parse_report(&read_text(rp)?)?;
        if d.entry.is_empty() && d.nres == 0 {
            bail!(
                "{rp} does not look like a wwPDB validation report (no <Entry> values and no residue records)"
            );
        }
        let shown: Vec<&ResFlag> = d.flags.iter().filter(|f| f.score >= o.min_score).collect();
        for f in &shown {
            tsv.push(format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                f.chain,
                f.resnum,
                f.icode,
                f.resname,
                if f.ligand { "ligand" } else { "residue" },
                f.score,
                sev(f.score),
                f.reasons.join("; ")
            ));
        }
        let (py, cx) = selections(&d, o.min_score);
        if print_stdout {
            outln!("== entry-level ==");
            outln!(
                "{}",
                if d.entry.is_empty() {
                    "(no <Entry> element found)".to_string()
                } else {
                    d.entry.join(", ")
                }
            );
            for w in &d.warnings {
                outln!("  ! {w}");
            }
            outln!(
                "\n== residues ({} modelled{}) ==",
                d.nres,
                if d.nmodels > 1 {
                    format!(", {} models averaged", d.nmodels)
                } else {
                    String::new()
                }
            );
            let (h, m) = (
                shown.iter().filter(|f| sev(f.score) == "HIGH").count(),
                shown.iter().filter(|f| sev(f.score) == "MEDIUM").count(),
            );
            outln!(
                "{} flagged (score >= {}): {h} high, {m} medium, {} low",
                shown.len(),
                o.min_score,
                shown.len() - h - m
            );
            let mut sorted = shown.clone();
            sorted.sort_by(|a, b| {
                b.score
                    .cmp(&a.score)
                    .then(a.chain.cmp(&b.chain))
                    .then(a.resnum.cmp(&b.resnum))
            });
            for f in sorted.iter().take(40) {
                outln!(
                    "  {}{}{} {:<3} {:<6} {:<6} {}",
                    f.chain,
                    f.resnum,
                    f.icode,
                    f.resname,
                    if f.ligand { "ligand" } else { "" },
                    sev(f.score),
                    f.reasons.join("; ")
                );
            }
            if sorted.len() > 40 {
                outln!("  ... {} more (see --out table)", sorted.len() - 40);
            }
            let lig = d.flags.iter().filter(|f| f.ligand && f.score >= 2).count();
            if lig > 0 {
                outln!(
                    "\n== ligands == {lig} flagged ligand(s); check density and restraint geometry before trusting the pose"
                );
            }
            outln!("\n== suspicious regions (>= 2 flagged residues within 1 of each other) ==");
            if d.regions.is_empty() {
                outln!("  none");
            }
            for r in &d.regions {
                outln!(
                    "  chain {} {}-{}: {} residues, total score {}; {}",
                    r.chain,
                    r.from,
                    r.to,
                    r.n,
                    r.score,
                    r.summary
                );
            }
            if !py.is_empty() {
                outln!("\n-- PyMOL --");
                for l in &py {
                    outln!("{l}");
                }
                outln!("-- ChimeraX --");
                for l in &cx {
                    outln!("{l}");
                }
            }
        }
        if let Some(path) = &o.pymol {
            let mut s = py.join("\n") + "\n";
            if py.iter().any(|l| l.starts_with("select high_risk")) {
                s += "show sticks, high_risk\ncolor red, high_risk\n";
            }
            for r in &d.regions {
                s += &format!("color orange, region_{}_{}_{}\n", r.chain, r.from, r.to);
            }
            write_output(path, &s)?;
            if print_stdout && path != "-" {
                outln!("PyMOL script written to {path}");
            }
        }
        data = Some(d);
    }
    let cs = match &o.coords {
        Some(cp) => {
            let c = screen_coords(&read_text(cp)?);
            if c.natoms == 0 {
                bail!("no ATOM/HETATM (PDB) or _atom_site (mmCIF) records could be read from {cp}");
            }
            if print_stdout {
                outln!(
                    "\n== coordinate-only check ({} atoms{}, hydrogens {}) ==",
                    c.natoms,
                    if c.models_in_file > 1 {
                        format!(", model 1 of {}", c.models_in_file)
                    } else {
                        String::new()
                    },
                    if c.has_h {
                        "present: van der Waals overlap >= 0.4 A"
                    } else {
                        "absent: heavy-atom pairs < 2.2 A only"
                    }
                );
                outln!(
                    "{} clashing atom pairs{}",
                    c.clashes.len(),
                    c.clashscore
                        .map(|s| format!(", approximate clashscore {s:.1} per 1000 atoms"))
                        .unwrap_or_default()
                );
                for x in c.clashes.iter().take(15) {
                    outln!("  {:<18} -- {:<18} overlap {:.2} A", x.a, x.b, x.overlap);
                }
                for h in c.high_b.iter().take(10) {
                    outln!("  high B: {h}");
                }
                outln!("{} residues with B-factor outlier", c.high_b.len());
                if !c.has_h {
                    outln!(
                        "note: no hydrogens in this file; add them (e.g. with reduce) for a MolProbity-style clash screen."
                    );
                }
            }
            Some(c)
        }
        None => None,
    };
    if let Some(out) = &o.out {
        let content = if data.is_some() {
            tsv.join("\n") + "\n"
        } else if let Some(c) = &cs {
            let mut lines = vec!["kind\titem_a\titem_b\tvalue\tdetail".to_string()];
            for x in &c.clashes {
                lines.push(format!(
                    "CLASH\t{}\t{}\t{:.2}\toverlap A",
                    x.a, x.b, x.overlap
                ));
            }
            for h in &c.high_b {
                lines.push(format!("HIGH_B\t{h}\t\t\t"));
            }
            lines.join("\n") + "\n"
        } else {
            tsv.join("\n") + "\n"
        };
        write_output(out, &content)?;
        if print_stdout && out != "-" {
            outln!("table written to {out}");
        }
    }
    if let Some(out) = &o.html {
        write_output(out, &html(data.as_ref(), cs.as_ref(), o.min_score))?;
        if print_stdout && out != "-" {
            outln!("HTML report written to {out}");
        }
    }
    if let Some(out) = &o.json {
        let v = serde_json::json!({
            "entry": data.as_ref().map(|d| d.entry.clone()),
            "warnings": data.as_ref().map(|d| d.warnings.clone()),
            "models": data.as_ref().map(|d| d.nmodels),
            "residues": data.as_ref().map(|d| d.flags.iter().map(|f| serde_json::json!({"chain": f.chain, "resnum": f.resnum, "icode": f.icode, "resname": f.resname, "ligand": f.ligand, "score": f.score, "severity": sev(f.score), "reasons": f.reasons})).collect::<Vec<_>>()),
            "regions": data.as_ref().map(|d| d.regions.iter().map(|r| serde_json::json!({"chain": r.chain, "from": r.from, "to": r.to, "residues": r.n, "score": r.score, "summary": r.summary})).collect::<Vec<_>>()),
            "coordinate_screen": cs.as_ref().map(|c| serde_json::json!({"atoms": c.natoms, "models_in_file": c.models_in_file, "hydrogens": c.has_h, "clashscore": c.clashscore, "clashes": c.clashes.iter().map(|x| serde_json::json!({"a": x.a, "b": x.b, "overlap": x.overlap})).collect::<Vec<_>>(), "high_b": c.high_b})),
        });
        write_output(out, &serde_json::to_string_pretty(&v)?)?;
        if print_stdout && out != "-" {
            outln!("JSON written to {out}");
        }
    }
    Ok((data, cs))
}

fn html(d: Option<&ReportData>, c: Option<&CoordScreen>, min_score: u32) -> String {
    use report::*;
    let mut b = String::new();
    if let Some(d) = d {
        b += &format!("<div class=\"card\">{}</div>", esc(&d.entry.join(" · ")));
        for w in &d.warnings {
            b += &format!("<div class=\"card\">&#9888; {}</div>", esc(w));
        }
        // strip per chain using full modelled chain bounds when available
        let mut ch_ticks: BTreeMap<String, (i64, i64, Vec<Tick>)> = BTreeMap::new();
        for f in d.flags.iter().filter(|f| f.score >= min_score && !f.ligand) {
            let bounds = d
                .chain_bounds
                .get(&f.chain)
                .cloned()
                .unwrap_or((f.resnum, f.resnum));
            let e = ch_ticks
                .entry(f.chain.clone())
                .or_insert((bounds.0, bounds.1, vec![]));
            e.0 = e.0.min(f.resnum);
            e.1 = e.1.max(f.resnum);
            e.2.push(Tick {
                pos: f.resnum,
                level: match sev(f.score) {
                    "HIGH" => 3,
                    "MEDIUM" => 2,
                    _ => 1,
                },
            });
        }
        if !ch_ticks.is_empty() {
            b += "<h2>Flagged residues along each chain</h2><p>Tall red = high, orange = medium, grey = low.</p>";
            b += &residue_strip(
                &ch_ticks
                    .into_iter()
                    .map(|(k, (lo, hi, t))| (k, lo.saturating_sub(2), hi.saturating_add(2), t))
                    .collect::<Vec<_>>(),
            );
        }
        b += &format!("<h2>Suspicious regions ({})</h2>", d.regions.len());
        if d.regions.is_empty() {
            b += "<p>None.</p>";
        } else {
            b += "<table><tr><th>chain</th><th>residues</th><th>score</th><th>what</th></tr>";
            for r in &d.regions {
                b += &format!(
                    "<tr><td>{}</td><td>{}-{} ({})</td><td>{}</td><td>{}</td></tr>",
                    esc(&r.chain),
                    r.from,
                    r.to,
                    r.n,
                    r.score,
                    esc(&r.summary)
                );
            }
            b += "</table>";
        }
        b += "<h2>Flagged residues and ligands</h2><table><tr><th>residue</th><th>severity</th><th>reasons</th></tr>";
        let mut fl: Vec<&ResFlag> = d.flags.iter().filter(|f| f.score >= min_score).collect();
        fl.sort_by_key(|a| std::cmp::Reverse(a.score));
        for f in fl.iter().take(200) {
            b += &format!(
                "<tr><td>{}{}{} {}{}</td><td>{}</td><td>{}</td></tr>",
                esc(&f.chain),
                f.resnum,
                esc(&f.icode),
                esc(&f.resname),
                if f.ligand { " (ligand)" } else { "" },
                pill(sev(f.score)),
                esc(&f.reasons.join("; "))
            );
        }
        b += "</table>";
        let (py, cx) = selections(d, min_score);
        if !py.is_empty() {
            b += &format!(
                "<h2>Selections</h2><div class=\"card\"><b>PyMOL</b><br><code>{}</code></div><div class=\"card\"><b>ChimeraX</b><br><code>{}</code></div>",
                esc(&py.join("; ")),
                esc(&cx.join("; "))
            );
        }
    }
    if let Some(c) = c {
        let mnote = if c.models_in_file > 1 {
            format!(", model 1 of {}", c.models_in_file)
        } else {
            String::new()
        };
        b += &format!(
            "<h2>Coordinate screen</h2><p>{} atoms{mnote}, hydrogens {}. {} clashing pairs{}.</p>",
            c.natoms,
            if c.has_h {
                "present"
            } else {
                "absent (heavy-atom 2.2 A rule)"
            },
            c.clashes.len(),
            c.clashscore
                .map(|s| format!(", clashscore ≈ {s:.1}"))
                .unwrap_or_default()
        );
        if !c.clashes.is_empty() {
            b += "<table><tr><th>atom</th><th>atom</th><th>overlap (A)</th></tr>";
            for x in c.clashes.iter().take(30) {
                b += &format!(
                    "<tr><td>{}</td><td>{}</td><td>{:.2}</td></tr>",
                    esc(&x.a),
                    esc(&x.b),
                    x.overlap
                );
            }
            b += "</table>";
        }
        if !c.high_b.is_empty() {
            b += &format!("<h3>High B-factor residues ({})</h3><ul>", c.high_b.len());
            for h in c.high_b.iter().take(30) {
                b += &format!("<li>{}</li>", esc(h));
            }
            b += "</ul>";
        }
    }
    page(
        "Structure sanity report",
        "biosanity pdb: validation-report and coordinate checks",
        &b,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixtures(tag: &str) -> String {
        let d = std::env::temp_dir().join(format!("biosanity_pdb_{tag}_{}", std::process::id()));
        crate::demo::write_all(d.to_str().unwrap()).unwrap();
        d.to_string_lossy().into_owned()
    }

    #[test]
    fn report_flags_region_clash_and_ligand() {
        let d = fixtures("rep");
        let r = parse_report(&std::fs::read_to_string(format!("{d}/1xyz_validation.xml")).unwrap())
            .unwrap();
        assert!(
            r.flags
                .iter()
                .any(|f| f.resnum == 45 && sev(f.score) == "HIGH")
        );
        assert!(
            r.flags
                .iter()
                .any(|f| f.resnum == 112 && f.reasons.iter().any(|x| x.contains("clash")))
        );
        let lig = r.flags.iter().find(|f| f.ligand).expect("ligand flagged");
        assert_eq!(lig.resname, "LIG");
        assert_eq!(r.regions.len(), 1);
        assert_eq!((r.regions[0].from, r.regions[0].to), (45, 47));
        assert!(r.warnings.iter().any(|w| w.contains("Rfree")));
        let (py, cx) = selections(&r, 2);
        assert!(py.iter().any(|l| l.contains("resi 45-47")));
        assert!(cx.iter().any(|l| l.contains("/A:45-47")));
    }

    #[test]
    fn nmr_models_are_averaged() {
        let d = fixtures("nmr");
        let r =
            parse_report(&std::fs::read_to_string(format!("{d}/2abc_nmr_validation.xml")).unwrap())
                .unwrap();
        assert_eq!(r.nmodels, 3);
        let persistent = r.flags.iter().find(|f| f.resnum == 5).expect("A5 flagged");
        assert!(persistent.score >= 2 && persistent.reasons.iter().any(|x| x.contains("3 of 3")));
        // flagged in only 1 of 3 models: averaged down below the region threshold
        let once = r.flags.iter().find(|f| f.resnum == 9);
        assert!(once.map(|f| f.score < 2).unwrap_or(true));
    }

    #[test]
    fn hydrogen_aware_clash_screen() {
        let d = fixtures("h");
        let c = screen_coords(&std::fs::read_to_string(format!("{d}/toy_h.pdb")).unwrap());
        assert!(c.has_h);
        // planted clash flagged; the legitimate H-bond and geminal hydrogens are not
        assert!(
            c.clashes
                .iter()
                .any(|x| x.a.contains("A10") || x.b.contains("A10")),
            "{:?}",
            c.clashes
                .iter()
                .map(|x| (&x.a, &x.b, x.overlap))
                .collect::<Vec<_>>()
        );
        assert!(
            !c.clashes
                .iter()
                .any(|x| x.a.contains("A12") || x.b.contains("A12"))
        );
        assert!(
            !c.clashes
                .iter()
                .any(|x| x.a.contains("A14") && x.b.contains("A14"))
        );
        assert!(c.clashscore.is_some());
    }

    #[test]
    fn heavy_atom_fallback_without_hydrogens() {
        let d = fixtures("noh");
        let c = screen_coords(&std::fs::read_to_string(format!("{d}/toy.pdb")).unwrap());
        assert!(!c.has_h);
        assert_eq!(c.clashes.len(), 1);
        assert_eq!(c.high_b.len(), 1);
    }

    #[test]
    fn altcode_not_double_counted_and_mogul_torsion_lldf_scored() {
        let xml = r#"<?xml version="1.0"?>
<wwPDB-validation-information>
  <Entry pdbid="9tst"/>
  <ModelledSubgroup model="1" chain="A" resname="ALA" resnum="10" icode=" " altcode="A" rama="OUTLIER"/>
  <ModelledSubgroup model="1" chain="A" resname="ALA" resnum="10" icode=" " altcode="B" rama="Favored"/>
  <ModelledSubgroup model="1" chain="A" resname="LIG" resnum="200" icode=" " altcode=" " LLDF="3.5">
    <mog-torsion-outlier obs="45.0"/>
  </ModelledSubgroup>
</wwPDB-validation-information>"#;
        let r = parse_report(xml).unwrap();
        let ala = r.flags.iter().find(|f| f.resnum == 10).unwrap();
        assert_eq!(ala.score, 2); // NOT 2 + 0 averaged or double-counted across altcodes
        let lig = r.flags.iter().find(|f| f.ligand).unwrap();
        assert!(lig.score >= 4);
        assert!(lig.reasons.iter().any(|s| s.contains("LLDF")));
        assert!(lig.reasons.iter().any(|s| s.contains("torsion/ring")));
    }

    #[test]
    fn hetatm_ligand_clash_and_nmr_endmdl_respected() {
        let mut pdb = String::new();
        pdb.push_str("MODEL        1\n");
        pdb.push_str(&crate::demo::atom_line_pub(
            1,
            "CA",
            "ALA",
            "A",
            10,
            [0.0, 0.0, 0.0],
            20.0,
            "C",
            false,
        ));
        pdb.push('\n');
        pdb.push_str(&crate::demo::atom_line_pub(
            2,
            "C1",
            "LIG",
            "A",
            200,
            [1.5, 0.0, 0.0],
            20.0,
            "C",
            true,
        ));
        pdb.push_str("\nENDMDL\nMODEL        2\n");
        pdb.push_str(&crate::demo::atom_line_pub(
            3,
            "CA",
            "ALA",
            "A",
            10,
            [0.0, 0.0, 0.0],
            20.0,
            "C",
            false,
        ));
        pdb.push('\n');
        pdb.push_str(&crate::demo::atom_line_pub(
            4,
            "CA",
            "GLY",
            "A",
            50,
            [0.5, 0.0, 0.0],
            20.0,
            "C",
            false,
        ));
        pdb.push_str("\nENDMDL\nEND\n");
        let c = screen_coords(&pdb);
        assert_eq!(c.models_in_file, 2);
        assert_eq!(c.natoms, 2); // Model 2 ignored for coordinate screen
        assert_eq!(c.clashes.len(), 1);
        assert!(c.clashes[0].b.contains("LIG"));
    }

    #[test]
    fn mmcif_atom_site_screen_works() {
        let cif = "\
data_test
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_alt_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM CA ALA A 10 ? . C 0.0 0.0 0.0 20.0 1
HETATM C1 LIG A 200 ? . C 1.4 0.0 0.0 20.0 1
";
        let c = screen_coords(cif);
        assert_eq!(c.natoms, 2);
        assert_eq!(c.clashes.len(), 1);
    }

    #[test]
    fn mmcif_wrapped_rows_text_fields_and_quotes() {
        let head = "\
data_test
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_alt_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
_atom_site.note
";
        // Same two overlapping atoms written three ways must give identical results.
        let one_line = format!(
            "{head}ATOM CA ALA A 10 ? . C 0.0 0.0 0.0 20.0 1 x\nHETATM C1 LIG A 200 ? . C 1.4 0.0 0.0 20.0 1 y\n#\n"
        );
        let wrapped = format!(
            "{head}ATOM CA ALA A 10 ? .\n  C 0.0 0.0 0.0\n  20.0 1 x\n# comment inside the loop\n\nHETATM C1 LIG A 200 ? . C 1.4\n0.0 0.0 20.0 1 y\n"
        );
        let text_field = format!(
            "{head}ATOM CA ALA A 10 ? . C 0.0 0.0 0.0 20.0 1\n;first line\nsecond line with 'quotes' and _underscores\n;\nHETATM C1 LIG A 200 ? . C 1.4 0.0 0.0 20.0 1\n;note\n;\ndata_next\n"
        );
        for (name, cif) in [
            ("one_line", &one_line),
            ("wrapped", &wrapped),
            ("text_field", &text_field),
        ] {
            let c = screen_coords(cif);
            assert_eq!(c.natoms, 2, "{name}");
            assert_eq!(c.clashes.len(), 1, "{name}");
        }
    }

    #[test]
    fn cif_tokens_quote_rules() {
        assert_eq!(cif_tokens("A \"O5'\" 1.0"), ["A", "O5'", "1.0"]);
        assert_eq!(cif_tokens("'C1'' x"), ["C1'", "x"]);
        assert_eq!(cif_tokens("'it's here' 2"), ["it's here", "2"]);
        assert_eq!(cif_tokens("a#b # comment"), ["a#b"]);
        assert_eq!(cif_tokens("'unterminated"), ["unterminated"]);
    }

    #[test]
    fn coords_only_writes_tsv_and_html_high_b() {
        let d = fixtures("coords_out");
        let tsv_p = format!("{d}/coords.tsv");
        let html_p = format!("{d}/coords.html");
        run(Opts {
            report: None,
            coords: Some(format!("{d}/toy.pdb")),
            min_score: 2,
            out: Some(tsv_p.clone()),
            html: Some(html_p.clone()),
            json: None,
            pymol: None,
            quiet: true,
        })
        .unwrap();
        let tsv_s = std::fs::read_to_string(&tsv_p).unwrap();
        assert!(tsv_s.contains("CLASH\t"));
        assert!(tsv_s.contains("HIGH_B\t"));
        let html_s = std::fs::read_to_string(&html_p).unwrap();
        assert!(html_s.contains("High B-factor residues"));
    }

    #[test]
    fn pdb_and_mmcif_handle_non_ascii_and_non_finite_coords_without_panicking() {
        // Multi-byte UTF-8 in fixed-column fields would panic on raw byte slicing.
        let non_ascii = "ATOM      1  CA  ALé A  10       0.000   0.000   0.000  1.00 20.00           C\n\
                         ATOM      2  CA  GLY A  11         NaN   0.000   0.000  1.00   NaN           C\n\
                         ATOM      3  CA  VAL A  12     1.0e200   0.000   0.000  1.00 20.00           C\n";
        let c = screen_coords(non_ascii);
        assert_eq!(c.natoms, 1);

        let cif = "\
data_test
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM CA ALA A 10 C NaN 0.0 0.0 NaN
ATOM CA GLY A 11 C 1e200 0.0 0.0 20.0
ATOM CA VAL A 12 C 0.0 0.0 0.0 20.0
";
        let c2 = screen_coords(cif);
        assert_eq!(c2.natoms, 2);
    }
}
