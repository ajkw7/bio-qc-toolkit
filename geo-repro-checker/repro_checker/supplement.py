"""Expression data that sits next to a GEO series instead of in it: count tables and CEL files.

RNA-seq series carry no values in their sample tables. The numbers are, in order of preference, in
  1. a table the authors attached to the series (one column per sample),
  2. one file per sample (htseq-count, featureCounts, STAR ReadsPerGene, ...),
  3. NCBI's own recount of human series, or
  4. a normalised table (FPKM, TPM, ...) from the authors.
Nothing in GEO says which column belongs to which sample, so columns are matched to sample records by accession,
title, description or file name, and a table is only used if that gives a one-to-one match.
"""
from __future__ import annotations

import csv
import gzip
import re
import shutil
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .ambiguity import AmbiguityLog
from .errors import ReproError

_TABLE = re.compile(r"\.(?:txt|tsv|csv|tab|counts?|xlsx?|out)(?:\.gz)?$", re.I)
_NOT_EXPRESSION = re.compile(r"\.diff\b|diff_?exp|_vs_|deseq|edger|logfc|peaks?\b|\.bed|\.wig|\.bw|readme|barcodes|features|isoform|transcript", re.I)
_NORMALISED = re.compile(r"fpkm|rpkm|\btpm|tpm\b|_tpm|\bcpm|_cpm|normali[sz]ed|_norm|rlog|\bvst\b|log2", re.I)
_SUMMARY_ROW = re.compile(r"^(?:__|N_(?:unmapped|multimapping|noFeature|ambiguous)$|no_feature$|ambiguous$|too_low_aQual$|not_aligned$|alignment_not_unique$)")
_ANNOTATION_COLUMN = re.compile(r"^(?:length|chr\w*|start|end|strand|gene_?(?:id|name|symbol|type|biotype|length)|symbol|description|biotype|entrez\w*|ensembl\w*|transcript\w*|locus|class_code|nearest\w*|tss_id|coverage)$", re.I)
_SYMBOL_COLUMN = re.compile(r"^(?:gene[_ ]?(?:symbol|name|short_name)|external_gene_name|symbol|hgnc_symbol|mgi_symbol)$", re.I)


@dataclass
class ExpressionTable:
    values: pd.DataFrame  # features x GSM accessions
    annotation: pd.DataFrame | None  # feature -> "Gene Symbol", when the file or NCBI provides it
    is_counts: bool
    source: str


# --------------------------------------------------------------------------- download
def fetch(url: str, dest_dir: Path) -> Path:
    """Download `url` into `dest_dir` once; a partial download never looks finished."""
    url = re.sub(r"^ftp://", "https://", url.strip())
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / url.rsplit("/", 1)[-1]
    if path.exists():
        return path
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as src, open(part, "wb") as dst:
            shutil.copyfileobj(src, dst)
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise ReproError(f"Could not download {url}: {exc}") from exc
    part.replace(path)
    return path


def _files(metadata: dict) -> list[str]:
    return [u for key, urls in metadata.items() if key.startswith("supplementary_file") for u in urls if u and u != "NONE"]


# --------------------------------------------------------------------------- reading
_QUOTED = re.compile(r'"(?:[^"]|"")*"')


def _split(line: str, sep: str | None) -> list[str]:
    """Cells of one line; a separator inside double quotes belongs to the cell. `sep` None is runs of spaces."""
    if line.count('"') % 2:  # a lone quote is text (5" probe), not the start of a quoted cell
        return [c.strip().strip('"') for c in line.split(sep)]
    if sep is None:
        return [c.strip('"') for c in re.findall(r'(?:"[^"]*"|[^\s"])+', line)]
    return next(csv.reader([line], delimiter=sep))


def read_table(path: Path) -> pd.DataFrame:
    """Read a delimited or Excel table (optionally gzipped) without assuming a header."""
    name = path.name.lower().removesuffix(".gz")
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    if name.endswith((".xls", ".xlsx")):
        try:
            with opener(path, "rb") as fh:
                raw = pd.read_excel(fh, header=None, dtype=object)
        except ImportError as exc:
            raise ReproError(f"Reading {path.name} needs openpyxl (xlsx) or xlrd (xls).") from exc
    else:
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            lines = [ln.rstrip("\r\n") for ln in fh if ln.strip() and not ln.startswith("#")]
        if not lines:
            raise ReproError(f"{path.name} is empty.")
        body = _QUOTED.sub("", lines[min(1, len(lines) - 1)])
        sep = max(("\t", ",", ";"), key=body.count)
        if sep not in body:
            sep = None  # runs of spaces
        rows = [_split(ln, sep) for ln in lines]
        width = Counter(len(r) for r in rows[1:]).most_common(1)[0][0] if len(rows) > 1 else len(rows[0])
        if len(rows[0]) == width - 1:
            rows[0] = ["", *rows[0]]  # R's write.table leaves the row-name column out of the header
        width = max(width, len(rows[0]))
        for ln, r in zip(lines, rows):
            if any(c.strip() for c in r[width:]):  # an unquoted separator: every later cell is one column off
                raise ReproError(f"{path.name}: a row has {len(r)} cells where the table has {width} columns: {ln[:80]!r}")
        raw = pd.DataFrame([r[:width] + [None] * (width - len(r)) for r in rows], dtype=object)
        raw = raw.map(lambda v: v.strip() if isinstance(v, str) else v)
    first = pd.to_numeric(raw.iloc[0, 1:], errors="coerce")
    if first.notna().any():  # no header: htseq-count and friends
        raw.columns = ["", *[f"column {i}" for i in range(1, raw.shape[1])]]
    else:
        raw.columns = [str(c) if c is not None else "" for c in raw.iloc[0]]
        raw = raw.iloc[1:]
    return raw.reset_index(drop=True)


def looks_like_counts(values: pd.DataFrame, name: str = "") -> bool:
    """Whole, non-negative numbers of a plausible library size."""
    a = values.to_numpy(float)
    a = a[np.isfinite(a)]
    if a.size == 0 or a.min() < 0 or _NORMALISED.search(name):
        return False
    return bool(np.mean(a == np.round(a)) > 0.999 and a.max() > 100)


# --------------------------------------------------------------------------- columns -> samples
def _tokens(text: str) -> tuple[str, ...]:
    return tuple(t for t in re.split(r"[^a-z0-9]+", str(text).lower()) if t)


def _contains(big: tuple, small: tuple) -> bool:
    return bool(small) and any(big[i : i + len(small)] == small for i in range(len(big) - len(small) + 1))


def _sample_keys(gse) -> dict[str, list[tuple[str, ...]]]:
    keys = {}
    for name, gsm in gse.gsms.items():
        texts = [*gsm.metadata.get("title", []), *gsm.metadata.get("description", []), *gsm.metadata.get("source_name_ch1", [])]
        texts += [t.split(":", 1)[1] for t in [*texts, *gsm.metadata.get("characteristics_ch1", [])] if ":" in t]
        texts += [re.sub(rf"^{name}_", "", re.sub(r"(?:\.\w{1,6}){1,2}$", "", u.rsplit("/", 1)[-1])) for u in _files(gsm.metadata)]
        keys[name] = [k for k in dict.fromkeys(_tokens(t) for t in texts) if k]
    return keys


def match_columns(columns: list[str], gse) -> dict[str, str]:
    """Map table columns to GSM accessions. Only unambiguous matches are returned."""
    keys = _sample_keys(gse)
    by_accession = {c: g for c in columns for g in keys if re.search(rf"(?<![A-Z0-9]){g}(?![0-9])", c, re.I)}
    if by_accession:
        return by_accession if len(set(by_accession.values())) == len(by_accession) else {}

    def whole(col, key):
        return "".join(col) == "".join(key)

    def part(col, key):
        long_enough = min(len("".join(col)), len("".join(key))) >= 3
        return long_enough and (_contains(col, key) or _contains(key, col))

    found: dict[str, str] = {}
    for rule in (whole, part):
        taken = set(found.values())
        hits = {}
        for c in columns:
            if c in found:
                continue
            tok = _tokens(re.sub(r"\.(?:bam|sam|fastq|fq|txt|counts?)\b.*$", "", c.rsplit("/", 1)[-1], flags=re.I))
            hits[c] = {g for g, ks in keys.items() if g not in taken and any(rule(tok, k) for k in ks)}
        claims = pd.Series([g for gs in hits.values() for g in gs], dtype=object).value_counts()
        found.update({c: next(iter(gs)) for c, gs in hits.items() if len(gs) == 1 and claims[next(iter(gs))] == 1})
    return found


def _sample_map(path: Path) -> dict[str, str]:
    table = pd.read_csv(path, sep=None, engine="python", header=None, dtype=str).dropna()
    pairs = {str(a).strip(): str(b).strip() for a, b in table.iloc[:, :2].itertuples(index=False)}
    out = {}
    for a, b in pairs.items():
        if re.fullmatch(r"GSM\d+", b):
            out[a] = b
        elif re.fullmatch(r"GSM\d+", a):
            out[b] = a
    if not out:
        raise ReproError(f"geo.sample_map {path} must have two columns: the table's column name and the GSM accession.")
    return out


# --------------------------------------------------------------------------- tables
def _tidy(raw: pd.DataFrame, columns: dict[str, str], name: str, log: AmbiguityLog) -> ExpressionTable:
    others = [i for i, c in enumerate(raw.columns) if c not in columns]
    ids = raw.iloc[:, others[0] if others else 0].astype(str).str.strip()
    ok = ~ids.map(lambda s: bool(_SUMMARY_ROW.match(s)) or s in {"", "nan", "None"})
    values = raw.loc[ok, list(columns)].apply(pd.to_numeric, errors="coerce")
    values.columns = [columns[c] for c in columns]
    values.index = ids[ok]
    symbol_at = next((i for i in others if _SYMBOL_COLUMN.match(str(raw.columns[i]).strip())), None)
    annotation = None
    if symbol_at is not None:
        annotation = pd.DataFrame({"Gene Symbol": raw.iloc[:, symbol_at][ok].to_numpy()}, index=values.index)
    dup = values.index.duplicated()
    if dup.any():
        log.add("load", f"Duplicate feature IDs in {name} ({int(dup.sum())} rows).", "Kept the first occurrence.", "low", None, "data")
        values = values[~dup]
        annotation = annotation[~dup] if annotation is not None else None
    values.index.name = None
    return ExpressionTable(values, annotation, looks_like_counts(values, name), name)


def _series_table(path: Path, gse, sample_map: dict | None, log: AmbiguityLog) -> ExpressionTable | None:
    raw = read_table(path)
    numeric = [c for c in dict.fromkeys(raw.columns[1:]) if list(raw.columns).count(c) == 1 and not _ANNOTATION_COLUMN.match(c.strip())]
    numeric = [c for c in numeric if pd.to_numeric(raw[c].head(200), errors="coerce").notna().mean() > 0.9]
    if sample_map:
        columns = {c: g for c, g in sample_map.items() if c in raw.columns and g in gse.gsms}
    else:
        columns = match_columns(numeric, gse)
    if len(columns) < 4:
        return None
    table = _tidy(raw, columns, path.name, log)
    missed = [c for c in numeric if c not in columns]
    if missed:
        log.add(
            "load",
            f"{len(missed)} column(s) of {path.name} could not be tied to one GEO sample: {missed[:6]}.",
            "Left them out. Set geo.sample_map (CSV of column name, GSM accession) to include them.",
            "medium",
            None,
            "data",
        )
    return table


def _per_sample(gse, dest: Path, log: AmbiguityLog, samples: list[str]) -> ExpressionTable | None:
    urls = {}
    for name in samples:
        hits = [u for u in _files(gse.gsms[name].metadata) if _TABLE.search(u) and not _NOT_EXPRESSION.search(u.rsplit("/", 1)[-1])]
        raw_first = [u for u in hits if not _NORMALISED.search(u.rsplit("/", 1)[-1])] or hits
        if raw_first:
            urls[name] = raw_first[0]
    if len(urls) < 4:
        return None
    columns, picked, notes = {}, set(), None
    for name, url in urls.items():
        raw = read_table(fetch(url, dest))
        numeric = [i for i in range(1, raw.shape[1]) if not _ANNOTATION_COLUMN.match(str(raw.columns[i]).strip()) and pd.to_numeric(raw.iloc[:, i].head(200), errors="coerce").notna().mean() > 0.9]
        if not numeric:
            return None
        counts = [i for i in numeric if re.search(r"count|reads", str(raw.columns[i]), re.I)]
        at = (counts or numeric)[0]
        picked.add(str(raw.columns[at]))
        if len(numeric) > 1 and notes is None:
            notes = [str(raw.columns[i]) for i in numeric]
        s = pd.to_numeric(raw.iloc[:, at], errors="coerce")
        s.index = raw.iloc[:, 0].astype(str).str.strip()
        s = s[~s.index.map(lambda v: bool(_SUMMARY_ROW.match(v)))]
        columns[name] = s[~s.index.duplicated()]
    if notes:
        log.add("load", f"Per-sample files have several numeric columns ({notes[:6]}).", f"Used {sorted(picked)[:3]}.", "medium", None, "data", notes[:6])
    values = pd.DataFrame(columns)
    values.index.name = None
    label = f"{len(columns)} per-sample files (e.g. {next(iter(urls.values())).rsplit('/', 1)[-1]})"
    return ExpressionTable(values, None, looks_like_counts(values, next(iter(urls.values()))), label)


def _ncbi_counts(accession: str, dest: Path) -> ExpressionTable | None:
    """NCBI's recount of a human RNA-seq series, with its own gene annotation."""
    try:
        with urllib.request.urlopen(f"https://www.ncbi.nlm.nih.gov/geo/download/?acc={accession}", timeout=60) as fh:
            page = fh.read().decode("utf-8", "replace")
    except OSError:
        return None
    links = re.findall(r'href="(https://ftp\.ncbi\.nlm\.nih\.gov/geo/rnaseq_counts/[^"]+)"', page)
    counts = next((u for u in links if "_raw_counts_" in u), None)
    if counts is None:
        return None
    path = fetch(counts, dest)
    values = pd.read_csv(path, sep="\t", index_col=0)
    values.index = values.index.astype(str)
    values.index.name = None
    annotation = None
    annot = next((u for u in links if u.endswith("annot.tsv.gz")), None)
    if annot is not None:
        a = pd.read_csv(fetch(annot, dest), sep="\t", dtype=str)
        annotation = a.drop_duplicates("GeneID").set_index("GeneID")[["Symbol"]].rename(columns={"Symbol": "Gene Symbol"})
    return ExpressionTable(values, annotation, True, path.name)


def load_counts(spec, gse, accession: str, samples: list[str], cache: Path, log: AmbiguityLog) -> ExpressionTable:
    """Find and load the expression table that belongs to an RNA-seq series."""
    dest = cache / f"{accession}_suppl"
    sample_map = _sample_map(spec.path("geo.sample_map")) if spec.get("geo.sample_map") else None
    wanted = spec.get("geo.counts_file")
    urls = _files(gse.metadata)
    if wanted:
        local = spec.path("geo.counts_file")
        if local.exists():
            path = local
        else:
            hits = [u for u in urls if str(wanted).lower() in u.rsplit("/", 1)[-1].lower()]
            if len(hits) != 1:
                raise ReproError(f"geo.counts_file {wanted!r} is neither a local file nor part of exactly one supplementary file name: {[u.rsplit('/', 1)[-1] for u in urls]}")
            path = fetch(hits[0], dest)
        table = _series_table(path, gse, sample_map, log)
        if table is None:
            raise ReproError(f"Could not tie the columns of {path.name} to GEO samples: {list(read_table(path).columns)[:12]}. Set geo.sample_map (CSV of column name, GSM accession).")
        return table

    tables = [u for u in urls if _TABLE.search(u) and not _NOT_EXPRESSION.search(u.rsplit("/", 1)[-1])]
    tables.sort(key=lambda u: bool(_NORMALISED.search(u.rsplit("/", 1)[-1])))
    found: list[ExpressionTable] = []
    unread: list[str] = []

    def attempt(load, label):
        try:
            t = load()
        except (ReproError, ValueError, OSError) as exc:
            unread.append(f"{label} ({exc})")
            return None
        if t is None:
            unread.append(f"{label} (columns or files do not match the samples)")
        return t

    for u in tables[:6]:
        t = attempt(lambda u=u: _series_table(fetch(u, dest), gse, sample_map, log), u.rsplit("/", 1)[-1])
        if t is not None:
            found.append(t)
            if t.is_counts:
                break
    if not any(t.is_counts for t in found):
        t = _per_sample_or_none(gse, dest, log, samples)
        found += [t] if t is not None else []
    if not any(t.is_counts for t in found):
        t = attempt(lambda: _ncbi_counts(accession, dest), "NCBI-generated counts")
        found += [t] if t is not None else []
    if not found:
        raise ReproError(
            f"No sample in {accession} carries an expression table, and no usable supplementary table was found"
            + (f"; tried {unread}" if unread else "")
            + ". Set geo.counts_file (a local file or part of the supplementary file name), with geo.sample_map if its columns do not name the samples."
        )
    best = next((t for t in found if t.is_counts), found[0])
    others = [t.source for t in found if t is not best]
    log.add(
        "load",
        f"The series has no values in its sample tables; expression comes from {best.source}.",
        ("Used it as raw counts." if best.is_counts else "It does not hold raw counts, so it is used as normalised values.")
        + (" These are NCBI's recount, not the authors' numbers." if "_NCBI" in best.source else ""),
        "medium" if best.is_counts and "_NCBI" not in best.source else "high",
        None,
        "data",
        others,
    )
    return best


def _per_sample_or_none(gse, dest, log, samples):
    try:
        return _per_sample(gse, dest, log, samples)
    except (ReproError, ValueError, OSError):
        return None


# --------------------------------------------------------------------------- CEL
def load_cel(spec, gse, accession: str, samples: list[str], cache: Path) -> pd.DataFrame:
    """RMA values (probesets x GSM) from the CEL files of a series, or from geo.cel_dir."""
    from .cel import load_cel_expression

    cdf = spec.path("geo.cdf_path")
    if cdf is None:
        raise ReproError("geo.source: cel needs geo.cdf_path, the array's CDF (from the manufacturer) or a CSV of probeset_id, x, y. GEO does not distribute CDF files.")
    cel_dir = spec.path("geo.cel_dir")
    if cel_dir is None:
        cel_dir = cache / f"{accession}_{cdf.name.split('.')[0]}_cel"
        for name in samples:
            url = next((u for u in _files(gse.gsms[name].metadata) if re.search(r"\.cel(?:\.gz)?$", u, re.I)), None)
            if url is None:
                raise ReproError(f"Sample {name} has no CEL file in GEO.")
            fetch(url, cel_dir)
    expr = load_cel_expression(cel_dir, cdf)
    columns = match_columns(list(expr.columns), gse)
    keep = [c for c in expr.columns if columns.get(c) in samples]
    if len(keep) < 4:
        raise ReproError(f"Only {len(keep)} CEL files in {cel_dir} could be tied to samples of {accession}; name them after their GSM accession.")
    return expr[keep].rename(columns=columns)
