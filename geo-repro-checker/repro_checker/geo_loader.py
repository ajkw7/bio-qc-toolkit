"""Load a GEO series with GEOparse and turn it into plain DataFrames."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .ambiguity import AmbiguityLog
from .errors import ReproError
from .genes import canon_symbol
from .spec import MethodsSpec

GENE_COLUMN_CANDIDATES = [
    "gene symbol",
    "gene_symbol",
    "symbol",
    "gene symbols",
    "ilmn_gene",
    "gene_name",
    "gene name",
    "gene_assignment",
    "orf",
]


@dataclass
class GeoDataset:
    accession: str
    title: str
    summary: str
    platform: str
    expr: pd.DataFrame  # probes x samples, raw submitted values
    meta: pd.DataFrame  # samples x metadata fields (lower-cased keys)
    annotation: pd.DataFrame | None  # platform table indexed by probe id
    kind: str = "submitted"  # submitted | counts | normalised (supplementary table) | rma (from CEL files)


def _parse_characteristics(gsm) -> dict:
    out: dict[str, str] = {}
    unkeyed = []
    lines = gsm.metadata.get("characteristics_ch1") or gsm.metadata.get("characteristics_ch2") or []
    for line in lines:
        if ":" in line:
            key, value = line.split(":", 1)
            key = re.sub(r"\s+", " ", key.strip().lower())
            if key in out:  # repeated key within one sample
                out[key] = out[key] + " | " + value.strip()
            else:
                out[key] = value.strip()
        else:
            unkeyed.append(line.strip())
    if unkeyed:
        out["_unkeyed"] = " | ".join(unkeyed)
    return out


def _meta_from_gse(gse) -> pd.DataFrame:
    rows = {}
    for name, gsm in gse.gsms.items():
        source = gsm.metadata.get("source_name_ch1") or gsm.metadata.get("source_name_ch2") or []
        row = {
            "title": " ".join(gsm.metadata.get("title", [])),
            "source_name": " ".join(source),
            "description": " ".join(gsm.metadata.get("description", [])),
        }
        row.update(_parse_characteristics(gsm))
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def _load_matrix_dataset(spec: MethodsSpec, log: AmbiguityLog) -> GeoDataset:
    matrix_path = spec.path("geo.matrix_path")
    assert matrix_path is not None
    if not matrix_path.exists():
        raise ReproError(f"geo.matrix_path does not exist: {matrix_path}")
    raw = pd.read_csv(matrix_path, sep=None, engine="python", index_col=0)
    raw.index = raw.index.astype(str)
    if raw.index.has_duplicates:
        n_dup = int(raw.index.duplicated().sum())
        log.add("load", f"Duplicate feature IDs in {matrix_path.name} ({n_dup} rows).", "Kept the first occurrence.", "low", None, "data")
        raw = raw[~raw.index.duplicated(keep="first")]
    expr = raw.apply(pd.to_numeric, errors="coerce")
    expr.columns = expr.columns.astype(str)

    accession = str(spec.get("geo.accession", "MATRIX"))
    title = str(spec.get("paper.title", matrix_path.name))
    summary = ""

    meta_path = spec.path("geo.meta_path")
    if meta_path is not None:
        if not meta_path.exists():
            raise ReproError(f"geo.meta_path does not exist: {meta_path}")
        meta = pd.read_csv(meta_path, sep=None, engine="python", index_col=0)
        meta.index = meta.index.astype(str)
        meta.columns = [re.sub(r"\s+", " ", str(c).strip().lower()) for c in meta.columns]
    elif spec.path("geo.soft_path") is not None or spec.get("geo.accession") is not None:
        import GEOparse

        soft = spec.path("geo.soft_path")
        if soft is not None:
            gse = GEOparse.get_GEO(filepath=str(soft), silent=True)
        else:
            dest = spec.path("geo.cache_dir") or Path("geo_cache")
            dest.mkdir(parents=True, exist_ok=True)
            gse = GEOparse.get_GEO(geo=accession, destdir=str(dest), silent=True)
        meta = _meta_from_gse(gse)
        title = (gse.metadata.get("title") or [title])[0]
        summary = (gse.metadata.get("summary") or [""])[0]
    else:
        raise ReproError("geo.matrix_path requires geo.meta_path (or geo.soft_path/geo.accession) for sample metadata.")

    if meta.index.has_duplicates:
        n_dup_meta = int(meta.index.duplicated().sum())
        log.add("load", f"Duplicate sample IDs in metadata ({n_dup_meta} rows).", "Kept the first occurrence.", "medium", None, "data")
        meta = meta[~meta.index.duplicated(keep="first")]

    shared = [c for c in expr.columns if c in meta.index]
    if len(shared) < 4:
        raise ReproError(f"Only {len(shared)} samples overlap between geo.matrix_path and metadata.")
    if len(shared) < expr.shape[1]:
        log.add(
            "load",
            f"{expr.shape[1] - len(shared)} columns in {matrix_path.name} have no matching metadata row.",
            "Dropped them.",
            "medium",
            None,
            "data",
        )
    return GeoDataset(
        accession=accession,
        title=title,
        summary=summary,
        platform="matrix",
        expr=expr[shared],
        meta=meta.loc[shared],
        annotation=None,
    )


def _platform_annotation(gse, platform: str, log: AmbiguityLog) -> pd.DataFrame | None:
    gpl = gse.gpls.get(platform)
    if gpl is None or gpl.table is None or gpl.table.empty:
        log.add("load", f"Platform {platform} has no annotation table in the SOFT file.", "Features stay as probe IDs; no probe-to-gene collapse is possible.", "high", None, "data")
        return None
    annotation = gpl.table.copy()
    id_col = "ID" if "ID" in annotation.columns else annotation.columns[0]
    annotation[id_col] = annotation[id_col].astype(str)
    return annotation.drop_duplicates(subset=id_col).set_index(id_col)


def _from_supplement(source: str, spec, gse, accession: str, platform: str, samples: list, cache: Path, log: AmbiguityLog) -> GeoDataset:
    """Dataset whose values come from supplementary count tables or CEL files."""
    from .supplement import load_cel, load_counts

    if source == "cel":
        expr, kind = load_cel(spec, gse, accession, samples, cache), "rma"
        annotation = _platform_annotation(gse, platform, log)
        log.add("load", f"Expression was recomputed from {expr.shape[1]} CEL files.", "RMA as in Bioconductor's affy package (background, quantile normalisation, median polish).", "low", None, "data")
    else:
        table = load_counts(spec, gse, accession, samples, cache, log)
        expr, annotation, kind = table.values, table.annotation, "counts" if table.is_counts else "normalised"
        if annotation is None:
            log.add("load", f"{table.source} identifies genes only by ID (e.g. {list(expr.index[:3])}).", "Features keep those IDs. Give genes.alias_file (ID, symbol) to compare with gene symbols from the paper.", "medium", None, "data")
    expr = expr[[c for c in expr.columns if c in samples]]
    if expr.shape[1] < len(samples):
        missing = [n for n in samples if n not in expr.columns]
        log.add("load", f"{len(missing)} sample(s) have no column in the expression table: {missing[:8]}.", "Dropped them from the analysis.", "medium", None, "data")
    first = lambda key: (gse.metadata.get(key) or [""])[0]  # noqa: E731
    return GeoDataset(accession, first("title"), first("summary"), platform, expr, _meta_from_gse(gse).loc[list(expr.columns)], annotation, kind)


def load_geo(spec: MethodsSpec, log: AmbiguityLog) -> GeoDataset:
    if spec.path("geo.matrix_path") is not None:
        return _load_matrix_dataset(spec, log)

    import GEOparse  # imported lazily so the rest of the package works without it

    accession = spec.get("geo.accession", "UNKNOWN")
    soft = spec.path("geo.soft_path")
    cache = spec.path("geo.cache_dir") or Path("geo_cache")
    wanted_source = spec.get("geo.source", "auto")
    if wanted_source not in {"auto", "submitted", "counts", "cel"}:
        raise ReproError(f"geo.source {wanted_source!r} must be auto, submitted, counts or cel.")
    try:
        if soft is not None:
            if not soft.exists():
                raise ReproError(f"geo.soft_path does not exist: {soft}")
            gse = GEOparse.get_GEO(filepath=str(soft), silent=True)
        else:
            if accession == "UNKNOWN":
                raise ReproError("Spec needs geo.accession or geo.soft_path.")
            cache.mkdir(parents=True, exist_ok=True)
            gse = GEOparse.get_GEO(geo=accession, destdir=str(cache), silent=True)
    except ReproError:
        raise
    except Exception as exc:  # network errors, malformed SOFT, ...
        raise ReproError(
            f"GEOparse could not load {accession}: {exc}. "
            "If this machine is offline, download the family SOFT file and set geo.soft_path."
        ) from exc

    if not gse.gsms:
        raise ReproError(f"GEO series {accession} contains no samples.")
    if accession == "UNKNOWN":
        accession = (gse.metadata.get("geo_accession") or [accession])[0]

    has_values = any(t is not None and not t.empty and {"ID_REF", "VALUE"} <= set(t.columns) for t in (g.table for g in gse.gsms.values()))
    source = wanted_source
    if source == "auto":
        source = "submitted" if has_values and not spec.get("geo.counts_file") else "counts"

    # ---- platform choice
    platform_of = {name: (gsm.metadata.get("platform_id") or [None])[0] for name, gsm in gse.gsms.items()}
    counts = Counter(platform_of.values())
    wanted = spec.get("geo.platform")
    if wanted is not None:
        if wanted not in counts:
            raise ReproError(f"geo.platform {wanted!r} not in {accession} (available: {dict(counts)}).")
        platform = wanted
    elif len(counts) > 1 and source == "counts":
        platform = " + ".join(sorted(str(p) for p in counts))  # one library may be split over sequencer models
    elif len(counts) > 1:
        platform = counts.most_common(1)[0][0]
        log.add(
            "load",
            f"{accession} has samples on several platforms ({dict(counts)}); the paper does not say which one feeds the figure.",
            f"Used {platform} (the most common one).",
            "high",
            None,
            "data",
            list(counts),
        )
    else:
        platform = next(iter(counts))

    # ---- expression matrix
    samples = [name for name in gse.gsms if wanted is None and source == "counts" or platform_of[name] == platform]
    if source != "submitted":
        return _from_supplement(source, spec, gse, accession, platform, samples, cache, log)
    columns: dict[str, pd.Series] = {}
    empty: list[str] = []
    dup_probes = 0
    for name, gsm in gse.gsms.items():
        if platform_of[name] != platform:
            continue
        table = gsm.table
        if table is None or table.empty or "ID_REF" not in table.columns or "VALUE" not in table.columns:
            empty.append(name)
            continue
        s = pd.to_numeric(table.set_index("ID_REF")["VALUE"], errors="coerce")
        s.index = s.index.astype(str)
        if s.index.has_duplicates:
            dup_probes += int(s.index.duplicated().sum())
            s = s[~s.index.duplicated(keep="first")]
        columns[name] = s
    if not columns:
        raise ReproError(
            f"No sample in {accession} carries an expression table (ID_REF/VALUE). "
            "Leave geo.source at auto (or set it to counts or cel) to use the supplementary files."
        )
    if empty:
        log.add("load", f"{len(empty)} sample(s) have no expression table: {empty[:8]}.", "Dropped them from the analysis.", "medium", None, "data")
    if dup_probes:
        log.add("load", f"Duplicate probe IDs inside a sample table ({dup_probes} rows).", "Kept the first occurrence.", "low", None, "data")
    expr = pd.DataFrame(columns)

    # ---- sample metadata
    meta = _meta_from_gse(gse).loc[list(expr.columns)]
    annotation = _platform_annotation(gse, platform, log)

    meta_get = lambda key: (gse.metadata.get(key) or [""])[0]  # noqa: E731
    return GeoDataset(
        accession=accession if accession != "UNKNOWN" else meta_get("geo_accession"),
        title=meta_get("title"),
        summary=meta_get("summary"),
        platform=platform,
        expr=expr,
        meta=meta,
        annotation=annotation,
    )


# --------------------------------------------------------------------------- probe -> gene
def _symbol_from_cell(value, column: str) -> tuple[str | None, bool]:
    """Return (first symbol or None, whether the probe mapped to several genes)."""
    if value is None or pd.isna(value):
        return None, False
    text = str(value).strip()
    if text in {"", "---", "NA", "nan", "None"}:
        return None, False
    entries = [e.strip() for e in re.split(r"\s*///\s*", text) if e.strip()]
    symbols = []
    for entry in entries:
        if "//" in entry:
            parts = [p.strip() for p in entry.split("//")]
            symbols.append(
                parts[1]
                if len(parts) > 1 and re.match(r"^(?:ENST|ENSMUST|OTTHUM|NM_|NR_|XM_|XR_|NP_|XP_|BC|AK|[A-Za-z]{1,2}_?)\d+", parts[0])
                else parts[0]
            )
        else:
            symbols.extend(s.strip() for s in re.split(r"\s*;\s*", entry) if s.strip())
    symbols = [s for s in symbols if s and s != "---"]
    if not symbols:
        return None, False
    return symbols[0], len(set(symbols)) > 1


def probe_to_gene(
    dataset: GeoDataset,
    gene_column: str | None,
    log: AmbiguityLog,
    alias: dict | None = None,
    multi_gene: str = "first",
) -> pd.Series | None:
    """Series mapping probe id -> gene symbol, or None when no usable annotation exists.

    Symbols are passed through genes.canon_symbol so spreadsheet-mangled and renamed symbols
    (1-Sep, SEPT2, MARCH1, ...) and any user alias file line up with the paper's gene names.
    """
    if multi_gene not in {"first", "drop"}:
        raise ReproError(f"preprocessing.multi_gene {multi_gene!r} must be 'first' or 'drop'.")
    ann = dataset.annotation
    if ann is None:
        if not alias:
            return None
        ids = dataset.expr.index.to_series()
        return ids.map(lambda s: canon_symbol(s, alias))
    lowered = {c.lower(): c for c in ann.columns}
    if gene_column:
        col = lowered.get(str(gene_column).lower())
        if col is None:
            raise ReproError(f"preprocessing.gene_column {gene_column!r} not in platform columns {list(ann.columns)}")
    else:
        col = next((lowered[c] for c in GENE_COLUMN_CANDIDATES if c in lowered), None)
        if col is None:
            log.add(
                "load",
                f"No recognisable gene-symbol column in the platform table (columns: {list(ann.columns)[:12]}).",
                "Features stay as probe IDs.",
                "high",
                "preprocessing.gene_column",
                "data",
                list(ann.columns)[:6],
            )
            return None
        matching = [c for c in GENE_COLUMN_CANDIDATES if c in lowered]
        if len(matching) > 1:
            log.add(
                "load",
                f"Several columns could hold gene symbols: {[lowered[c] for c in matching]}.",
                f"Used '{col}'; pin preprocessing.gene_column to override.",
                "low",
                "preprocessing.gene_column",
                "data",
                [lowered[c] for c in matching],
            )
    parsed = ann[col].map(lambda v: _symbol_from_cell(v, col))
    symbols = parsed.map(lambda t: t[0])
    multi = parsed.map(lambda t: t[1])
    n_blank = int(symbols.isna().sum())
    n_multi = int(multi.sum())
    if n_blank:
        log.add("load", f"{n_blank} of {len(ann)} probes have no gene symbol.", "Dropped them.", "low", None, "data")
    if n_multi:
        if multi_gene == "drop":
            symbols = symbols.mask(multi)
            resolution = "Dropped multi-gene probes."
        else:
            resolution = "Assigned each such probe to its first listed gene."
        log.add(
            "load",
            f"{n_multi} probes map to more than one gene (e.g. 'A /// B').",
            resolution,
            "medium",
            "preprocessing.multi_gene",
            "data",
            ["first", "drop"],
        )
    symbols = symbols.dropna()
    fixed = symbols.map(lambda s: canon_symbol(s, alias))
    changed = symbols[fixed != symbols]
    if len(changed):
        examples = sorted({f"{a} -> {b}" for a, b in zip(changed, fixed[changed.index])})[:5]
        log.add(
            "load",
            f"{len(changed)} probes carry gene symbols that were rewritten to current names (e.g. {examples}).",
            "Used the rewritten symbols. Spreadsheet-mangled symbols (1-Sep) and old family names (SEPT2) otherwise fail to match the paper's gene list.",
            "low",
            "preprocessing.gene_column",
            "data",
        )
    return fixed
