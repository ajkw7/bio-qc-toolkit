"""Affymetrix CEL (v3 ASCII, v4 binary XDA, Calvin/Command Console) and CDF (ASCII, XDA) readers, and RMA.

RMA follows Bioconductor's affy package step by step (background model, quantile normalisation, median polish);
validation/compare_with_affy.py checks the two against each other on real arrays.
"""
from __future__ import annotations

import gzip
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .errors import ReproError
from .stats import quantile_normalize


@dataclass
class CelData:
    ncols: int
    nrows: int
    intensities: np.ndarray  # shape (nrows, ncols), float64
    source: str


def _open_bytes(path: Path) -> bytes:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rb") as fh:
            return fh.read()
    return path.read_bytes()


def read_cel(path: Path | str) -> CelData:
    """Read an Affymetrix CEL v3 (ASCII) or CEL v4 (Binary XDA) file (optionally `.gz`)."""
    p = Path(path)
    if not p.exists():
        raise ReproError(f"CEL file does not exist: {p}")
    raw = _open_bytes(p)
    if len(raw) >= 8:
        magic, version = struct.unpack_from("<ii", raw, 0)
        if magic == 64 and version == 4:
            return _parse_cel_v4(raw, p.name)
    if raw.startswith(b"\x3b"):
        return _parse_cel_calvin(raw, p.name)
    try:
        text = raw.decode("latin-1")
    except UnicodeDecodeError as exc:
        raise ReproError(f"Unable to decode CEL file {p.name}: {exc}") from exc
    if "[HEADER]" not in text or "[INTENSITY]" not in text:
        raise ReproError(f"Unrecognized CEL format in {p.name} (expected v3 ASCII or v4 XDA).")
    return _parse_cel_v3(text, p.name)


def _parse_cel_v3(text: str, name: str) -> CelData:
    ncols = nrows = 0
    in_header = False
    in_intensity = False
    cells: list[tuple[int, int, float]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            sec = s[1:-1].upper()
            in_header = sec == "HEADER"
            in_intensity = sec == "INTENSITY"
            continue
        if in_header:
            if s.startswith("Cols="):
                ncols = int(s.split("=", 1)[1].strip())
            elif s.startswith("Rows="):
                nrows = int(s.split("=", 1)[1].strip())
        elif in_intensity:
            if s.startswith("NumberCells=") or s.startswith("CellHeader="):
                continue
            parts = s.split()
            if len(parts) >= 3:
                try:
                    x, y, mean_v = int(parts[0]), int(parts[1]), float(parts[2])
                except ValueError:
                    continue
                cells.append((x, y, mean_v))
    if ncols <= 0 or nrows <= 0:
        raise ReproError(f"CEL v3 header missing Cols/Rows in {name}")
    mat = np.full((nrows, ncols), np.nan, dtype=float)
    for x, y, val in cells:
        if 0 <= x < ncols and 0 <= y < nrows:
            mat[y, x] = val
    return CelData(ncols=ncols, nrows=nrows, intensities=mat, source=name)


def _parse_cel_v4(raw: bytes, name: str) -> CelData:
    if len(raw) < 20:
        raise ReproError(f"Truncated CEL v4 header in {name}")
    _magic, _version, ncols, nrows, ncells = struct.unpack_from("<iiiii", raw, 0)
    if ncols <= 0 or nrows <= 0 or ncells != ncols * nrows:
        raise ReproError(f"Invalid CEL v4 dimensions in {name}: {ncols}x{nrows} ({ncells} cells)")
    offset = 20
    if offset + 4 > len(raw):
        raise ReproError(f"Truncated CEL v4 header length in {name}")
    (hdr_len,) = struct.unpack_from("<i", raw, offset)
    offset += 4 + max(0, hdr_len)
    for _ in range(2):
        # Skip algorithm name and algorithm parameters length-prefixed strings.
        if offset + 4 > len(raw):
            raise ReproError(f"Truncated CEL v4 metadata string in {name}")
        (slen,) = struct.unpack_from("<i", raw, offset)
        offset += 4 + max(0, slen)
    # CellMargin (int32), nOutliers (uint32), nMasked (uint32), nSubGrids (int32)
    offset += 16
    cell_dtype = np.dtype([("mean", "<f4"), ("stdv", "<f4"), ("npixels", "<i2")])
    needed = ncells * cell_dtype.itemsize
    if offset + needed > len(raw):
        raise ReproError(f"Truncated CEL v4 intensity table in {name}")
    arr = np.frombuffer(raw, dtype=cell_dtype, count=ncells, offset=offset)
    mat = arr["mean"].astype(float).reshape((nrows, ncols))
    return CelData(ncols=ncols, nrows=nrows, intensities=mat, source=name)


class _Calvin:
    """Cursor over the big-endian Command Console ("Calvin") generic file format."""

    def __init__(self, raw: bytes, pos: int = 0):
        self.raw, self.pos = raw, pos

    def num(self, fmt: str):
        (v,) = struct.unpack_from(">" + fmt, self.raw, self.pos)
        self.pos += struct.calcsize(">" + fmt)
        return v

    def blob(self) -> bytes:
        n = self.num("i")
        if n < 0 or self.pos + n > len(self.raw):
            raise struct.error("string runs past the end of the file")
        self.pos += n
        return self.raw[self.pos - n : self.pos]

    def wide(self) -> str:
        n = 2 * self.num("i")
        if n < 0 or self.pos + n > len(self.raw):
            raise struct.error("string runs past the end of the file")
        self.pos += n
        return self.raw[self.pos - n : self.pos].decode("utf-16-be")

    def params(self) -> dict[str, bytes]:
        out = {}
        for _ in range(self.num("i")):
            name, value = self.wide(), self.blob()
            self.wide()  # MIME type
            out[name] = value
        return out


def _parse_cel_calvin(raw: bytes, name: str) -> CelData:
    try:
        cur = _Calvin(raw, 2)
        cur.num("i")  # number of data groups
        first_group = cur.num("I")
        cur.blob(), cur.blob(), cur.wide(), cur.wide()  # data type, file id, creation time, locale
        params = cur.params()
        ncols = struct.unpack_from(">i", params["affymetrix-cel-cols"])[0]
        nrows = struct.unpack_from(">i", params["affymetrix-cel-rows"])[0]
        group = _Calvin(raw, first_group)
        group.num("I")
        next_set, n_sets = group.num("I"), group.num("i")
        for _ in range(n_sets):
            ds = _Calvin(raw, next_set)
            data_pos, next_set, set_name = ds.num("I"), ds.num("I"), ds.wide()
            if set_name != "Intensity":
                continue
            ds.params()
            columns = [(ds.wide(), ds.num("b"), ds.num("i")) for _ in range(ds.num("I"))]
            n = ds.num("I")
            if len(columns) != 1 or columns[0][2] != 4 or n != ncols * nrows:
                raise ReproError(f"Unexpected intensity table in Command Console CEL file {name}.")
            values = np.frombuffer(raw, dtype=">f4", count=n, offset=data_pos).astype(float)
            return CelData(ncols=ncols, nrows=nrows, intensities=values.reshape(nrows, ncols), source=name)
    except (struct.error, KeyError, ValueError) as exc:
        raise ReproError(f"Damaged or unsupported Command Console CEL file {name}: {exc!r}") from exc
    raise ReproError(f"No intensity table in Command Console CEL file {name}.")


def read_probe_map(path: Path | str) -> dict[str, list[tuple[int, int]]]:
    """Read a probeset -> list of PM `(x, y)` coordinates from a CSV/TSV or ASCII CDF file."""
    p = Path(path)
    if not p.exists():
        raise ReproError(f"CDF / probe-map file does not exist: {p}")
    raw = _open_bytes(p)
    if len(raw) >= 8:
        magic, _ver = struct.unpack_from("<ii", raw, 0)
        if magic == 67:
            return _parse_xda_cdf(raw, p.name)
    text = raw.decode("latin-1")
    if p.name.lower().endswith((".cdf", ".cdf.gz")) or "[CDF]" in text:
        return _parse_ascii_cdf(text)
    df = pd.read_csv(p, sep=None, engine="python")
    cols = {c.lower().strip(): c for c in df.columns}
    if not {"probeset_id", "x", "y"}.issubset(cols):
        raise ReproError("Probe map must contain columns: probeset_id, x, y (optional: is_pm)")
    out: dict[str, list[tuple[int, int]]] = {}
    is_pm_col = cols.get("is_pm")
    for row in df.itertuples(index=False):
        rd = row._asdict()
        if is_pm_col is not None and not bool(rd[is_pm_col]):
            continue
        ps = str(rd[cols["probeset_id"]])
        out.setdefault(ps, []).append((int(rd[cols["x"]]), int(rd[cols["y"]])))
    return out


def _is_pm(probe_base: str, target_base: str) -> bool:
    """A perfect-match probe is complementary to its target at the interrogated base; a mismatch probe is not."""
    return {probe_base.upper(), target_base.upper()} in ({"A", "T"}, {"C", "G"})


def _parse_ascii_cdf(text: str) -> dict[str, list[tuple[int, int]]]:
    """Perfect-match probe positions per probeset from an ASCII CDF (`[UnitN_BlockM]` sections)."""
    out: dict[str, list[tuple[int, int]]] = {}
    in_block = False
    name = ""
    fields: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_block = bool(re.match(r"^\[Unit\d+_Block\d+\]$", s, re.I))
            name = ""
            continue
        if not in_block or "=" not in s:
            continue
        key, value = s.split("=", 1)
        if key == "Name":
            name = value.strip()
        elif key == "CellHeader":
            fields = [f.strip().upper() for f in value.split("\t")]
        elif name and re.match(r"^Cell\d+$", key):
            cell = dict(zip(fields, value.split("\t")))
            if _is_pm(cell.get("PBASE", ""), cell.get("TBASE", "")):
                out.setdefault(name, []).append((int(cell["X"]), int(cell["Y"])))
    if not out:
        raise ReproError("ASCII CDF contained no usable probesets.")
    return out


def _parse_xda_cdf(raw: bytes, name: str) -> dict[str, list[tuple[int, int]]]:
    """Perfect-match probe positions per probeset from a binary (XDA) CDF; expression units only."""
    out: dict[str, list[tuple[int, int]]] = {}
    cell = np.dtype([("atom", "<i4"), ("x", "<u2"), ("y", "<u2"), ("index", "<i4"), ("pbase", "S1"), ("tbase", "S1")])
    try:
        _magic, _version, _cols, _rows, n_units, n_qc, ref_len = struct.unpack_from("<iiHHiii", raw, 0)
        pos = 24 + ref_len + 64 * n_units + 4 * n_qc  # header, reference sequence, unit names, QC unit offsets
        for start in struct.unpack_from(f"<{n_units}i", raw, pos):
            unit_type, _direction, _atoms, n_blocks = struct.unpack_from("<HBii", raw, start)
            if unit_type != 1:
                continue
            at = start + 20
            for _ in range(n_blocks):
                _n_atoms, n_cells = struct.unpack_from("<ii", raw, at)
                block = raw[at + 18 : at + 82].split(b"\0", 1)[0].decode("latin-1")
                cells = np.frombuffer(raw, dtype=cell, count=n_cells, offset=at + 82)
                at += 82 + n_cells * cell.itemsize
                xy = [(int(c["x"]), int(c["y"])) for c in cells if _is_pm(c["pbase"].decode("latin-1"), c["tbase"].decode("latin-1"))]
                if xy:
                    out.setdefault(block, []).extend(xy)
    except (struct.error, ValueError) as exc:
        raise ReproError(f"Damaged or unsupported binary CDF {name}: {exc}") from exc
    if not out:
        raise ReproError(f"Binary CDF {name} contained no expression probesets.")
    return out


def _density_mode(x: np.ndarray, n: int = 2**14) -> float:
    """Location of the maximum of R's `density(x, kernel = "epanechnikov", n = n)`."""
    q75, q25 = np.percentile(x, [75, 25])
    sd = float(np.std(x, ddof=1))
    spread = min(sd, (q75 - q25) / 1.34) or sd or 1.0
    bw = 0.9 * spread * len(x) ** -0.2
    lo, up = float(x.min()) - 7 * bw, float(x.max()) + 7 * bw
    # linear binning of the data onto a grid of n points, padded to 2n for the circular convolution
    delta = (up - lo) / (n - 1)
    at = (x - lo) / delta
    ix = np.floor(at).astype(int)
    frac = at - ix
    mass = np.bincount(ix, 1 - frac, 2 * n) + np.bincount(ix + 1, frac, 2 * n)
    dist = np.linspace(0, 2 * (up - lo), 2 * n)
    dist[n + 1 :] = -dist[n - 1 : 0 : -1]
    a = bw * np.sqrt(5)
    u = np.abs(dist)
    kernel = np.where(u < a, 0.75 * (1 - (u / a) ** 2) / a, 0.0)
    dens = np.fft.irfft(np.fft.rfft(mass) * np.conj(np.fft.rfft(kernel)), 2 * n)[:n]
    grid = np.linspace(float(x.min()) - 3 * bw, float(x.max()) + 3 * bw, n)
    return float(grid[int(np.argmax(np.interp(grid, np.linspace(lo, up, n), np.maximum(dens, 0))))])


def rma_bg_correct(pm: np.ndarray) -> np.ndarray:
    """RMA background correction per array: normal background plus exponential signal (affy's `bg.adjust`)."""
    out = np.empty_like(pm, dtype=float)
    for j in range(pm.shape[1]):
        x = np.asarray(pm[:, j], dtype=float)
        v = x[np.isfinite(x)]
        if v.size < 10 or np.ptp(v) == 0:
            out[:, j] = np.maximum(x, 1e-6)
            continue
        mu = _density_mode(v)
        low = v[v < mu]
        mu = _density_mode(low) if low.size >= 10 else mu
        low = v[v < mu] - mu
        sigma = float(np.sqrt((low**2).sum() / max(low.size - 1, 1)) * np.sqrt(2)) if low.size >= 2 else 0.0
        sigma = max(sigma, 1e-3)
        above = v[v > mu] - mu
        mean_signal = _density_mode(above) if above.size >= 10 else float(np.std(v))
        alpha = 1.0 / max(mean_signal, 1e-3)
        a = x - mu - alpha * sigma**2
        z = a / sigma
        # phi(z) / Phi(z) in log space, so very dark probes do not become 0 / 0
        out[:, j] = np.maximum(a + sigma * np.exp(norm.logpdf(z) - norm.logcdf(z)), 1e-6)
    return out


def median_polish(mat: np.ndarray, max_iter: int = 10, tol: float = 0.01) -> np.ndarray:
    """Tukey median polish of log2 probes x samples -> expression per sample, as affy runs it.

    Also accepts a stack of equally sized probesets (probesets x probes x samples), which is what makes a whole
    array affordable; every probeset stops at its own convergence, exactly as if it were polished alone.
    """
    r = np.array(mat, dtype=float)
    single = r.ndim == 2
    r = r[None] if single else r
    n_sets, n_rows, n_cols = r.shape
    if n_rows == 0 or n_cols == 0:
        return np.zeros(n_cols) if single else np.zeros((n_sets, n_cols))
    col = np.zeros((n_sets, n_cols))
    row = np.zeros((n_sets, n_rows))
    overall = np.zeros(n_sets)
    old = np.zeros(n_sets)
    live = np.arange(n_sets)
    has_nan = bool(np.isnan(r).any())
    median = (lambda a, axis: np.nan_to_num(np.nanmedian(a, axis=axis))) if has_nan else np.median
    for _ in range(max_iter):
        z = r[live]
        d = median(z, 2)
        z = z - d[:, :, None]
        row[live] += d
        shift = median(col[live], 1)
        col[live] -= shift[:, None]
        overall[live] += shift
        d = median(z, 1)
        z = z - d[:, None, :]
        col[live] += d
        shift = median(row[live], 1)
        row[live] -= shift[:, None]
        overall[live] += shift
        r[live] = z
        new = np.nansum(np.abs(z), axis=(1, 2))
        done = (new == 0) | (np.abs(new - old[live]) < tol * new)
        old[live] = new
        live = live[~done]
        if live.size == 0:
            break
    out = overall[:, None] + col
    return out[0] if single else out


def rma(
    pm_matrix: np.ndarray,
    probeset_ids: np.ndarray,
    sample_names: list[str],
) -> pd.DataFrame:
    """Run RMA (background correct -> quantile normalize -> log2 -> median polish)."""
    qn = quantile_normalize(pd.DataFrame(rma_bg_correct(pm_matrix), columns=sample_names), ties="midrank")
    log_pm = np.log2(np.maximum(qn.to_numpy(dtype=float), 1e-6))

    codes, names = pd.factorize(np.asarray(probeset_ids, dtype=object))
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    expr = np.empty((len(names), len(sample_names)), dtype=float)
    for size in np.unique(sizes):
        sets = np.flatnonzero(sizes == size)
        rows = order[starts[sets][:, None] + np.arange(size)]
        expr[sets] = median_polish(log_pm[rows])
    return pd.DataFrame(expr, index=[str(n) for n in names], columns=sample_names)


def load_cel_expression(
    cel_dir: Path | str,
    cdf_path: Path | str,
) -> pd.DataFrame:
    """Load all `.CEL`/`.CEL.gz` files in `cel_dir` and summarize them via RMA."""
    d = Path(cel_dir)
    if not d.exists() or not d.is_dir():
        raise ReproError(f"geo.cel_dir does not exist or is not a directory: {d}")
    cel_files = sorted(
        p for p in d.iterdir()
        if p.is_file() and (p.name.lower().endswith(".cel") or p.name.lower().endswith(".cel.gz"))
    )
    if len(cel_files) < 2:
        raise ReproError(f"geo.cel_dir must contain at least 2 CEL files (found {len(cel_files)})")
    pmap = read_probe_map(cdf_path)
    names = [re.sub(r"\.cel(\.gz)?$", "", p.name, flags=re.I) for p in cel_files]

    probeset_ids = np.repeat(np.array(list(pmap), dtype=object), [len(v) for v in pmap.values()])
    coords = np.array([xy for v in pmap.values() for xy in v], dtype=int).reshape(-1, 2)
    if not len(coords):
        raise ReproError("No PM probe coordinates loaded from cdf_path.")

    columns, shape = [], None
    for path in cel_files:
        cel = read_cel(path)
        if shape is None:
            shape = (cel.nrows, cel.ncols)
            if coords[:, 0].max() >= cel.ncols or coords[:, 1].max() >= cel.nrows:
                raise ReproError(f"geo.cdf_path describes a larger array than {path.name} ({cel.ncols} x {cel.nrows}): wrong CDF for this platform.")
        elif shape != (cel.nrows, cel.ncols):
            raise ReproError(f"{path.name} is a different array type from {cel_files[0].name} ({cel.ncols} x {cel.nrows} cells).")
        columns.append(cel.intensities[coords[:, 1], coords[:, 0]])
    return rma(np.column_stack(columns), probeset_ids, names)
