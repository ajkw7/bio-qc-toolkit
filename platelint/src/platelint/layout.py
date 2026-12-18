"""Layout suggestion: simulated annealing towards a balanced, de-clustered randomised layout."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import PlateFormat, all_wells, neighbour_edges, parse_well, well_name
from .io import canonical_role


def infer_role(name: str) -> str:
    n = name.lower()
    if re.match(r"^(neg|vehicle|dmso|untreated|ctrl[-_]?neg)", n):
        return "neg"
    if re.match(r"^(pos|ctrl[-_]?pos)", n):
        return "pos"
    if re.match(r"^(blank|media|empty)", n):
        return "blank"
    return "sample"


def parse_counts(spec: str) -> dict[str, int]:
    """'A:6,B:6,NEG:8' -> {'A': 6, 'B': 6, 'NEG': 8}"""
    out = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        name, _, n = part.partition(":")
        out[name.strip()] = int(n)
    return out


def parse_wells(spec: str) -> list[str]:
    """'A01,H12' -> ['A01', 'H12']"""
    return [w.strip() for w in spec.split(",") if w.strip()]


def parse_fixed(spec: str) -> dict[str, str]:
    """'A01:BLANK,H12:POS' -> {'A01': 'BLANK', 'H12': 'POS'}"""
    out = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        well, _, cond = part.partition(":")
        out[well.strip()] = cond.strip()
    return out


def optimise_layout(counts: dict[str, int], size: int = 96, buffer_edge: bool = False,
                    fixed: dict[str, str] | None = None, exclude: list[str] | None = None,
                    roles: dict[str, str] | None = None,
                    iterations: int | None = None, seed: int = 0, control_weight: float = 3.0,
                    adjacency_weight: float = 2.0, return_history: bool = False):
    """Place conditions on a plate so that every condition is spread evenly over rows, columns, quadrants,
    interleaved sub-grids and the edge ring, and identical conditions do not touch.

    counts        {condition: n_replicates}; names starting NEG/POS/VEHICLE/... are treated as controls and
                  weighted more heavily unless explicit `roles` are provided.
    fixed         {"A01": "BLANK"}: wells pinned to a condition (they still count towards that condition's replicates
                  and towards the balance, but are never moved)
    exclude       ["H12"]: wells that must stay empty (damaged, reserved); labelled EXCLUDED
    roles         optional {condition: role} mapping to preserve non-standard control roles (e.g. {"CtrlA": "neg"})
    buffer_edge   leave the outer ring unused (label BUFFER: fill with water/media) - the standard remedy for
                  evaporation edge effects, at the cost of 36 of 96 / 76 of 384 wells.
    Unused wells are labelled BLANK and spread like any other condition (useful for background estimates).
    """
    if not counts:
        raise ValueError("counts must not be empty")
    for nm, c in counts.items():
        if int(c) <= 0:
            raise ValueError(f"condition {nm!r} must have positive replicate count, got {c}")

    rng = np.random.default_rng(seed)
    fmt = PlateFormat.from_size(size)
    wells = all_wells(fmt)
    excluded = set()
    for w in exclude or []:
        r_, c_ = parse_well(w)
        if not (0 <= r_ < fmt.n_rows and 0 <= c_ < fmt.n_cols):
            raise ValueError(f"excluded well {w!r} is outside {fmt.n_wells}-well ({fmt.n_rows}x{fmt.n_cols}) bounds")
        excluded.add(r_ * fmt.n_cols + c_)
    ok = np.ones(fmt.n_wells, bool)
    if buffer_edge:
        ok &= (wells["ring"] >= 1).to_numpy()
    ok[list(excluded)] = False
    usable = np.flatnonzero(ok)
    need = sum(counts.values())
    if need > len(usable):
        raise ValueError(f"{need} wells requested but only {len(usable)} usable"
                         + (" (outer ring reserved as buffer)" if buffer_edge else "")
                         + (f" ({len(excluded)} excluded)" if excluded else ""))
    names, cnt = list(counts), list(counts.values())
    leftover = len(usable) - need
    if leftover > 0:                      # unused wells become blanks, spread like any other condition
        if "BLANK" in names:
            cnt[names.index("BLANK")] += leftover
        else:
            names.append("BLANK"); cnt.append(leftover)
    cnt = np.array(cnt)
    pos_in_usable = {int(w): k for k, w in enumerate(usable)}
    fixed_codes: dict[int, int] = {}
    for w, cond in (fixed or {}).items():
        r_, c_ = parse_well(w)
        if not (0 <= r_ < fmt.n_rows and 0 <= c_ < fmt.n_cols):
            raise ValueError(f"fixed well {w!r} is outside {fmt.n_wells}-well ({fmt.n_rows}x{fmt.n_cols}) bounds")
        idx = r_ * fmt.n_cols + c_
        if idx not in pos_in_usable:
            raise ValueError(f"fixed well {w} is excluded, on the buffered edge ring or off the plate")
        if cond not in names:
            raise ValueError(f"fixed well {w}: condition {cond!r} is not in the design {names}")
        fixed_codes[pos_in_usable[idx]] = names.index(cond)
    pool = np.repeat(np.arange(len(names)), cnt)
    for code in fixed_codes.values():
        k = np.flatnonzero(pool == code)
        if not len(k):
            raise ValueError(f"more wells pinned to {names[code]!r} than its replicate count")
        pool = np.delete(pool, k[0])
    lab = np.zeros(len(usable), dtype=int)
    free = np.array([k for k in range(len(usable)) if k not in fixed_codes], dtype=int)
    for k, code in fixed_codes.items():
        lab[k] = code
    lab[free] = rng.permutation(pool)
    n, K = len(usable), len(names)
    cond_roles = {nm: (canonical_role(roles[nm]) if roles and nm in roles else infer_role(nm)) for nm in names}
    is_ctrl = np.array([cond_roles[nm] in ("neg", "pos", "control") for nm in names])
    is_blank = np.array([cond_roles[nm] == "blank" or nm == "BLANK" for nm in names])

    w = wells.iloc[usable].reset_index(drop=True)
    factors = [(w["row"], 1.0), (w["col"], 1.0), (w["quadrant"], 1.0), (w["subgrid"], 1.0)]
    if not buffer_edge:
        factors.append((w["is_edge"].astype(int), 2.0))
    gid, sizes, gweight, off = [], [], [], 0
    for f, wt in factors:
        codes, uniq = pd.factorize(f)
        gid.append(codes + off)
        sizes += list(np.bincount(codes))
        gweight += [wt] * len(uniq)
        off += len(uniq)
    gid = np.column_stack(gid)
    sizes, gweight = np.array(sizes, float), np.array(gweight)
    G = off
    E = sizes[:, None] * (cnt / n)[None, :]
    omega = np.where(is_ctrl, control_weight, 1.0)[None, :]
    Wt = gweight[:, None] * omega / E
    C = np.zeros((G, K))
    for t in range(gid.shape[1]):
        np.add.at(C, (gid[:, t], lab), 1)

    edges = neighbour_edges(w["row"].to_numpy(), w["col"].to_numpy())
    nbrs_raw: list[list[int]] = [[] for _ in range(n)]
    for a_idx, b_idx in edges:
        nbrs_raw[a_idx].append(int(b_idx))
        nbrs_raw[b_idx].append(int(a_idx))
    nbrs = [tuple(x) for x in nbrs_raw]

    eu, ev = edges[:, 0], edges[:, 1]
    cur_g = float((Wt * (C - E) ** 2).sum())
    cur_adj = float(((lab[eu] == lab[ev]) & ~is_blank[lab[eu]]).sum()) if len(edges) else 0.0
    cur_e = cur_g + adjacency_weight * cur_adj

    # Pre-convert to Python lists/tuples for O(1) scalar inner-loop updates
    gid_list = [tuple(int(x) for x in row) for row in gid]
    C_l = C.tolist()
    E_l = E.tolist()
    Wt_l = Wt.tolist()
    lab_l = lab.tolist()
    is_blank_l = is_blank.tolist()
    free_l = free.tolist()
    n_free = len(free_l)

    iterations = iterations or (30000 if size == 96 else 60000)
    t0, t1 = 1.0, 0.005
    log_ratio = math.log(t1 / t0)
    hist = [cur_e]
    best_e, best_lab = cur_e, lab_l.copy()
    if n_free >= 2:
        rand_ints = rng.integers(n_free, size=(iterations, 2)).tolist()
        rand_unif = rng.random(iterations).tolist()
        for it in range(iterations):
            T = t0 * math.exp(log_ratio * (it / iterations))
            ri, rj = rand_ints[it]
            i, j = free_l[ri], free_l[rj]
            a, b = lab_l[i], lab_l[j]
            if a == b:
                if it % 500 == 0:
                    hist.append(cur_e)
                continue
            d_g = 0.0
            gi_tup, gj_tup = gid_list[i], gid_list[j]
            for gi, gj in zip(gi_tup, gj_tup):
                if gi != gj:
                    ci, ei, wi = C_l[gi], E_l[gi], Wt_l[gi]
                    cj, ej, wj = C_l[gj], E_l[gj], Wt_l[gj]
                    d_g += (
                        wi[a] * (-2.0 * (ci[a] - ei[a]) + 1.0)
                        + wi[b] * (2.0 * (ci[b] - ei[b]) + 1.0)
                        + wj[a] * (2.0 * (cj[a] - ej[a]) + 1.0)
                        + wj[b] * (-2.0 * (cj[b] - ej[b]) + 1.0)
                    )
            d_adj = 0.0
            ba, bb = not is_blank_l[a], not is_blank_l[b]
            for u in nbrs[i]:
                if u != j:
                    lu = lab_l[u]
                    if lu == a and ba:
                        d_adj -= 1.0
                    elif lu == b and bb:
                        d_adj += 1.0
            for v in nbrs[j]:
                if v != i:
                    lv = lab_l[v]
                    if lv == b and bb:
                        d_adj -= 1.0
                    elif lv == a and ba:
                        d_adj += 1.0
            d = d_g + adjacency_weight * d_adj
            if d <= 0.0 or rand_unif[it] < math.exp(-d / T):
                for gi, gj in zip(gi_tup, gj_tup):
                    if gi != gj:
                        C_l[gi][a] -= 1.0; C_l[gi][b] += 1.0
                        C_l[gj][b] -= 1.0; C_l[gj][a] += 1.0
                lab_l[i], lab_l[j] = b, a
                cur_e += d
                if cur_e < best_e - 1e-9:
                    best_e = cur_e
                    best_lab = lab_l.copy()
            if it % 500 == 0:
                hist.append(cur_e)

    out = wells.copy()
    out["condition"] = "BUFFER" if buffer_edge else "EXCLUDED"
    if excluded:
        out.loc[list(excluded), "condition"] = "EXCLUDED"
    out.loc[usable, "condition"] = [names[k] for k in best_lab]
    out["role"] = out["condition"].map(lambda c: "buffer" if c in ("BUFFER", "EXCLUDED") else cond_roles.get(c, infer_role(c)))
    out.attrs["energy"] = best_e
    return (out, hist) if return_history else out


def optimise_layouts(counts: dict[str, int], n_plates: int, seed: int = 0, **kwargs) -> list[pd.DataFrame]:
    """One layout per plate, all different, so that positional bias cannot hit the same conditions on every plate."""
    layouts, seen = [], set()
    for k in range(n_plates):
        for attempt in range(8):
            lay = optimise_layout(counts, seed=seed + 1000 * k + attempt, **kwargs)
            sig = tuple(lay.sort_values(["row", "col"])["condition"])
            if sig not in seen:
                seen.add(sig)
                layouts.append(lay)
                break
        else:
            raise RuntimeError("could not generate distinct layouts; the design may be too small")
    return layouts


def optimise_strips(series: dict[str, int], steps: int, size: int = 96, axis: str = "col",
                    buffer_edge: bool = False, seed: int = 0) -> pd.DataFrame:
    """Place contiguous dilution-series strips along columns or rows, balanced across the plate.

    series   {series_name: n_replicates}
    steps    number of consecutive wells per strip (e.g. 8 for an 8-point serial dilution down a column)
    axis     'col' (vertical strips) or 'row' (horizontal strips)
    """
    if axis not in ("col", "row"):
        raise ValueError(f"axis must be 'col' or 'row', got {axis!r}")
    if steps < 2:
        raise ValueError(f"steps must be >= 2, got {steps}")
    if not series:
        raise ValueError("series must not be empty")
    for nm, c in series.items():
        if int(c) <= 0:
            raise ValueError(f"series {nm!r} must have positive replicate count, got {c}")

    fmt = PlateFormat.from_size(size)
    rows = list(range(1, fmt.n_rows - 1)) if buffer_edge else list(range(fmt.n_rows))
    cols = list(range(1, fmt.n_cols - 1)) if buffer_edge else list(range(fmt.n_cols))

    slots: list[list[tuple[int, int]]] = []
    if axis == "col":
        n_per = len(rows) // steps
        if n_per == 0:
            raise ValueError(f"{steps}-step column strip does not fit in {len(rows)} usable rows")
        for c_idx in cols:
            for s in range(n_per):
                r_slice = rows[s * steps:(s + 1) * steps]
                slots.append([(r_idx, c_idx) for r_idx in r_slice])
    else:
        n_per = len(cols) // steps
        if n_per == 0:
            raise ValueError(f"{steps}-step row strip does not fit in {len(cols)} usable columns")
        for r_idx in rows:
            for s in range(n_per):
                c_slice = cols[s * steps:(s + 1) * steps]
                slots.append([(r_idx, c_idx) for c_idx in c_slice])

    need = sum(series.values())
    if need > len(slots):
        raise ValueError(f"{need} strips requested but only {len(slots)} strip slots fit on plate")

    rng = np.random.default_rng(seed)
    names = list(series)
    cnt = list(series.values())
    if len(slots) > need:
        names.append("BLANK")
        cnt.append(len(slots) - need)
    pool = np.repeat(np.arange(len(names)), cnt)
    lab = rng.permutation(pool).tolist()

    # Light swap optimization over strip centroids to spread replicates across rows, columns, and edge
    slot_r = np.array([np.mean([r for r, _ in sl]) for sl in slots])
    slot_c = np.array([np.mean([c for _, c in sl]) for sl in slots])
    slot_edge = np.array([any(r in (0, fmt.n_rows - 1) or c in (0, fmt.n_cols - 1) for r, c in sl) for sl in slots], float)
    n_slots = len(slots)
    blank_code = names.index("BLANK") if "BLANK" in names else -1

    def score(assign: list[int]) -> float:
        s = 0.0
        for code in range(len(names)):
            if code == blank_code:
                continue
            idx = [k for k, v in enumerate(assign) if v == code]
            if len(idx) > 1:
                s += float(np.var(slot_r[idx]) + np.var(slot_c[idx]) + 2.0 * np.var(slot_edge[idx]))
        # Penalise identical adjacent strip slots
        for k in range(n_slots - 1):
            if assign[k] == assign[k + 1] and assign[k] != blank_code:
                s -= 2.0
        return s

    best_lab = lab.copy()
    best_sc = score(best_lab)
    if n_slots >= 2:
        for _ in range(min(2000, 200 * n_slots)):
            i, j = rng.integers(n_slots, size=2)
            if lab[i] == lab[j]:
                continue
            lab[i], lab[j] = lab[j], lab[i]
            sc = score(lab)
            if sc >= best_sc:
                best_sc = sc
                best_lab = lab.copy()
            else:
                lab[i], lab[j] = lab[j], lab[i]

    wells = all_wells(fmt)
    wells["condition"] = "BUFFER" if buffer_edge else "BLANK"
    wells["role"] = "buffer" if buffer_edge else "blank"
    wells["series"] = pd.Series(pd.NA, index=wells.index, dtype="object")
    wells["step"] = pd.Series(pd.NA, index=wells.index, dtype="Int64")

    pos_lookup = {(int(r), int(c)): idx for idx, (r, c) in enumerate(zip(wells["row"], wells["col"]))}
    for sl, code in zip(slots, best_lab):
        nm = names[code]
        if nm == "BLANK":
            for r_idx, c_idx in sl:
                w_idx = pos_lookup[(r_idx, c_idx)]
                wells.at[w_idx, "condition"] = "BLANK"
                wells.at[w_idx, "role"] = "blank"
        else:
            rl = infer_role(nm)
            for st_idx, (r_idx, c_idx) in enumerate(sl, start=1):
                w_idx = pos_lookup[(r_idx, c_idx)]
                wells.at[w_idx, "condition"] = f"{nm}_step{st_idx}"
                wells.at[w_idx, "role"] = rl
                wells.at[w_idx, "series"] = nm
                wells.at[w_idx, "step"] = st_idx
    return wells


def export_worklist(layout: pd.DataFrame, path: str | Path | None = None, fmt: str = "generic",
                    volume_ul: float = 50.0, plate_name: str = "Plate1") -> pd.DataFrame:
    """Export a liquid-handler picklist/worklist from a layout DataFrame."""
    if fmt not in ("generic", "opentrons", "echo"):
        raise ValueError(f"Unknown worklist format {fmt!r}; choose from 'generic', 'opentrons', 'echo'")
    live = layout[~layout["condition"].isin(["BUFFER", "EXCLUDED"])].sort_values(["row", "col"]).reset_index(drop=True)
    conds = list(dict.fromkeys(live["condition"].astype(str)))
    src_well_map = {c: well_name(i // 12, i % 12) for i, c in enumerate(conds)}

    if fmt == "generic":
        out = pd.DataFrame({
            "plate": plate_name,
            "dest_well": live["well"],
            "row": live["row"].astype(int) + 1,
            "col": live["col"].astype(int) + 1,
            "source": live["condition"].astype(str),
            "role": live["role"].astype(str) if "role" in live.columns else "sample",
            "volume_ul": float(volume_ul),
        })
    elif fmt == "opentrons":
        out = pd.DataFrame({
            "Source Well": live["condition"].astype(str).map(src_well_map),
            "Dest Plate": plate_name,
            "Dest Well": live["well"],
            "Transfer Volume": float(volume_ul),
            "Condition": live["condition"].astype(str),
        })
    else:  # echo (nanoliters)
        out = pd.DataFrame({
            "Source Plate Name": "Source1",
            "Source Well": live["condition"].astype(str).map(src_well_map),
            "Destination Plate Name": plate_name,
            "Destination Well": live["well"],
            "Transfer Volume": float(volume_ul) * 1000.0,
            "Sample Name": live["condition"].astype(str),
        })
    if path is not None:
        out.to_csv(path, index=False, encoding="utf-8")
    return out


def recommend(results, ctx, d: pd.DataFrame, fmt: PlateFormat) -> tuple[list[str], dict | None]:
    """Turn check results into concrete actions. Returns (advice lines, kwargs for a better layout or None)."""
    by = {r.name: r for r in results}
    bad = lambda n: n in by and by[n].status in ("warn", "fail")
    recs: list[str] = []
    want_layout = False
    buffer = False
    if bad("edge_effect"):
        e = by["edge_effect"].stats.get("edge_minus_interior_pct", 0)
        recs.append(("Edge effect (" + f"{e:+.0f}%" + "): keep the outer ring free of samples AND controls - fill it with water/media - "
                     "or use a humidity chamber / breathable seal and let the plate equilibrate to room temperature before "
                     "incubating. If edge wells must be used, spread every condition evenly over edge and interior."))
        buffer = by["edge_effect"].status == "fail"
        want_layout = True
    if bad("gradient"):
        recs.append("Plate-wide drift: randomise condition positions (and use a different randomisation on each plate) so the "
                    "drift becomes noise, not bias. Check incubator/reader temperature uniformity and dispensing order.")
        want_layout = True
    if bad("row_col_effect"):
        recs.append("A specific row or column is off: check the matching channel/tip of the multichannel pipette or dispenser "
                    "manifold, or a clogged nozzle. Rotate the plate 180 degrees between replicate plates.")
    if bad("interleave"):
        recs.append("Interleaved sub-grids differ: check tip alignment when stamping 96 -> 384 (or alternate-tip dispensing) and "
                    "randomise which sub-grid receives which condition.")
        want_layout = True
    if bad("hot_spot"):
        recs.append(f"Hot spot near {by['hot_spot'].stats.get('centre', '?')}: look for a bubble, uneven cell seeding, a thermal "
                    "block hot spot or a reader-optics artefact there; repeat that region on a fresh plate before trusting it.")
    if bad("spatial_clusters") and not bad("hot_spot"):
        recs.append("Localised patch/hot spot: inspect the residual heatmap for bubbles, uneven cell seeding, a thermal block "
                    "hot spot or a reader-optics artefact in that region.")
    if any(bad(n) for n in ("randomisation_position", "randomisation_clustering", "confounding")):
        recs.append("The condition layout is not random: use the suggested layout below (balanced across rows, columns, quadrants "
                    "and edge, with replicates kept apart). Generate a fresh layout for each plate.")
        want_layout = True
    if bad("control_placement"):
        recs.append("Controls: spread pos and neg controls over several rows and columns, interleaved with samples and not only "
                    "on the outer ring, so they can report - and correct for - position effects.")
        want_layout = True
    cq = by.get("control_quality")
    if cq is not None and cq.status in ("warn", "fail"):
        zp = cq.stats.get("z_prime", 1.0)
        if zp < 0.5:
            recs.append(f"Control separation is weak (Z'={zp:.2f}): an assay-window problem, not only a layout problem - "
                        "check reagent, cell density and signal window.")
        if "trend with" in cq.summary:
            recs.append("Control values trend with plate position, which independently confirms a positional bias: "
                        "normalise per plate only after the layout is randomised, so controls span the whole plate.")
            want_layout = True
    kwargs = None
    if want_layout and "condition" in d.columns and d["condition"].nunique() >= 2:
        counts = d["condition"].dropna().astype(str).value_counts().to_dict()
        role_map = None
        if "role" in d.columns:
            sub = d[d["condition"].notna()].copy()
            sub["_crole"] = canonical_role(sub["role"])
            role_map = sub.groupby(sub["condition"].astype(str))["_crole"].agg(lambda s: s.mode().iloc[0]).to_dict()
        interior = int((fmt.n_rows - 2) * (fmt.n_cols - 2))
        if buffer and sum(counts.values()) > interior:
            buffer = False
            recs.append("Note: the design has too many wells to leave the outer ring empty; the suggested layout spreads each "
                        "condition across the edge instead.")
        kwargs = {"counts": counts, "size": fmt.n_wells, "buffer_edge": buffer}
        if role_map:
            kwargs["roles"] = role_map
    return recs, kwargs


def suggest_for_report(report, seed: int = 0):
    """Build the suggested layout for a PlateReport (None if it has no condition labels) and score it."""
    from .checks import Thresholds, check_controls, check_randomisation
    if not report.layout_request:
        return None, []
    new = optimise_layout(**report.layout_request, seed=seed)
    live = new[~new["condition"].isin(["BUFFER", "EXCLUDED"])].reset_index(drop=True)
    th = Thresholds()
    rng = np.random.default_rng(th.seed)
    results = check_randomisation(live, th, rng) + check_controls(live.drop(columns=["value"], errors="ignore"), th, False, rng)
    return new, results
