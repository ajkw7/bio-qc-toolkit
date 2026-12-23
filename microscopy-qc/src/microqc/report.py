"""Write the CSV and a self-contained interactive HTML report."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

CSV_COLS_FIRST = [
    "path",
    "group",
    "series",
    "channel",
    "well",
    "group_n",
    "overall_score",
    "blur_score",
    "illumination_score",
    "staining_score",
    "staining_driver",
    "flags",
    "flagged",
    "clip_frac_hi",
    "clip_frac_lo",
    "error",
]


def write_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.drop(columns=["thumb", "_illum_coef", "_float_scale"], errors="ignore")
    first = [c for c in CSV_COLS_FIRST if c in out.columns]
    out = out[first + [c for c in out.columns if c not in first]]
    out.round(5).to_csv(path, index=False)


def _color(score) -> str:
    if pd.isna(score):
        return "#e5e7eb"
    s = float(score)
    hue = max(0.0, min(120.0, (s - 20) * 1.5))  # 20 -> red, 100 -> green
    return f"hsl({hue:.0f} 65% 80%)"


def _cell(score, extra: str = "", title: str = "") -> str:
    t_attr = f' title="{html.escape(title)}"' if title else ""
    if pd.isna(score):
        return f'<td class="na" data-v="-1"{t_attr}>n/a</td>'
    return (
        f'<td style="background:{_color(score)}" data-v="{float(score):.2f}"{t_attr}>'
        f"{float(score):.0f}{extra}</td>"
    )


def _fmt_score(val) -> str:
    return "n/a" if pd.isna(val) else f"{float(val):.0f}"


def _heatmaps(df: pd.DataFrame) -> str:
    """One plate-style grid per group (mean score per well), if wells were parsed."""
    if "well" not in df or df["well"].notna().sum() == 0:
        return ""
    blocks = []
    for name, g in df.groupby("group", sort=False):
        g = g[g["well"].notna()]
        if g["well"].nunique() < 4:
            continue
        rows = g["well"].str[0]
        cols = g["well"].str[1:].astype(int)
        n_rows = max(8, ord(rows.max()) - ord("A") + 1)
        n_cols = max(12, int(cols.max()))
        if n_cols > 48:
            continue
        agg = g.assign(r=rows, c=cols).groupby(["r", "c"]).agg(
            overall=("overall_score", "mean"),
            blur=("blur_score", "mean"),
            illumination=("illumination_score", "mean"),
            staining=("staining_score", "mean"),
            n=("path", "size"),
            flagged=("flagged", "any"),
        )
        trs = ['<tr><th></th>' + "".join(f"<th>{c}</th>" for c in range(1, n_cols + 1)) + "</tr>"]
        for i in range(n_rows):
            letter = chr(ord("A") + i)
            tds = []
            for c in range(1, n_cols + 1):
                if (letter, c) in agg.index:
                    a = agg.loc[(letter, c)]
                    well_id = f"{letter}{c:02d}"
                    cls = ' class="flag well-cell"' if a["flagged"] else ' class="well-cell"'
                    ov = "" if pd.isna(a["overall"]) else f"{a['overall']:.2f}"
                    bl = "" if pd.isna(a["blur"]) else f"{a['blur']:.2f}"
                    il = "" if pd.isna(a["illumination"]) else f"{a['illumination']:.2f}"
                    st = "" if pd.isna(a["staining"]) else f"{a['staining']:.2f}"
                    tds.append(
                        f'<td{cls} style="background:{_color(a["overall"])}" '
                        f'data-well="{well_id}" data-group="{html.escape(str(name))}" '
                        f'data-overall="{ov}" data-blur="{bl}" data-illumination="{il}" data-staining="{st}" '
                        f'data-n="{int(a["n"])}" '
                        f'title="{well_id}: {_fmt_score(a["overall"])} ({int(a["n"])} images)"></td>'
                    )
                else:
                    tds.append('<td class="empty"></td>')
            trs.append(f"<tr><th>{letter}</th>{''.join(tds)}</tr>")
        blocks.append(
            f"<h3>{html.escape(str(name))}</h3><div class='scroll'><table class='plate'>{''.join(trs)}</table></div>"
        )
    if not blocks:
        return ""
    switcher = (
        '<div class="bar plate-controls">'
        '<span class="muted">metric:</span> '
        '<button type="button" class="m-btn active" data-metric="overall">Overall</button>'
        '<button type="button" class="m-btn" data-metric="blur">Blur</button>'
        '<button type="button" class="m-btn" data-metric="illumination">Illumination</button>'
        '<button type="button" class="m-btn" data-metric="staining">Staining</button>'
        '<span id="well-filter-badge" class="badge" style="display:none"></span>'
        "</div>"
    )
    return (
        "<h2>Plate view</h2>"
        "<div class='muted'>mean score per well; outlined wells contain a flagged image; click a well to filter</div>"
        + switcher
        + "".join(blocks)
    )


def _flatfield_gallery(flatfield_previews: Optional[Dict[str, Dict[str, object]]]) -> str:
    if not flatfield_previews:
        return ""
    cards = []
    for group, info in flatfield_previews.items():
        b64 = info.get("b64", "")
        if not b64:
            continue
        lo = info.get("min", 0.0)
        hi = info.get("max", 1.0)
        fname = html.escape(str(info.get("path", "")))
        cards.append(
            f'<div class="ff-card">'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(str(group))}">'
            f'<div class="ff-cap"><strong>{html.escape(str(group))}</strong><br>'
            f'<span class="muted">{lo:.2f}–{hi:.2f} &middot; {fname}</span></div></div>'
        )
    if not cards:
        return ""
    return f"<h2>Flat-fields</h2><div class='ff-grid'>{''.join(cards)}</div>"


def write_html(
    df: pd.DataFrame,
    path: Path,
    title: str = "microqc report",
    flag_below: float = 50.0,
    flatfield_previews: Optional[Dict[str, Dict[str, object]]] = None,
) -> None:
    n = len(df)
    n_flag = int(df["flagged"].sum())
    groups = df.groupby("group", sort=False)

    summary = []
    group_names = []
    for name, g in groups:
        group_names.append(str(name))
        flags = g["flags"].str.split(",").explode()
        counts = {
            k: int((flags == k).sum())
            for k in ("blur", "illumination", "staining", "saturation", "underexposed", "error")
        }
        med = g["overall_score"].median()
        med_str = "n/a" if pd.isna(med) else f"{med:.0f}"
        summary.append(
            f"<tr><td>{html.escape(str(name))}</td><td>{len(g)}</td><td>{int(g['flagged'].sum())}</td>"
            + "".join(f"<td>{counts[k]}</td>" for k in counts)
            + f"<td>{med_str}</td></tr>"
        )

    rows = []
    for _, r in df.sort_values("overall_score", na_position="first").iterrows():
        has_thumb = isinstance(r.get("thumb"), str) and bool(r["thumb"])
        thumb = (
            f'<img src="data:image/jpeg;base64,{r["thumb"]}" alt="" class="thumb-img">'
            if has_thumb
            else ""
        )
        raw_flags = str(r["flags"])
        flags_html = "".join(f'<span class="tag">{html.escape(f)}</span>' for f in raw_flags.split(",") if f)
        err = f'<div class="err">{html.escape(str(r["error"]))}</div>' if isinstance(r["error"], str) else ""
        well_val = str(r["well"]) if isinstance(r.get("well"), str) else ""
        well = f" &middot; {html.escape(well_val)}" if well_val else ""
        ch_val = f" &middot; ch{int(r['channel'])}" if "channel" in r and pd.notna(r.get("channel")) else ""
        se_val = f" &middot; series {int(r['series'])}" if "series" in r and pd.notna(r.get("series")) else ""
        name = html.escape(Path(r["path"]).name)
        grp = str(r["group"])

        driver = r.get("staining_driver")
        driver_str = driver if isinstance(driver, str) else ""
        st_z = r.get("staining_z")
        stain_extra = ""
        stain_title = ""
        if driver_str:
            arrow = "↓" if pd.notna(st_z) and float(st_z) < 0 else "↑"
            stain_title = f"{driver_str} ({arrow} z={float(st_z):+.2f})" if pd.notna(st_z) else driver_str
            if "staining" in raw_flags.split(","):
                stain_extra = f"<div class='drv'>{html.escape(driver_str)} {arrow}</div>"

        rows.append(
            f'<tr data-flagged="{int(bool(r["flagged"]))}" data-group="{html.escape(grp)}" '
            f'data-well="{html.escape(well_val)}" data-flags="{html.escape(raw_flags)}" '
            f'data-search="{html.escape((name + " " + grp + " " + well_val + " " + raw_flags + " " + driver_str).lower())}">'
            f"<td class='thumb'>{thumb}</td>"
            f"<td class='name' data-v=\"{name.lower()}\">{name}<div class='sub'>{html.escape(grp)}{se_val}{ch_val}{well}</div>{err}</td>"
            f"{_cell(r['overall_score'])}{_cell(r['blur_score'])}{_cell(r['illumination_score'])}"
            f"{_cell(r['staining_score'], extra=stain_extra, title=stain_title)}"
            f'<td data-v="{html.escape(raw_flags)}">{flags_html}</td></tr>'
        )

    group_select = ""
    if len(group_names) > 1:
        opts = "".join(f'<option value="{html.escape(g)}">{html.escape(g)}</option>' for g in group_names)
        group_select = f'<select id="f-group"><option value="">All groups</option>{opts}</select>'

    flag_options = ["blur", "illumination", "staining", "saturation", "underexposed", "low_snr", "no_foreground", "small_group", "error"]
    flag_select = '<select id="f-flag"><option value="">All flags</option>' + "".join(
        f'<option value="{f}">{f}</option>' for f in flag_options
    ) + "</select>"

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--fg:#1f2937;--muted:#6b7280;--line:#e5e7eb;--bg:#fff;--card:#f9fafb;--tag:#fee2e2;--tagfg:#991b1b}}
@media (prefers-color-scheme:dark){{:root{{--fg:#e5e7eb;--muted:#9ca3af;--line:#374151;--bg:#111827;--card:#1f2937;--tag:#7f1d1d;--tagfg:#fecaca}}}}
body{{font:14px/1.45 system-ui,sans-serif;color:var(--fg);background:var(--bg);margin:0;padding:24px 16px;max-width:1160px;margin-inline:auto}}
h1{{font-size:22px;margin:0 0 4px}}h2{{font-size:16px;margin:28px 0 8px}}h3{{font-size:13px;margin:14px 0 4px}}
.sub,.muted{{color:var(--muted);font-size:12px}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:center}}
th{{font-weight:600;font-size:12px;color:var(--muted)}}td.name,th.name{{text-align:left}}td:first-child{{text-align:left}}
#imgs th[data-sort]{{cursor:pointer;user-select:none}}#imgs th[data-sort]:hover{{color:var(--fg)}}
td.thumb{{width:90px}}td.thumb img{{width:80px;height:auto;display:block;border-radius:3px;cursor:zoom-in}}
td[style]{{color:#111}}.na{{color:var(--muted)}}
.tag{{display:inline-block;background:var(--tag);color:var(--tagfg);border-radius:3px;padding:0 6px;margin:1px;font-size:11px}}
.drv{{font-size:10px;opacity:0.85;line-height:1.1}}
.err{{color:#b91c1c;font-size:12px}}
.scroll{{overflow-x:auto}}
.plate{{width:auto;border-collapse:separate;border-spacing:2px}}.plate th,.plate td{{padding:0;border:0;width:22px;height:22px;font-size:10px;border-radius:3px}}
.plate td.empty{{background:var(--line)}}.plate td.flag{{outline:2px solid #b91c1c;outline-offset:-2px}}
.plate td.well-cell{{cursor:pointer}}.plate td.well-selected{{box-shadow:0 0 0 2px #2563eb}}
.bar{{margin:8px 0;display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.bar input[type=search],.bar select,.bar button{{font:inherit;font-size:12px;padding:4px 8px;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--fg)}}
.m-btn{{cursor:pointer}}.m-btn.active{{background:#2563eb;color:#fff;border-color:#2563eb}}
.badge{{background:#dbeafe;color:#1e40af;border-radius:4px;padding:2px 8px;font-size:12px;cursor:pointer}}
.ff-grid{{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0}}.ff-card{{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px;width:196px}}
.ff-card img{{width:100%;height:auto;border-radius:3px;display:block}}.ff-cap{{margin-top:6px;font-size:12px}}
#lightbox{{position:fixed;inset:0;background:rgba(0,0,0,0.75);display:none;align-items:center;justify-content:center;z-index:50;padding:16px}}
#lightbox.open{{display:flex}}
#lb-card{{background:var(--bg);color:var(--fg);border-radius:8px;max-width:640px;width:100%;padding:16px;box-shadow:0 12px 32px rgba(0,0,0,0.4)}}
#lb-img{{width:100%;max-height:70vh;object-fit:contain;border-radius:4px;background:#000}}
#lb-meta{{margin-top:10px;font-size:13px}}#lb-close{{float:right;cursor:pointer;border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:4px;padding:2px 8px}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="muted">{n} images &middot; {n_flag} flagged &middot; scores are 0-100 and relative to each group; below {flag_below:g} is flagged</div>
<h2>Groups</h2>
<div class="scroll"><table><tr><th>group</th><th>images</th><th>flagged</th><th>blur</th><th>illum.</th><th>staining</th><th>saturation</th><th>underexp.</th><th>error</th><th>median score</th></tr>
{''.join(summary)}</table></div>
{_heatmaps(df)}
{_flatfield_gallery(flatfield_previews)}
<h2>Images</h2>
<div class="bar">
<label><input type="checkbox" id="only"> flagged only</label>
{group_select}
{flag_select}
<input type="search" id="f-search" placeholder="Filter image, well, driver...">
<select id="page-size"><option value="50">50 / page</option><option value="100" selected>100 / page</option><option value="500">500 / page</option><option value="0">All</option></select>
<button type="button" id="pg-prev">&lsaquo; Prev</button>
<span id="pg-info" class="muted"></span>
<button type="button" id="pg-next">Next &rsaquo;</button>
</div>
<div class="scroll"><table id="imgs"><thead><tr><th></th><th class="name" data-sort="s">image</th><th data-sort="n">overall</th><th data-sort="n">blur</th><th data-sort="n">illum.</th><th data-sort="n">staining</th><th data-sort="s">flags</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<div id="lightbox"><div id="lb-card"><button type="button" id="lb-close">&times;</button><img id="lb-img" src="" alt=""><div id="lb-meta"></div></div></div>
<script>
(function(){{
var t=document.getElementById('imgs'),b=t.tBodies[0],only=document.getElementById('only');
var fGrp=document.getElementById('f-group'),fFlg=document.getElementById('f-flag'),fSrc=document.getElementById('f-search');
var pgSize=document.getElementById('page-size'),pgPrev=document.getElementById('pg-prev'),pgNext=document.getElementById('pg-next'),pgInfo=document.getElementById('pg-info');
var badge=document.getElementById('well-filter-badge'),activeWell='',page=0;
function scoreColor(s){{if(s===''||isNaN(s))return '#e5e7eb';var h=Math.max(0,Math.min(120,(parseFloat(s)-20)*1.5));return 'hsl('+Math.round(h)+' 65% 80%)';}}
function applyFilters(){{
 var q=(fSrc.value||'').trim().toLowerCase(),grp=fGrp?fGrp.value:'',flg=fFlg.value,lim=parseInt(pgSize.value,10);
 var rs=Array.prototype.slice.call(b.rows),matched=[];
 rs.forEach(function(r){{
  var ok=true;
  if(only.checked&&r.dataset.flagged!=='1')ok=false;
  if(ok&&grp&&r.dataset.group!==grp)ok=false;
  if(ok&&activeWell&&r.dataset.well!==activeWell)ok=false;
  if(ok&&flg&&r.dataset.flags.split(',').indexOf(flg)===-1)ok=false;
  if(ok&&q&&r.dataset.search.indexOf(q)===-1)ok=false;
  if(ok)matched.push(r);
  r.style.display='none';
 }});
 var total=matched.length,pages=lim>0?Math.max(1,Math.ceil(total/lim)):1;
 if(page>=pages)page=pages-1;
 var start=lim>0?page*lim:0,end=lim>0?Math.min(total,start+lim):total;
 for(var k=start;k<end;k++)matched[k].style.display='';
 pgInfo.textContent=total?('Showing '+(start+1)+'-'+end+' of '+total):'0 matching images';
 pgPrev.disabled=page<=0;pgNext.disabled=page>=pages-1||lim===0;
}}
[only,fFlg,pgSize].forEach(function(el){{el.addEventListener('change',function(){{page=0;applyFilters();}});}});
if(fGrp)fGrp.addEventListener('change',function(){{page=0;applyFilters();}});
fSrc.addEventListener('input',function(){{page=0;applyFilters();}});
pgPrev.addEventListener('click',function(){{if(page>0){{page--;applyFilters();}}}});
pgNext.addEventListener('click',function(){{page++;applyFilters();}});
Array.prototype.forEach.call(t.tHead.rows[0].cells,function(th,i){{
 if(!th.dataset.sort)return; var asc=true;
 th.addEventListener('click',function(){{
  var num=th.dataset.sort==='n',rs=Array.prototype.slice.call(b.rows);
  rs.sort(function(a,c){{var x=a.cells[i].dataset.v,y=c.cells[i].dataset.v;
   if(num){{x=parseFloat(x);y=parseFloat(y);return asc?x-y:y-x;}}
   return asc?x.localeCompare(y):y.localeCompare(x);}});
  rs.forEach(function(r){{b.appendChild(r);}}); asc=!asc; page=0; applyFilters();
 }});
}});
Array.prototype.forEach.call(document.querySelectorAll('.m-btn'),function(btn){{
 btn.addEventListener('click',function(){{
  var m=btn.dataset.metric;
  document.querySelectorAll('.m-btn').forEach(function(x){{x.classList.remove('active');}});
  btn.classList.add('active');
  document.querySelectorAll('.well-cell').forEach(function(td){{
   var v=td.dataset[m];td.style.background=scoreColor(v);
   var lbl=v===''?'n/a':Math.round(parseFloat(v));
   td.title=td.dataset.well+': '+lbl+' ('+td.dataset.n+' images)';
  }});
 }});
}});
document.querySelectorAll('.well-cell').forEach(function(td){{
 td.addEventListener('click',function(){{
  var w=td.dataset.well;
  activeWell=(activeWell===w)?'':w;
  document.querySelectorAll('.well-cell').forEach(function(x){{x.classList.toggle('well-selected',x.dataset.well===activeWell);}});
  if(badge){{if(activeWell){{badge.style.display='inline-block';badge.textContent='Well '+activeWell+' ×';}}else{{badge.style.display='none';}}}}
  page=0;applyFilters();
 }});
}});
if(badge)badge.addEventListener('click',function(){{activeWell='';badge.style.display='none';document.querySelectorAll('.well-cell').forEach(function(x){{x.classList.remove('well-selected');}});page=0;applyFilters();}});
var lb=document.getElementById('lightbox'),lbImg=document.getElementById('lb-img'),lbMeta=document.getElementById('lb-meta');
b.addEventListener('click',function(ev){{
 if(!ev.target.classList.contains('thumb-img'))return;
 var tr=ev.target.closest('tr');
 lbImg.src=ev.target.src;
 lbMeta.innerHTML='<strong>'+tr.cells[1].innerHTML+'</strong><div>Overall: '+tr.cells[2].textContent+' &middot; Blur: '+tr.cells[3].textContent+' &middot; Illum: '+tr.cells[4].textContent+' &middot; Staining: '+tr.cells[5].textContent+'</div>';
 lb.classList.add('open');
}});
document.getElementById('lb-close').addEventListener('click',function(){{lb.classList.remove('open');}});
lb.addEventListener('click',function(ev){{if(ev.target===lb)lb.classList.remove('open');}});
document.addEventListener('keydown',function(ev){{if(ev.key==='Escape')lb.classList.remove('open');}});
applyFilters();
}})();
</script>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
