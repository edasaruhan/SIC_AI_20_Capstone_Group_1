"""Stats reports for the map's inspector card: one hexagon, or one province / district.

Same approach as the zone report (zone_report.py): an A4 HTML page from a Jinja template
(reports/templates/hex_report.html, area_report.html) with a server-side SVG map drawn from H3
boundaries (no basemap tiles); WeasyPrint turns it into a PDF when Pango is installed.
Also the "Street View" point of a zone / province / district: the centre of its most populous
hexagon (a village or town centre has a far better chance of a panorama than a field).
"""
from __future__ import annotations

import datetime as dt
import math

import h3
import numpy as np
import pandas as pd

from . import h3int
from .around import PLACE_TYPES
from .districts import norm_province
from .webdata import CATEGORIES, MapData, aggregate, area_outline, hex_detail
from .zone_report import CAT_LABELS, COLOURS, GROUP_LABELS, SWATCH, zone_cells

# coarse colours of the web map (gap-weighted share of people per cell, index.html SEQ / BINS)
SEQ = ["#ebe3fc", "#ceb6fc", "#a97cf0", "#8044cb", "#531d8d"]
BINS = [0.05, 0.15, 0.30, 0.50]
SEQ_LABELS = ["< 5%", "5–15%", "15–30%", "30–50%", "≥ 50%"]
STATUS_ORDER = ["underserved", "high", "medium", "low", "served", "sparse"]
SHORT = {"underserved": "Underserved", "high": "High gap", "medium": "Medium gap", "low": "Low gap",
         "served": "Served", "sparse": "Sparse", "uninhabited": "Uninhabited"}      # as in the web map legend
HEX_MAP_RINGS = 4            # the hex report map shows the hex and 4 rings around it (~3 km)
LOOK_PLACE_KM = 3.0          # name the Street View point after its nearest place within this distance
# left out of the one-page hex report (the app panel shows them): per-operator cell distances
HEX_REPORT_SKIP = {"dist_turk_telekom_km", "dist_turkcell_km", "dist_vodafone_km"}


# ---------- shared --------------------------------------------------------------------------------
class _Frame:
    """Equirectangular projection scaled by cos(latitude), fitted to a lon/lat box."""

    def __init__(self, lons, lats, width, height, pad=12, margin=0.06):
        x0, x1, y0, y1 = min(lons), max(lons), min(lats), max(lats)
        mx, my = margin * (x1 - x0 or 0.01), margin * (y1 - y0 or 0.01)
        self.x0, self.x1, self.y0, self.y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
        self.kx = math.cos(math.radians((y0 + y1) / 2))
        self.s = min((width - 2 * pad) / ((self.x1 - self.x0) * self.kx), (height - 2 * pad) / (self.y1 - self.y0))
        self.ox = (width - (self.x1 - self.x0) * self.kx * self.s) / 2
        self.oy = (height - (self.y1 - self.y0) * self.s) / 2

    def pt(self, lon, lat) -> str:
        return f"{self.ox + (lon - self.x0) * self.kx * self.s:.1f},{self.oy + (self.y1 - lat) * self.s:.1f}"

    def xy(self, lon, lat) -> tuple[float, float]:
        return self.ox + (lon - self.x0) * self.kx * self.s, self.oy + (self.y1 - lat) * self.s

    def inside(self, lon, lat) -> bool:
        return self.x0 <= lon <= self.x1 and self.y0 <= lat <= self.y1


def _rings(geo: dict) -> list:
    """Outer rings of a GeoJSON Polygon / MultiPolygon ([lon, lat] pairs)."""
    if geo["type"] == "Polygon":
        return [geo["coordinates"][0]]
    return [p[0] for p in geo["coordinates"]]


def _svg_open(width, height, label):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{label}">',
            f'<rect width="{width}" height="{height}" fill="#f6f6f4"/>']


def _outline(parts, frame, rings, width=2.0):
    for r in rings:
        d = " ".join(frame.pt(x, y) for x, y in r)
        parts.append(f'<polygon points="{d}" fill="none" stroke="#fff" stroke-width="{width + 3}" stroke-linejoin="round"/>')
        parts.append(f'<polygon points="{d}" fill="none" stroke="#191919" stroke-width="{width}" stroke-linejoin="round"/>')


def status_mix(rows: pd.DataFrame) -> list[dict]:
    people = float(rows["population"].sum())
    mix = rows.groupby("category")["population"].sum().reindex(CATEGORIES).fillna(0.0)
    hexes = rows["category"].value_counts()
    return [{"cat": c, "label": SHORT[c], "style": SWATCH[c], "people": float(mix[c]),
             "share": float(mix[c] / people) if people else 0.0, "hexes": int(hexes.get(c, 0))}
            for c in STATUS_ORDER]


def _place(data: MapData, h3_id: str, max_km: float | None = None) -> dict | None:
    """Nearest named place of a hex (OSM context): name, type, km."""
    a = data.around
    if a is None or h3_id not in a.index:
        return None
    r = a.loc[h3_id]
    name, km = r.get("place_name"), r.get("dist_place_km")
    if not isinstance(name, str) or not name or km is None or km != km or (max_km is not None and km > max_km):
        return None
    return {"name": name, "type": PLACE_TYPES.get(r.get("place_type"), ""), "km": float(km)}


def look_point(data: MapData, rows: pd.DataFrame) -> dict | None:
    """Street View point of an area: centre of its most populous hex, named after its nearest place."""
    if not len(rows):
        return None
    r = rows.loc[rows["population"].idxmax()]
    p = _place(data, r["h3"], LOOK_PLACE_KM)
    return {"lat": round(float(r["lat"]), 6), "lon": round(float(r["lon"]), 6), "h3": r["h3"],
            "name": p["name"] if p else None}


def zone_rows(data: MapData) -> dict[int, pd.DataFrame]:
    """Fine hexes of every expansion zone (rank -> rows), cached on the MapData."""
    if "zone_rows" not in data.cache:
        out = {}
        if data.sites is not None:
            par = h3int.parent(h3int.to_int(data.fine["h3"]), 6)
            for s in data.sites.itertuples(index=False):
                cells = h3int.to_int(pd.Series(sorted(zone_cells(s.h3_r6, data.coverage_k))))
                out[int(s.rank)] = data.fine[np.isin(par, cells)]
        data.cache["zone_rows"] = out
    return data.cache["zone_rows"]


def zone_look_points(data: MapData) -> dict[int, dict | None]:
    if "zone_look" not in data.cache:
        data.cache["zone_look"] = {rank: look_point(data, rows) for rank, rows in zone_rows(data).items()}
    return data.cache["zone_look"]


def area_rows(data: MapData, kind: str, key: str) -> pd.DataFrame:
    f = data.fine
    if kind == "district":
        return f[f["district_key"] == key] if "district_key" in f else f.iloc[:0]
    if "province" not in f:
        return f.iloc[:0]
    names = [x for x in f["province"].dropna().unique() if norm_province(x) == norm_province(key)]   # "Hakkâri" = "Hakkari"
    return f[f["province"].isin(names)]


# ---------- one hexagon ----------------------------------------------------------------------------
def hex_svg(data: MapData, h3_id: str, width: int = 520, height: int = 250) -> str:
    """The hex (ink outline) and the inhabited hexes within HEX_MAP_RINGS + 1 rings, by category."""
    fit = h3.cells_to_geo(list(h3.grid_disk(h3_id, HEX_MAP_RINGS)))
    ring = _rings(fit)[0]
    frame = _Frame([x for x, _ in ring], [y for _, y in ring], width, height, margin=0.02)
    parts = _svg_open(width, height, "Map of the hexagon and its neighbours")
    cats = data.fine["category"].to_numpy()
    for c in h3.grid_disk(h3_id, HEX_MAP_RINGS + 1):
        i = data._index.get(c)
        if i is None:
            continue
        b = h3.cell_to_boundary(c)
        if not any(frame.inside(lng, lat) for lat, lng in b):
            continue
        pts = " ".join(frame.pt(lng, lat) for lat, lng in b)
        cat = cats[i]
        if cat == "sparse":
            parts.append(f'<polygon points="{pts}" fill="none" stroke="{COLOURS["sparse"]}" stroke-width="1"/>')
        else:
            parts.append(f'<polygon points="{pts}" fill="{COLOURS.get(cat, "#ccc")}" stroke="#fff" stroke-width="1"/>')
    _outline(parts, frame, [[(lng, lat) for lat, lng in h3.cell_to_boundary(h3_id)]], 3.5)
    parts.append("</svg>")
    return "".join(parts)


def hex_report_data(data: MapData, h3_id: str) -> dict | None:
    d = hex_detail(data, h3_id)
    if d is None:
        return None
    d["context"] = [c for c in d["context"] if c["feature"] not in HEX_REPORT_SKIP]
    labels = GROUP_LABELS
    # score below a typical unmeasured hex: the factors that keep it low are the explanation
    lower = d.get("reasons_shift") is not None and d["reasons_shift"] < 0
    shown = d.get("reasons_down", []) if lower else d["reasons"]
    maxs = max([abs(r["shap"] or 0) for r in shown] + [1e-9])
    reasons = [{"text": r["text"], "ref": r.get("ref"), "group": labels.get(r.get("feature") or "", ""),
                "shap": r["shap"] or 0.0, "share": abs(r["shap"] or 0.0) / maxs} for r in shown]
    nb = d["neighbourhood"]["counts"]
    nb_rows = [{"label": SHORT[k],
                "style": "background:#ecece8" if k == "uninhabited" else SWATCH[k], "n": nb[k]}
               for k in STATUS_ORDER + ["uninhabited"] if nb.get(k)]
    kbps = d.get("fixed_download_kbps") or 0.0
    speed_pos = min(100.0, max(0.0, 100 * math.log10(max(kbps / 1000, 1.0)) / 3))   # log 1–1000 Mb/s, as in the panel
    return {"d": d, "generated": dt.date.today().isoformat(), "svg": hex_svg(data, h3_id), "speed_pos": speed_pos,
            "measured": d["status"] in ("served", "underserved"), "reasons": reasons, "reasons_lower": lower,
            "neighbourhood": nb_rows, "nb_k": d["neighbourhood"]["k"],
            "band_label": CAT_LABELS.get(d["category"], d["category"]), "colour": COLOURS.get(d["category"]),
            "swatch": SWATCH.get(d["category"]), "validation": data.validation, "rings": HEX_MAP_RINGS}


# ---------- province / district --------------------------------------------------------------------
def _seq(v: float) -> str:
    return SEQ[sum(v >= b for b in BINS)]


def area_svg(data: MapData, rows: pd.DataFrame, outline: dict | None, zones: list[dict],
             width: int = 520, height: int = 260) -> str:
    """Res-7 cells of the area coloured by gap-weighted share (the web map's coarse colours, opacity
    by people), the area outline and the expansion zones that touch it (with their rank)."""
    cells = aggregate(rows, 7)
    if outline:
        rings = _rings(outline)
        lons, lats = [x for r in rings for x, _ in r], [y for r in rings for _, y in r]
    else:
        rings, lons, lats = [], rows["lon"].tolist(), rows["lat"].tolist()
    frame = _Frame(lons, lats, width, height, margin=0.03)
    parts = _svg_open(width, height, "Map of the area by gap-weighted share")
    pmax = max(float(cells["people"].quantile(0.9)), 1.0)
    for c in cells.itertuples(index=False):
        pts = " ".join(frame.pt(lng, lat) for lat, lng in h3.cell_to_boundary(c.h3))
        op = 0.45 + 0.55 * min(c.people / pmax, 1.0)
        # no white edges: at province scale a res-7 cell is a few pixels and the edges washed the colours out
        parts.append(f'<polygon points="{pts}" fill="{_seq(c.risk_share)}" fill-opacity="{op:.2f}"/>')
    for r in rings:
        d = " ".join(frame.pt(x, y) for x, y in r)
        parts.append(f'<polygon points="{d}" fill="none" stroke="#5f5f5f" stroke-width="1.2" stroke-linejoin="round"/>')
    for z in zones:
        geo = h3.cells_to_geo(list(zone_cells(z["h3_r6"], data.coverage_k)))
        _outline(parts, frame, _rings(geo), 1.6)
        x, y = frame.xy(z["lon"], z["lat"])
        # halo and text as two elements: WeasyPrint ignores paint-order and drew the halo over the digits
        for paint in ('fill="#fff" stroke="#fff" stroke-width="3"', 'fill="#191919"'):
            parts.append(f'<text x="{x:.1f}" y="{y + 3.5:.1f}" text-anchor="middle" font-size="10" font-weight="700" '
                         f'{paint}>{z["rank"]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def area_report_data(data: MapData, kind: str, key: str) -> dict | None:
    """kind 'province' (key = name) or 'district' (key = district_key)."""
    rows = area_rows(data, kind, key)
    if not len(rows):
        return None
    name = rows["district"].iloc[0] if kind == "district" else rows["province"].iloc[0]
    province = rows["province"].iloc[0]
    people = float(rows["population"].sum())
    pop = rows["population"]
    measured = pop[rows["status"].isin(["served", "underserved"])].sum()
    risk_people = float((pop * rows["risk"]).sum())

    # expansion zones with people in this area, by rank
    zr = zone_rows(data)
    zones = []
    if data.sites is not None:
        area_h3 = rows["h3"]
        for s in data.sites.sort_values("rank").itertuples(index=False):
            zrows = zr.get(int(s.rank))
            if zrows is None:
                continue
            # h3int.isin: Series.isin on Arrow strings took ~0.1 s per zone
            share = float(zrows.loc[h3int.isin(zrows["h3"], area_h3), "population"].sum() / max(zrows["population"].sum(), 1))
            if share > 0:
                zones.append({"rank": int(s.rank), "h3_r6": s.h3_r6, "lat": float(s.lat), "lon": float(s.lon),
                              "province": s.province, "risk_weighted_people": float(s.risk_weighted_people),
                              "share": share})

    districts = []
    if kind == "province" and "district" in rows:
        g = rows.assign(rp=pop * rows["risk"], unm=pop.where(rows["status"] == "unmeasured", 0.0),
                        high=pop.where(rows["category"] == "high", 0.0)).groupby("district")
        t = g.agg(people=("population", "sum"), rp=("rp", "sum"), unm=("unm", "sum"), high=("high", "sum"))
        t["share"] = t["rp"] / t["people"].where(t["people"] > 0)
        t = t.sort_values("rp", ascending=False)
        districts = [{"name": n, "people": float(r.people), "unmeasured": float(r.unm), "high": float(r.high),
                      "rp": float(r.rp), "share": float(r.share)} for n, r in t.head(5).iterrows()]
        n_districts = len(t)
    else:
        n_districts = None

    unm = rows[rows["status"] == "unmeasured"].assign(rwp=lambda x: x["population"] * x["p_underserved"])
    top = []
    for h in unm.sort_values("rwp", ascending=False).head(5 if kind == "province" else 8).itertuples(index=False):
        p = _place(data, h.h3)
        later = None
        if data.later is not None and h.h3 in data.later.index:
            lr = data.later.loc[h.h3]
            later = {"tests": int(lr["tests"]), "mbps": float(lr["download_kbps"]) / 1000}
        chance = getattr(h, "p_slow_cal", None)
        top.append({"h3": h.h3, "place": p, "district": getattr(h, "district", None), "people": float(h.population),
                    "score": float(h.p_underserved), "band": h.risk_band,
                    "chance": None if chance is None or chance != chance else float(chance), "later": later})

    check = None
    if data.later is not None:
        u = rows[rows["status"] == "unmeasured"].merge(data.later, left_on="h3", right_index=True)
        u = u[u["tests"] >= 5]
        if len(u):
            check = {"year": data.later_year, "hexes": len(u), "slow": int((u["download_kbps"] < 10_000).sum())}

    outline = area_outline(data, kind, key)
    return {
        "kind": kind, "Kind": kind.capitalize(), "key": key, "name": name, "province": province,
        "generated": dt.date.today().isoformat(), "people": people, "hexes": len(rows),
        "measured_share": float(measured / people) if people else 0.0,
        "unmeasured_people": float(pop[rows["status"] == "unmeasured"].sum()),
        "high_people": float(pop[rows["category"] == "high"].sum()),
        "underserved_hexes": int((rows["status"] == "underserved").sum()),
        "risk_people": risk_people, "risk_share": risk_people / people if people else 0.0,
        "status_mix": status_mix(rows), "zones": zones, "n_zones": 0 if data.sites is None else len(data.sites), "districts": districts, "n_districts": n_districts,
        "top_hexes": top, "check": check, "validation": data.validation,
        "svg": area_svg(data, rows, outline, zones), "seq": list(zip(SEQ, SEQ_LABELS)),
        "look": look_point(data, rows),
    }
