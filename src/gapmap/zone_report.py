"""'Why this zone?' report: data for one expansion zone, and a static SVG map of its hexes.

The report is an HTML page designed for A4 printing (reports/templates/zone_report.html); the
browser's "Save as PDF" turns it into the PDF (WeasyPrint can render the same template once
Pango is installed). The map is drawn server-side from H3 boundaries – no basemap tiles – so it
prints sharply and works offline.
"""
from __future__ import annotations

import datetime as dt
import math

import h3
import numpy as np
import pandas as pd

from .around import zone_around
from .reasons import LABELS
from .webdata import CATEGORIES, CONTEXT, MapData

# same colours as the web map (palette checked for colour-vision deficiency)
COLOURS = {"served": "#c8c8c4", "underserved": "#e0362c", "high": "#611ba7", "medium": "#955be3", "low": "#c09aff",
           "sparse": "#9b9b97"}
# sparse hexes are drawn as an outline, not a fill: any pale fill was within ΔE 5 of the served grey
# (validator, Dec 2026), so the encoding is "no fill" instead of another colour
SWATCH = {c: f"background:{h}" for c, h in COLOURS.items()} | {"sparse": "background:#fff;box-shadow:inset 0 0 0 1px #9b9b97"}
CAT_LABELS = {"served": "Served (measured ≥ 10 Mb/s)", "underserved": "Underserved (measured < 10 Mb/s)",
              "high": "Unmeasured – high gap", "medium": "Unmeasured – medium gap", "low": "Unmeasured – low gap",
              "sparse": "Sparse (≤ 15 people, not ranked)"}
GROUP_LABELS = {"settlement_group": "Small settlement / sparse road network",
                "own_group": "Few or no speed tests in the hex (training year)",
                "prior_group": "Earlier speed tests in the hex (previous years)",
                "neighbour_group": "Speed measured in neighbouring hexes"}
# sites_5km is left out: its median is 0 both in most zones and in Türkiye, so it says nothing here
COMPARE = ["dist_city_km", "dist_town_km", "dist_major_road_km", "dist_turk_telekom_km", "dist_any_km", "prov_fiber_share"]


def zone_cells(h3_r6: str, k: int) -> set[str]:
    return set(h3.grid_disk(h3_r6, k))


def parents(data: MapData, res: int = 6) -> np.ndarray:
    """Parent cell of every fine hex (cached on the MapData object – ~0.5 s for 370 k hexes)."""
    cache = getattr(data, "_parents", {})
    if res not in cache:
        cache[res] = np.array([h3.cell_to_parent(c, res) for c in data.fine["h3"]])
        data._parents = cache
    return cache[res]


def svg_map(hexes: pd.DataFrame, zone_cells_r6: set[str], width: int = 640, height: int = 420, pad: int = 12) -> str:
    """SVG of res-8 hexes (column 'category') with the zone outline. Equirectangular projection
    scaled by cos(latitude), fitted to the zone with a small margin."""
    zone_geo = h3.cells_to_geo(list(zone_cells_r6))
    rings = [zone_geo["coordinates"][0]] if zone_geo["type"] == "Polygon" else [p[0] for p in zone_geo["coordinates"]]
    lons = [x for r in rings for x, _ in r]
    lats = [y for r in rings for _, y in r]
    lat0 = (min(lats) + max(lats)) / 2
    kx = math.cos(math.radians(lat0))
    x0, x1 = min(lons), max(lons)
    y0, y1 = min(lats), max(lats)
    mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)          # show some surroundings
    x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
    s = min((width - 2 * pad) / ((x1 - x0) * kx), (height - 2 * pad) / (y1 - y0))
    ox = (width - (x1 - x0) * kx * s) / 2
    oy = (height - (y1 - y0) * s) / 2

    def pt(lon, lat):
        return f"{ox + (lon - x0) * kx * s:.1f},{oy + (y1 - lat) * s:.1f}"

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
             f'role="img" aria-label="Map of the zone and its hexagons">',
             f'<rect width="{width}" height="{height}" fill="#f6f6f4"/>']
    for row in hexes.itertuples(index=False):
        b = h3.cell_to_boundary(row.h3)                      # (lat, lng) pairs
        if not any(x0 <= lng <= x1 and y0 <= lat <= y1 for lat, lng in b):
            continue
        pts = " ".join(pt(lng, lat) for lat, lng in b)
        if row.category == "sparse":
            parts.append(f'<polygon points="{pts}" fill="none" stroke="{COLOURS["sparse"]}" stroke-width="0.6"/>')
        else:
            parts.append(f'<polygon points="{pts}" fill="{COLOURS.get(row.category, "#ccc")}" stroke="#fff" stroke-width="0.4"/>')
    for r in rings:
        d = " ".join(pt(x, y) for x, y in r)
        parts.append(f'<polygon points="{d}" fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round"/>')
        parts.append(f'<polygon points="{d}" fill="none" stroke="#191919" stroke-width="2" stroke-linejoin="round"/>')
    parts.append("</svg>")
    return "".join(parts)


def _fmt(feature: str, v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    unit = CONTEXT[feature][1]
    if unit == "km":
        return f"{v:.1f} km" if v < 10 else f"{v:.0f} km"
    if unit == "share":
        return f"{100 * v:.0f}%"
    if unit == "per100":
        return f"{v:.1f}"
    return f"{v:.0f}"


def load_metrics(proc) -> dict:
    """Headline validation numbers for the method box, read from the pipeline's CSV reports."""
    out = {}
    p = proc / "cv_report_classifier.csv"
    if p.exists():
        out["cv_roc"] = float(pd.read_csv(p, index_col=0).loc["spatial CV", "roc_auc"])
    files = sorted(proc.glob("validation_forward_[0-9][0-9][0-9][0-9].csv"))
    if files:
        out["fwd_roc"] = float(pd.read_csv(files[-1], index_col=0).iloc[0]["roc_auc"])
    return out


def zone_districts(inside: pd.DataFrame, top: int = 3) -> dict | None:
    """Districts of the zone's people, largest first: {"names": [(name, share)], "more": n}."""
    if "district" not in inside or inside["district"].isna().all():
        return None
    s = inside.groupby("district")["population"].sum().sort_values(ascending=False)
    s = s[s > 0]
    if s.empty:
        return None
    share = s / s.sum()
    return {"names": [(n, float(v)) for n, v in share.head(top).items()], "more": max(len(s) - top, 0)}


def report_data(data: MapData, rank: int) -> dict | None:
    """Everything the zone report template needs; None if the zone does not exist."""
    if data.sites is None or rank not in set(data.sites["rank"]):
        return None
    z = data.sites[data.sites["rank"] == rank].iloc[0]
    cells = zone_cells(z["h3_r6"], data.coverage_k)
    fine = data.fine
    par = parents(data)
    inside = fine[np.isin(par, list(cells))].copy()
    context_cells = {n for c in cells for n in h3.grid_disk(c, 1)}
    around = fine[np.isin(par, list(context_cells))]

    people = float(inside["population"].sum())
    mix = (inside.groupby("category")["population"].sum().reindex(CATEGORIES).fillna(0.0))
    status_mix = [{"cat": c, "label": CAT_LABELS[c], "colour": COLOURS[c], "style": SWATCH[c], "people": float(mix[c]),
                   "share": float(mix[c] / people) if people else 0.0, "hexes": int((inside["category"] == c).sum())}
                  for c in ["underserved", "high", "medium", "low", "served", "sparse"]]

    # reasons: how often each factor is among the top-3 reasons of the zone's explained hexes
    reason_rows = []
    zr = data.reasons[data.reasons.index.isin(inside["h3"])] if data.reasons is not None else None
    explained = 0 if zr is None else len(zr)
    if explained:
        feats = pd.concat([zr[f"reason{j}_feature"] for j in (1, 2, 3) if f"reason{j}_feature" in zr]).dropna()
        for feat, cnt in feats.value_counts().head(6).items():
            label = GROUP_LABELS.get(feat) or LABELS.get(feat, (feat,))[0]
            reason_rows.append({"label": label, "hexes": int(cnt), "share": cnt / explained})

    # unmeasured hexes with the most gap-weighted people (people × gap score) – ranking by the score
    # alone listed hexes with 1–2 inhabitants – with their first informative reason and later measurement
    unm = inside[inside["status"] == "unmeasured"].assign(rwp=lambda d: d["population"] * d["p_underserved"])
    unm = unm.sort_values("rwp", ascending=False).head(5)
    top_hexes = []
    for h in unm.itertuples(index=False):
        reason = ""
        if zr is not None and h.h3 in zr.index:
            rr = zr.loc[h.h3]
            for j in (1, 2, 3):
                if rr.get(f"reason{j}_feature") not in (None, "settlement_group") and isinstance(rr.get(f"reason{j}"), str):
                    reason = rr[f"reason{j}"]
                    break
        later = None
        if data.later is not None and h.h3 in data.later.index:
            lr = data.later.loc[h.h3]
            later = {"tests": int(lr["tests"]), "mbps": float(lr["download_kbps"]) / 1000}
        chance = getattr(h, "p_slow_cal", None)
        top_hexes.append({"h3": h.h3, "people": float(h.population), "score": float(h.p_underserved),
                          "chance": None if chance is None or chance != chance else float(chance),
                          "rwp": float(h.rwp), "band": h.risk_band, "reason": reason, "later": later})

    compare = []
    for f in COMPARE:
        if f in fine.columns:
            zm, nm = inside[f].median(), fine[f].median()
            compare.append({"label": CONTEXT[f][0], "zone": _fmt(f, zm), "turkey": _fmt(f, nm)})

    check = None
    if data.later is not None:
        u = inside[inside["status"] == "unmeasured"].merge(data.later, left_on="h3", right_index=True)
        u = u[u["tests"] >= 5]
        if len(u):
            check = {"year": data.later_year, "hexes": len(u), "slow": int((u["download_kbps"] < 10_000).sum())}

    return {
        "rank": int(rank), "province": z["province"], "generated": dt.date.today().isoformat(),
        "districts": zone_districts(inside),
        "risk_weighted_people": float(z["risk_weighted_people"]), "people": people,
        "unmeasured_people": float(inside.loc[inside["status"] == "unmeasured", "population"].sum()),
        "high_risk_people": float(inside.loc[inside["category"] == "high", "population"].sum()),
        "underserved_hexes": int((inside["status"] == "underserved").sum()),
        "hexes": len(inside), "special_hexes": int((inside["share_special"] >= 0.5).sum()),
        "status_mix": status_mix, "reasons": reason_rows, "explained": explained, "top_hexes": top_hexes,
        "around": zone_around(data.osm, cells, inside,
                              data.around.reindex(inside["h3"]) if data.around is not None else None),
        "compare": compare, "check": check, "validation": data.validation, "n_zones": len(data.sites),
        "svg": svg_map(around, cells), "lat": float(z["lat"]), "lon": float(z["lon"]),
    }
