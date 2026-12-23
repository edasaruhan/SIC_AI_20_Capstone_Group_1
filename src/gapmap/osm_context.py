"""Hex context from OpenStreetMap: schools, health care, pharmacies, named places, peaks, rivers,
lakes and bridges.

Two uses: candidate model features (decided with scripts/backtest_features.py) and the
"what is around" section of the map panel and the zone report.
Points come from nodes and from areas (closed ways / multipolygons, as their centroid); rivers,
streams and lake shores are sampled every `step_km` (distance error ≤ step / 2).
OSM data © OpenStreetMap contributors, ODbL. Mapping completeness varies by province (OSM building
counts varied 55× per person), so a COUNT is only a model feature after a per-province check.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .features import EARTH_R_KM, _tree
from .osm_features import KM_PER_DEG, ROAD_CLASS, densify

POI_CATS = ("school", "kindergarten", "university", "hospital", "clinic", "pharmacy")
PLACE_CATS = ("city", "town", "village", "hamlet")
# mahalle points (place=suburb / quarter / neighbourhood): stored as cat "neighbourhood" for the search;
# NOT in PLACE_CATS, so "nearest place" in the panel and reports stays a settlement
NEIGHBOURHOOD_PLACES = ("suburb", "quarter", "neighbourhood")
# tags that may form an area we need (POI polygons, lakes) – everything else is not assembled
AREA_TAGS = [("amenity", v) for v in ("school", "kindergarten", "university", "college", "hospital",
                                      "clinic", "doctors", "pharmacy")] + \
            [("healthcare", v) for v in ("hospital", "clinic", "centre", "doctor", "pharmacy")] + \
            [("natural", "water")]
MIN_LAKE_KM2 = 0.05
RUNNING_WATER = {"river", "canal", "stream", "ditch", "drain", "wastewater", "lock", "rapids", "riverbank"}


def poi_category(tags) -> str | None:
    amenity, health = tags.get("amenity"), tags.get("healthcare")
    if amenity == "school":
        return "school"
    if amenity == "kindergarten":
        return "kindergarten"
    if amenity in ("university", "college"):
        return "university"
    if amenity == "hospital" or health == "hospital":
        return "hospital"
    if amenity == "pharmacy" or health == "pharmacy":
        return "pharmacy"
    if amenity in ("clinic", "doctors") or health in ("clinic", "centre", "doctor"):
        return "clinic"
    return None


# OSM tags many family health centres, health posts, dental and medical centres as amenity=hospital
# (~220 of 2,110 in Dec 2026). Their names say what they are, so names decide between the two.
CLINIC_NAME = re.compile(r"sağlık\s*ev|sağlık\s*oca|aile\s*sağlı|aile\s*hekim|\basm\b|ağız|\bdiş|sağlık\s*merkez|"
                         r"tıp\s*merkez|poli[ck]li?n|polikinl|dispanser|laboratuvar|diyaliz|hemodiyaliz")
HOSPITAL_NAME = re.compile(r"hastane|hospital")


def _tr_lower(s: pd.Series) -> pd.Series:
    return s.fillna("").str.replace("İ", "i").str.replace("I", "ı").str.lower()


def refine_health(points: pd.DataFrame) -> pd.DataFrame:
    """Re-label health points by name: 'hospital' named like a clinic -> 'clinic', 'clinic' named
    '... Hastanesi' -> 'hospital'. Unnamed points keep their OSM tag."""
    name = _tr_lower(points["name"])
    cat = points["cat"].copy()
    cat[(cat == "hospital") & name.str.contains(CLINIC_NAME) & ~name.str.contains(HOSPITAL_NAME)] = "clinic"
    cat[(cat == "clinic") & name.str.contains(HOSPITAL_NAME)] = "hospital"
    return points.assign(cat=cat)


def _ele(tags) -> float:
    try:
        return float(str(tags.get("ele", "")).replace(",", ".").split()[0])
    except (ValueError, IndexError):
        return np.nan


def read_osm_context(pbf_path, step_km: float = 0.2) -> dict[str, pd.DataFrame]:
    """One pass over the OSM file. Returns
    points: cat, name, lat, lon, ele  (POI_CATS, PLACE_CATS, 'neighbourhood', 'peak', 'bridge', 'lake')
    river / stream / lake_shore: lat, lon, name (samples along the lines)."""
    import osmium
    import shapely
    from shapely import wkb

    fab = osmium.geom.WKBFactory()
    pts: list[tuple] = []
    lines = {k: ([], [], []) for k in ("river", "stream", "lake_shore")}

    def add_line(key, lon, lat, name):
        x, y = densify(lon, lat, step_km)
        lines[key][0].append(y)
        lines[key][1].append(x)
        lines[key][2].append(np.full(len(x), name, dtype=object))

    fp = (osmium.FileProcessor(str(pbf_path))
          .with_locations()
          .with_areas(osmium.filter.TagFilter(*AREA_TAGS))
          .with_filter(osmium.filter.KeyFilter("amenity", "healthcare", "place", "natural", "waterway", "bridge")))
    for obj in fp:
        tags = obj.tags
        name = tags.get("name", "")
        try:
            if obj.is_node():
                cat = poi_category(tags)
                place = tags.get("place")
                if cat:
                    pts.append((cat, name, obj.location.lat, obj.location.lon, np.nan))
                elif place in PLACE_CATS and name:
                    pts.append((place, name, obj.location.lat, obj.location.lon, np.nan))
                elif place in NEIGHBOURHOOD_PLACES and name:
                    pts.append(("neighbourhood", name, obj.location.lat, obj.location.lon, np.nan))
                elif tags.get("natural") in ("peak", "volcano"):
                    pts.append(("peak", name, obj.location.lat, obj.location.lon, _ele(tags)))
            elif obj.is_way():
                ww = tags.get("waterway")
                bridge = tags.get("bridge")
                if ww in ("river", "stream", "canal"):
                    lon = np.fromiter((n.location.lon for n in obj.nodes), float)
                    lat = np.fromiter((n.location.lat for n in obj.nodes), float)
                    add_line("river" if ww == "river" else "stream", lon, lat, name)
                elif bridge and bridge != "no" and (tags.get("highway") in ROAD_CLASS):
                    mid = obj.nodes[len(obj.nodes) // 2].location
                    pts.append(("bridge", name or tags.get("bridge:name", ""), mid.lat, mid.lon, np.nan))
            elif obj.is_area():
                cat = poi_category(tags)
                # natural=water also draws river beds and canals (water=river / canal / ...); only
                # standing water counts as a lake
                is_lake = tags.get("natural") == "water" and tags.get("water") not in RUNNING_WATER
                if not cat and not is_lake:
                    continue
                geom = wkb.loads(fab.create_multipolygon(obj), hex=True)
                c = geom.centroid
                if cat:
                    pts.append((cat, name, c.y, c.x, np.nan))
                    continue
                kx = KM_PER_DEG * np.cos(np.radians(c.y))
                area_km2 = geom.area * kx * KM_PER_DEG
                if area_km2 < MIN_LAKE_KM2:
                    continue
                pts.append(("lake", name, c.y, c.x, area_km2))          # ele column holds the area here
                for poly in shapely.get_parts(geom):
                    xy = np.asarray(poly.exterior.coords)
                    add_line("lake_shore", xy[:, 0], xy[:, 1], name)
        except (osmium.InvalidLocationError, RuntimeError, ValueError):
            continue        # broken geometry / missing node in the extract
    out = {"points": pd.DataFrame(pts, columns=["cat", "name", "lat", "lon", "ele"])}
    for k, (la, lo, nm) in lines.items():
        out[k] = pd.DataFrame({"lat": np.concatenate(la) if la else np.empty(0),
                               "lon": np.concatenate(lo) if lo else np.empty(0),
                               "name": np.concatenate(nm) if nm else np.empty(0, dtype=object)})
    return out


def nearest(grid: pd.DataFrame, pts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Distance (km) from each hex centre to the nearest point and that point's row position."""
    if pts.empty:
        return np.full(len(grid), np.nan), np.full(len(grid), -1)
    d, i = _tree(pts["lat"], pts["lon"]).query(np.radians(grid[["lat", "lon"]].to_numpy()), k=1)
    return d[:, 0] * EARTH_R_KM, i[:, 0]


def _pick(sub: pd.DataFrame, col: str, i: np.ndarray, empty=""):
    """Column values of the nearest points (i from `nearest`); `empty` when there are no points."""
    return sub[col].to_numpy()[i] if len(sub) else np.full(len(i), empty, dtype=object)


def count_in_hex(grid: pd.DataFrame, pts: pd.DataFrame, resolution: int, k: int = 0) -> np.ndarray:
    """Number of points in each hex (k = 0) or in the hex and its k rings."""
    import h3
    if pts.empty:
        return np.zeros(len(grid))
    cells = pd.Series([h3.latlng_to_cell(a, b, resolution) for a, b in zip(pts["lat"], pts["lon"])]).value_counts()
    if k == 0:
        return cells.reindex(grid["h3"]).fillna(0).to_numpy()
    v = cells.to_dict()
    return np.array([sum(v.get(n, 0) for n in h3.grid_disk(c, k)) for c in grid["h3"]], dtype=float)


def context_features(grid: pd.DataFrame, ctx: dict[str, pd.DataFrame], resolution: int) -> pd.DataFrame:
    """Per hex (grid: h3, lat, lon): counts and nearest distance / name per category.
    Numeric columns are model candidates; *_name columns are for the panel and the report."""
    out = pd.DataFrame({"h3": grid["h3"].to_numpy()})
    p = refine_health(ctx["points"])
    for cat in POI_CATS:
        sub = p[p["cat"] == cat].reset_index(drop=True)
        out[f"n_{cat}"] = count_in_hex(grid, sub, resolution)
        d, i = nearest(grid, sub)
        out[f"dist_{cat}_km"] = d
        out[f"{cat}_name"] = _pick(sub, "name", i)
    # nearest named settlement of any size and the nearest village / hamlet
    for key, cats in (("place", PLACE_CATS), ("village", ("village", "hamlet"))):
        sub = p[p["cat"].isin(cats)].reset_index(drop=True)
        d, i = nearest(grid, sub)
        out[f"dist_{key}_km"], out[f"{key}_name"], out[f"{key}_type"] = d, _pick(sub, "name", i), _pick(sub, "cat", i)
    peaks = p[(p["cat"] == "peak") & (p["name"] != "")].reset_index(drop=True)
    d, i = nearest(grid, peaks)
    out["dist_peak_km"], out["peak_name"], out["peak_ele_m"] = d, _pick(peaks, "name", i), _pick(peaks, "ele", i, np.nan)
    bridges = p[p["cat"] == "bridge"].reset_index(drop=True)
    out["dist_bridge_km"] = nearest(grid, bridges)[0]
    out["n_bridge_k1"] = count_in_hex(grid, bridges, resolution, k=1)
    for key in ("river", "stream", "lake_shore"):
        sub = ctx[key].reset_index(drop=True)
        d, i = nearest(grid, sub)
        out[f"dist_{key}_km"] = d
        if key != "stream":
            out[f"{key}_name"] = _pick(sub, "name", i)
    return out
