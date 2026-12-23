"""More infrastructure from OpenStreetMap: power lines, substations, railways, motorways, telecom
sites / communication masts and public institutions.

Lines are sampled every `step_km` (distance error ≤ step / 2). Polygons (substations, town halls
mapped as buildings) use the mean of their way's nodes; relations are skipped. OSM completeness
varies by region – counts are lower bounds and every feature must earn its place in the backtest.
OSM data © OpenStreetMap contributors, ODbL.
Idea from Burak Evren's GapMap-Turkiye (src/gapmap/osm.py: power / railway / motorway distances,
telecom registry, civic anchors; MIT); this is a separate implementation on our OSM helpers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .osm_context import count_in_hex, nearest
from .osm_features import TELECOM, densify

LINE_KEYS = ("power_line", "railway", "motorway")
PUBLIC_AMENITY = {"townhall": "townhall", "police": "police", "post_office": "post_office",
                  "courthouse": "courthouse", "fire_station": "fire_station", "library": "library",
                  "community_centre": "community_centre"}
POINT_CATS = ("substation", "telecom", "comm_mast", *sorted(set(PUBLIC_AMENITY.values())), "government")
PUBLIC_CATS = (*sorted(set(PUBLIC_AMENITY.values())), "government")


def point_category(tags) -> str | None:
    if tags.get("power") == "substation":
        return "substation"
    if tags.get("telecom") in TELECOM or tags.get("building") == "telecom":
        return "telecom"
    mm = tags.get("man_made")
    if mm == "communications_tower" or (mm in ("mast", "tower") and (
            tags.get("tower:type") == "communication" or tags.get("communication:mobile_phone") == "yes")):
        return "comm_mast"
    a = tags.get("amenity")
    if a in PUBLIC_AMENITY:
        return PUBLIC_AMENITY[a]
    if tags.get("office") == "government":
        return "government"
    return None


def line_category(tags) -> str | None:
    if tags.get("power") in ("line", "minor_line"):
        return "power_line"
    if tags.get("railway") == "rail":
        return "railway"
    if tags.get("highway") in ("motorway", "motorway_link"):
        return "motorway"
    return None


def read_osm_infra2(pbf_path, step_km: float = 0.2) -> dict[str, pd.DataFrame]:
    """One pass. Returns 'points' (cat, name, lat, lon) and line samples per LINE_KEYS (lat, lon)."""
    import osmium

    pts: list[tuple] = []
    lines = {k: ([], []) for k in LINE_KEYS}
    fp = (osmium.FileProcessor(str(pbf_path)).with_locations()
          .with_filter(osmium.filter.KeyFilter("power", "railway", "highway", "telecom", "building",
                                               "man_made", "amenity", "office")))
    for obj in fp:
        tags = obj.tags
        try:
            if obj.is_node():
                cat = point_category(tags)
                if cat:
                    pts.append((cat, tags.get("name", ""), obj.location.lat, obj.location.lon))
            elif obj.is_way():
                lcat = line_category(tags)
                cat = None if lcat else point_category(tags)
                if not lcat and not cat:
                    continue
                lon = np.fromiter((n.location.lon for n in obj.nodes), float)
                lat = np.fromiter((n.location.lat for n in obj.nodes), float)
                if lcat:
                    x, y = densify(lon, lat, step_km)
                    lines[lcat][0].append(y)
                    lines[lcat][1].append(x)
                else:
                    pts.append((cat, tags.get("name", ""), float(lat.mean()), float(lon.mean())))
        except (osmium.InvalidLocationError, RuntimeError, ValueError):
            continue
    out = {"points": pd.DataFrame(pts, columns=["cat", "name", "lat", "lon"])}
    for k, (la, lo) in lines.items():
        out[k] = pd.DataFrame({"lat": np.concatenate(la) if la else np.empty(0),
                               "lon": np.concatenate(lo) if lo else np.empty(0)})
    return out


def infra2_features(grid: pd.DataFrame, infra: dict[str, pd.DataFrame], resolution: int) -> pd.DataFrame:
    """Per hex (grid: h3, lat, lon): distances to lines / sites and public-institution counts."""
    out = pd.DataFrame({"h3": grid["h3"].to_numpy()})
    for k in LINE_KEYS:
        out[f"dist_{k}_km"] = nearest(grid, infra[k].reset_index(drop=True))[0]
    p = infra["points"]
    out["dist_substation_km"] = nearest(grid, p[p["cat"] == "substation"].reset_index(drop=True))[0]
    tele = p[p["cat"].isin(["telecom", "comm_mast"])].reset_index(drop=True)
    out["dist_telecom_site_km"] = nearest(grid, tele)[0]
    out["n_comm_mast_k1"] = count_in_hex(grid, p[p["cat"] == "comm_mast"], resolution, k=1)
    pub = p[p["cat"].isin(PUBLIC_CATS)].reset_index(drop=True)
    out["n_public"] = count_in_hex(grid, pub, resolution)
    out["dist_public_km"] = nearest(grid, pub)[0]
    out["dist_townhall_km"] = nearest(grid, p[p["cat"] == "townhall"].reset_index(drop=True))[0]
    return out
