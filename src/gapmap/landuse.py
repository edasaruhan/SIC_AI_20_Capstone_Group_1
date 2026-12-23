"""Special land use from OpenStreetMap: industrial zones (OSB), airports, military areas, ports.

Hexes in such areas can get misleading results: few residents in WorldPop, business or dedicated
lines instead of home broadband, and few residential speed tests. We measure how much of each
hex is covered by each class so the pipeline can flag (or exclude) them.

OSM data © OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import re

import h3
import numpy as np
import pandas as pd
import shapely
from shapely import wkb

CLASSES = ["osb", "industrial", "airport", "military", "port"]
OSB_NAME = re.compile(r"organi[sz]e\s+sanayi|\bOSB\b|organized\s+industrial", re.IGNORECASE)


def classify(tags: dict) -> str | None:
    """Land-use class of one OSM area from its tags (None = not relevant)."""
    landuse, industrial = tags.get("landuse"), tags.get("industrial")
    if tags.get("aeroway") == "aerodrome":
        return "airport"
    if landuse == "military":
        return "military"
    if landuse == "port" or industrial == "port":
        return "port"
    if landuse == "industrial":
        name = " ".join(tags.get(k, "") for k in ("name", "official_name", "short_name", "alt_name"))
        return "osb" if OSB_NAME.search(name) else "industrial"
    return None


def read_osm_areas(pbf_path) -> pd.DataFrame:
    """All relevant OSM areas as rows (cls, name, osm_id, geometry as shapely)."""
    import osmium

    fab = osmium.geom.WKBFactory()
    rows = []
    fp = (osmium.FileProcessor(str(pbf_path))
          .with_areas(osmium.filter.KeyFilter("landuse", "aeroway", "industrial"))
          .with_filter(osmium.filter.EntityFilter(osmium.osm.AREA)))
    for obj in fp:
        tags = dict(obj.tags)
        cls = classify(tags)
        if cls is None:
            continue
        try:
            geom = wkb.loads(fab.create_multipolygon(obj), hex=True)
        except Exception:          # broken geometry in OSM – skip
            continue
        rows.append({"cls": cls, "name": tags.get("name", ""), "osm_id": obj.orig_id(),
                     "from_way": obj.from_way(), "geometry": geom})
    return pd.DataFrame(rows)


def residential_factor(h3_ids: pd.Series, landuse: pd.DataFrame | None) -> np.ndarray:
    """1 − share of the hex covered by special land use (0 for a hex fully inside an OSB/airport).

    WorldPop's constrained model puts people into every building, factories included, so
    population inside OSBs, airports etc. is overstated. Assumption: people live only on the
    non-special part of a hex. Hexes not in `landuse` get factor 1."""
    if landuse is None or landuse.empty:
        return np.ones(len(h3_ids))
    share = pd.Series(landuse["share_special"].to_numpy(), index=landuse["h3"])
    return (1.0 - share.reindex(h3_ids).fillna(0.0).clip(0.0, 1.0)).to_numpy()


def _hex_polygon(cell: str) -> shapely.Polygon:
    return shapely.Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(cell)])


def coverage_by_hex(geoms, resolution: int) -> pd.Series:
    """Share of each hex covered by the union of `geoms` (lon/lat shapely geometries).
    Shares are computed in degree space; at hex size this equals the area share."""
    union = shapely.union_all(shapely.make_valid(np.asarray(geoms, dtype=object)))
    parts = shapely.get_parts(union)
    share: dict[str, float] = {}
    for part in parts:
        if part.geom_type not in ("Polygon", "MultiPolygon") or part.is_empty:
            continue
        shape = h3.geo_to_h3shape(part.__geo_interface__)
        cells = h3.h3shape_to_cells_experimental(shape, resolution, contain="overlap")
        for c in cells:
            hp = _hex_polygon(c)
            a = part.intersection(hp).area / hp.area
            if a > 0:
                share[c] = share.get(c, 0.0) + a
    return pd.Series(share, dtype="float64").clip(upper=1.0)


def hex_landuse(areas: pd.DataFrame, resolution: int) -> pd.DataFrame:
    """One row per touched hex: share of each class, share of all special land use together
    (union, so overlapping classes are not counted twice) and the dominant class."""
    out = pd.DataFrame()
    for cls in CLASSES:
        sub = areas[areas["cls"] == cls]
        if sub.empty:
            continue
        out = out.join(coverage_by_hex(sub["geometry"].tolist(), resolution).rename(f"share_{cls}"), how="outer")
    for cls in CLASSES:
        if f"share_{cls}" not in out:
            out[f"share_{cls}"] = 0.0
    out = out.fillna(0.0)
    shares = out[[f"share_{c}" for c in CLASSES]]
    special = coverage_by_hex(areas["geometry"].tolist(), resolution) if len(areas) else pd.Series(dtype="float64")
    out["share_special"] = special.reindex(out.index).fillna(0.0)
    out["landuse_class"] = shares.idxmax(axis=1).str.removeprefix("share_")
    return out.rename_axis("h3").reset_index()
