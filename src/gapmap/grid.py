"""H3 hexagon grid for Turkey."""
from __future__ import annotations

import json
from pathlib import Path

import h3
import pandas as pd


def load_boundary_geojson(path: str | Path) -> dict:
    """Read a GeoJSON file and return the geometry of its first feature (or the geometry itself)."""
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    if gj.get("type") == "FeatureCollection":
        return gj["features"][0]["geometry"]
    if gj.get("type") == "Feature":
        return gj["geometry"]
    return gj


def polygon_to_cells(geometry: dict, resolution: int) -> list[str]:
    """All H3 cells whose centre lies inside the (Multi)Polygon geometry."""
    return list(h3.geo_to_cells(geometry, resolution))


def build_grid(geometry: dict, resolution: int) -> pd.DataFrame:
    """Grid table: one row per hex with centre coordinates and area."""
    cells = polygon_to_cells(geometry, resolution)
    lat, lon = zip(*(h3.cell_to_latlng(c) for c in cells)) if cells else ((), ())
    return pd.DataFrame(
        {
            "h3": cells,
            "lat": lat,
            "lon": lon,
            "area_km2": [h3.cell_area(c, unit="km^2") for c in cells],
        }
    )


def latlng_to_cells(lat, lon, resolution: int) -> list[str]:
    """Vectorised helper: arrays of lat/lon -> list of H3 cell ids."""
    return [h3.latlng_to_cell(a, b, resolution) for a, b in zip(lat, lon)]


def to_parent(cells, resolution: int) -> list[str]:
    return [h3.cell_to_parent(c, resolution) for c in cells]
