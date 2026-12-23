"""Overture Maps building footprints -> count and footprint area per H3 cell.

Overture's buildings theme conflates OpenStreetMap with machine-learned footprints (in Turkey:
Microsoft ML Buildings; OSM wins where both exist). We keep the OSM / ML split because OSM
building mapping is very uneven across provinces (55× per person, see README), so a feature built
from all footprints must be checked for the same bias.

The query reads the public GeoParquet on S3 with DuckDB (httpfs, spatial, h3 community
extension); row-group statistics on `bbox` limit the download to the Turkey area.
Footprint area = ST_Area_Spheroid of the real polygon. (Burak's version estimated it from the
bounding box × 0.72; on a 0.1° Ankara sample the real / bbox ratio was 0.56 for OSM and 0.52 for
ML footprints, so that estimate was ~35–40% too high.)
Licence: CDLA-Permissive-2.0 (OSM-derived parts ODbL) – attribute Overture Maps Foundation and
OpenStreetMap contributors.
Adapted from Burak Evren's GapMap-Turkiye (src/gapmap/buildings.py, MIT).
"""
from __future__ import annotations

import pandas as pd

BUILDING_COLUMNS = ["h3", "n_buildings", "building_m2", "n_buildings_osm"]
MAX_BBOX_DEG = 0.05       # drop broken giant polygons (~4 km); real buildings are far smaller


def overture_buildings_url(release: str) -> str:
    return f"s3://overturemaps-us-west-2/release/{release}/theme=buildings/type=building/*"


def overture_buildings_sql(release: str, bbox, resolution: int) -> str:
    """SQL that aggregates Overture buildings inside bbox to H3 cells (bbox centre -> cell)."""
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    return f"""
        SELECT
            h3_h3_to_string(h3_latlng_to_cell(
                (bbox.ymin + bbox.ymax) / 2, (bbox.xmin + bbox.xmax) / 2, {int(resolution)})) AS h3,
            COUNT(*)::BIGINT AS n_buildings,
            SUM(ST_Area_Spheroid(geometry)) AS building_m2,
            (COUNT(*) FILTER (WHERE sources[1].dataset = 'OpenStreetMap'))::BIGINT AS n_buildings_osm
        FROM read_parquet('{overture_buildings_url(release)}', hive_partitioning = 1)
        WHERE bbox.xmin >= {min_lon} AND bbox.xmax <= {max_lon}
          AND bbox.ymin >= {min_lat} AND bbox.ymax <= {max_lat}
          AND bbox.xmax - bbox.xmin < {MAX_BBOX_DEG}
          AND bbox.ymax - bbox.ymin < {MAX_BBOX_DEG}
          AND NOT coalesce(is_underground, false)
        GROUP BY 1
    """


def fetch_overture_buildings(release: str, bbox, resolution: int, threads: int = 8) -> pd.DataFrame:
    """Run the aggregation (network: reads Turkey's row groups of the global file)."""
    import duckdb

    con = duckdb.connect()
    try:
        con.execute("INSTALL httpfs; LOAD httpfs; SET s3_region = 'us-west-2';")
        con.execute("INSTALL spatial; LOAD spatial; SET geometry_always_xy = true;")
        con.execute("INSTALL h3 FROM community; LOAD h3;")
        con.execute(f"SET threads = {int(max(1, threads))};")
        df = con.execute(overture_buildings_sql(release, bbox, resolution)).df()
    finally:
        con.close()
    return tidy_buildings(df)


def tidy_buildings(df: pd.DataFrame, valid_cells=None) -> pd.DataFrame:
    """Types, rounding and an optional filter to the country grid."""
    out = df.copy()
    if valid_cells is not None:
        out = out[out["h3"].isin(valid_cells)]
    out["n_buildings"] = out["n_buildings"].astype("int64")
    out["n_buildings_osm"] = out["n_buildings_osm"].astype("int64")
    out["building_m2"] = out["building_m2"].astype(float).round(1)
    return out[BUILDING_COLUMNS].sort_values("h3").reset_index(drop=True)


def province_spread(table: pd.DataFrame, count_col: str, min_people: float = 1.0) -> pd.DataFrame:
    """Count per 1,000 people by province (needs columns province, population, count_col).

    Used to check whether a building count tracks people evenly or follows mapping effort.
    """
    t = table[table["population"] >= min_people]
    g = t.groupby("province").agg(people=("population", "sum"), n=(count_col, "sum"))
    g["per_1000"] = 1000 * g["n"] / g["people"]
    return g.sort_values("per_1000")
