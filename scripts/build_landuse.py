"""Special land use per hex from OpenStreetMap (OSB / industrial, airports, military, ports).

Usage:  python scripts/build_landuse.py [--res 8] [--pbf data/raw/osm/turkey-latest.osm.pbf]
Needs:  the Geofabrik Turkey extract (see data/README.md)
Writes: data/interim/osm_landuse_areas.parquet  (one row per OSM area, geometry as WKB)
        data/interim/landuse_r{res}.parquet      (h3, share_<class>, share_special, landuse_class)
Reading the OSM file takes several minutes; the areas table is cached and reused.
"""
import time

import pandas as pd
import shapely

from gapmap.config import load_config, resolution_args
from gapmap.landuse import CLASSES, hex_landuse, read_osm_areas


def main() -> None:
    cfg = load_config()
    a, res, _ = resolution_args(cfg, extra=[(("--pbf",), {"default": None}),
                                            (("--reread",), {"action": "store_true"})])
    interim = cfg["paths"]["interim"]
    pbf = a.pbf or cfg["paths"]["raw"] / "osm" / "turkey-latest.osm.pbf"
    cache = interim / "osm_landuse_areas.parquet"

    t0 = time.time()
    if cache.exists() and not a.reread:
        areas = pd.read_parquet(cache)
        areas["geometry"] = shapely.from_wkb(areas["geometry"])
        print(f"Read {len(areas):,} cached OSM areas from {cache.name}")
    else:
        print("Reading", pbf, "(several minutes)")
        areas = read_osm_areas(pbf)
        areas.assign(geometry=shapely.to_wkb(areas["geometry"])).to_parquet(cache, index=False)
        print(f"{len(areas):,} OSM areas in {time.time() - t0:.0f} s -> {cache}")
    print(areas["cls"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_string())

    grid = pd.read_parquet(interim / f"grid_r{res}.parquet", columns=["h3"])
    lu = hex_landuse(areas, res)
    lu = lu[lu["h3"].isin(set(grid["h3"]))]
    out = interim / f"landuse_r{res}.parquet"
    lu.to_parquet(out, index=False)
    print(f"\n{len(lu):,} hexes touch special land use; "
          f"{(lu.share_special >= 0.5).sum():,} are at least half covered ({time.time() - t0:.0f} s)")
    print("->", out)


if __name__ == "__main__":
    main()
