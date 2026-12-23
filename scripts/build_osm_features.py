"""OSM infrastructure features per hex: roads, buildings, telecom exchanges (+ special land use).

Usage:  python scripts/build_osm_features.py [--res 8] [--pbf ...] [--reread]
Needs:  data/raw/osm/turkey-latest.osm.pbf; optional data/interim/landuse_r{res}.parquet
        (scripts/build_landuse.py) for share_special
Writes: data/interim/osm_points_{major,minor,local,building,telecom}.parquet  (cache of the OSM pass)
        data/interim/osm_features_r{res}.parquet  (merged into the model table by build_features.py)
"""
import time

import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.osm_features import infra_features, read_osm_infra

KEYS = ("major", "minor", "local", "building", "telecom")
STEP_KM = 0.1


def main() -> None:
    cfg = load_config()
    a, res, _ = resolution_args(cfg, extra=[(("--pbf",), {"default": None}),
                                            (("--reread",), {"action": "store_true"})])
    inter = cfg["paths"]["interim"]
    pbf = a.pbf or cfg["paths"]["raw"] / "osm" / "turkey-latest.osm.pbf"
    cache = {k: inter / f"osm_points_{k}.parquet" for k in KEYS}

    t0 = time.time()
    if all(p.exists() for p in cache.values()) and not a.reread:
        infra = {k: pd.read_parquet(p) for k, p in cache.items()}
        print("Read cached OSM points")
    else:
        print("Reading", pbf, "(several minutes)")
        infra = read_osm_infra(pbf, STEP_KM)
        for k, p in cache.items():
            infra[k].to_parquet(p, index=False)
        print(f"OSM pass done in {time.time() - t0:.0f} s")
    for k in ("major", "minor", "local"):
        print(f"  {k:8s} roads: {len(infra[k]) * STEP_KM:>10,.0f} km")
    print(f"  buildings     : {len(infra['building']):>10,}")
    print(f"  telecom       : {len(infra['telecom']):>10,}")

    grid = pd.read_parquet(inter / f"grid_r{res}.parquet", columns=["h3", "lat", "lon"])
    feats = infra_features(grid, infra, res, STEP_KM)
    lu_path = inter / f"landuse_r{res}.parquet"
    if lu_path.exists():
        lu = pd.read_parquet(lu_path, columns=["h3", "share_special"])
        feats = feats.merge(lu, on="h3", how="left").fillna({"share_special": 0.0})
    else:
        print(f"Warning: {lu_path.name} missing – share_special skipped (run build_landuse.py)")
    out = inter / f"osm_features_r{res}.parquet"
    feats.to_parquet(out, index=False)
    print(f"\n{len(feats):,} hexes in {time.time() - t0:.0f} s -> {out}")
    print(feats.drop(columns="h3").describe(percentiles=[0.1, 0.5, 0.9]).T.round(2).to_string())


if __name__ == "__main__":
    main()
