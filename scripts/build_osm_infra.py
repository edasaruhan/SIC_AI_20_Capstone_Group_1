"""OSM power lines, substations, railways, motorways, telecom sites and public institutions per hex.

Usage:  python scripts/build_osm_infra.py [--res 8] [--pbf ...] [--reread]
Needs:  data/raw/osm/turkey-latest.osm.pbf
Writes: data/interim/osm_infra_{points,power_line,railway,motorway}.parquet (cache of the OSM pass)
        data/interim/osm_infra_r{res}.parquet (map layer)
Tested as model features in Dec 2026, not adopted (README "Key findings").
"""
import time

import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.osm_infra import LINE_KEYS, infra2_features, read_osm_infra2

STEP_KM = 0.2


def main() -> None:
    cfg = load_config()
    a, res, _ = resolution_args(cfg, extra=[(("--pbf",), {"default": None}),
                                            (("--reread",), {"action": "store_true"})])
    inter = cfg["paths"]["interim"]
    pbf = a.pbf or cfg["paths"]["raw"] / "osm" / "turkey-latest.osm.pbf"
    cache = {k: inter / f"osm_infra_{k}.parquet" for k in ("points", *LINE_KEYS)}
    t0 = time.time()
    if all(p.exists() for p in cache.values()) and not a.reread:
        infra = {k: pd.read_parquet(p) for k, p in cache.items()}
        print("Read cached OSM infrastructure")
    else:
        print("Reading", pbf, "(several minutes)", flush=True)
        infra = read_osm_infra2(pbf, STEP_KM)
        for k, p in cache.items():
            infra[k].to_parquet(p, index=False)
        print(f"OSM pass done in {time.time() - t0:.0f} s")
    for k in LINE_KEYS:
        print(f"  {k:11s}: {len(infra[k]) * STEP_KM:>9,.0f} km")
    print("  points     :", infra["points"]["cat"].value_counts().to_dict())

    grid = pd.read_parquet(inter / f"grid_r{res}.parquet", columns=["h3", "lat", "lon"])
    feats = infra2_features(grid, infra, res)
    out = inter / f"osm_infra_r{res}.parquet"
    feats.to_parquet(out, index=False)
    print(f"\n{len(feats):,} hexes in {time.time() - t0:.0f} s -> {out}")
    print(feats.drop(columns="h3").describe(percentiles=[0.1, 0.5, 0.9]).T.round(2).to_string())


if __name__ == "__main__":
    main()
