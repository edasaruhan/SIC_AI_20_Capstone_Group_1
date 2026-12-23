"""Overture building footprints per hex (count, footprint area, OSM share).

Usage:  python scripts/build_buildings.py [--res 8]       (network; reads Overture on S3 with DuckDB)
Writes: data/interim/buildings_r{res}.parquet  (h3, n_buildings, building_m2, n_buildings_osm)
Prints a mapping-bias check: buildings per 1,000 people by province, all vs OSM-only.
Tested as a model feature in Dec 2026, not adopted (README "Key findings").
"""
import time

import pandas as pd

from gapmap.buildings import fetch_overture_buildings, province_spread, tidy_buildings
from gapmap.config import load_config, resolution_args


def main() -> None:
    cfg = load_config()
    _, res, _ = resolution_args(cfg)
    inter = cfg["paths"]["interim"]
    release = cfg["layers"]["overture_release"]
    grid = pd.read_parquet(inter / f"grid_r{res}.parquet", columns=["h3"])

    t0 = time.time()
    print(f"Overture buildings {release}, res {res} (reads Turkey's row groups from S3) ...", flush=True)
    raw = fetch_overture_buildings(release, cfg["ookla"]["bbox"], res)
    out = tidy_buildings(raw, valid_cells=set(grid["h3"]))
    path = inter / f"buildings_r{res}.parquet"
    out.to_parquet(path, index=False)
    n, n_osm = out["n_buildings"].sum(), out["n_buildings_osm"].sum()
    print(f"{n:,} buildings in {len(out):,} hexes ({raw['n_buildings'].sum() - n:,} outside the grid dropped), "
          f"{100 * n_osm / n:.1f}% from OSM, {out['building_m2'].sum() / 1e6:,.0f} km² footprint "
          f"in {time.time() - t0:.0f} s -> {path}")

    feats = cfg["paths"]["processed"] / f"features_r{res}.parquet"
    if not feats.exists():
        return
    t = pd.read_parquet(feats, columns=["h3", "population", "province"]).merge(out, on="h3", how="left").fillna(0)
    inh = t[t["population"] >= 1]
    print(f"\nInhabited hexes with no building: {(inh['n_buildings'] == 0).mean():.1%} (all sources), "
          f"{(inh['n_buildings_osm'] == 0).mean():.1%} (OSM only)")
    for col in ("n_buildings", "n_buildings_osm"):
        s = province_spread(t, col)["per_1000"]
        print(f"{col}: per 1,000 people by province min {s.iloc[0]:.0f} ({s.index[0]}), "
              f"median {s.median():.0f}, max {s.iloc[-1]:.0f} ({s.index[-1]}), max/min {s.iloc[-1] / s.iloc[0]:.1f}×")


if __name__ == "__main__":
    main()
