"""Terrain features per hex from Copernicus DEM GLO-90 tiles.

Usage:  python scripts/build_terrain.py [--res 8]     (after scripts/download_dem.py)
Writes: data/interim/terrain_r{res}.parquet  (h3, elev_mean_m, slope_mean_deg, elev_std_m)
        – merged into the model table by build_features.py
"""
import time

import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.terrain import terrain_from_tiles


def main() -> None:
    cfg = load_config()
    _, res, _ = resolution_args(cfg)
    tiles = sorted((cfg["paths"]["raw"] / "dem").glob("*.tif"))
    if not tiles:
        raise SystemExit("No DEM tiles in data/raw/dem/ – run scripts/download_dem.py")
    t0 = time.time()

    def progress(i, n):
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n} tiles ({time.time() - t0:.0f} s)", flush=True)

    terr = terrain_from_tiles(tiles, res, progress=progress)
    grid = pd.read_parquet(cfg["paths"]["interim"] / f"grid_r{res}.parquet", columns=["h3"])
    out = grid.merge(terr, on="h3", how="left")
    miss = out["elev_mean_m"].isna().sum()
    if miss:
        print(f"Warning: {miss:,} grid hexes got no DEM pixel – filled with 0 (should be coastal slivers only)")
        out = out.fillna(0.0)
    path = cfg["paths"]["interim"] / f"terrain_r{res}.parquet"
    out.to_parquet(path, index=False)
    print(f"{len(out):,} hexes in {time.time() - t0:.0f} s -> {path}")
    print(out.drop(columns="h3").describe(percentiles=[0.1, 0.5, 0.9]).T.round(1).to_string())


if __name__ == "__main__":
    main()
