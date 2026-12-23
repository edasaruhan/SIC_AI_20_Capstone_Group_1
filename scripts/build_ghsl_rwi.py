"""GHSL built-up height / volume and Meta RWI per hex.

Usage:  python scripts/build_ghsl_rwi.py [--res 8]      (after scripts/download_ghsl_rwi.py)
Writes: data/interim/ghsl_r{res}.parquet  h3, ghsl_height_m (mean over built pixels, 2018),
            ghsl_height_max_m, ghsl_volume_m3 (sum, 2020), ghsl_built_px (pixels with height > 0)
        data/interim/rwi_r{res}.parquet   h3, rwi, rwi_error, rwi_dist_km
Tested as model features in Dec 2026, not adopted (README "Key findings").
"""
import time

import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.rasters import combine_stats, raster_stats_to_h3
from gapmap.wealth import rwi_to_cells


def stats(tifs, res, bbox, cells):
    return combine_stats([raster_stats_to_h3(p, res, bbox=bbox, valid_cells=cells) for p in tifs])


def main() -> None:
    cfg = load_config()
    _, res, _ = resolution_args(cfg)
    raw, inter = cfg["paths"]["raw"], cfg["paths"]["interim"]
    grid = pd.read_parquet(inter / f"grid_r{res}.parquet", columns=["h3", "lat", "lon"])
    cells = set(grid["h3"])
    bbox = cfg["ookla"]["bbox"]
    t0 = time.time()

    h_tifs = sorted((raw / "ghsl").glob("GHS_BUILT_H_*.tif"))
    v_tifs = sorted((raw / "ghsl").glob("GHS_BUILT_V_*.tif"))
    if not h_tifs or not v_tifs:
        raise SystemExit("GHSL tiles missing – run scripts/download_ghsl_rwi.py")
    h = stats(h_tifs, res, bbox, cells)
    v = stats(v_tifs, res, bbox, cells)
    ghsl = grid[["h3"]].merge(
        h.assign(ghsl_height_m=(h["sum"] / h["n"]).round(2), ghsl_height_max_m=h["max"].round(1))
         .rename(columns={"n": "ghsl_built_px"})[["h3", "ghsl_height_m", "ghsl_height_max_m", "ghsl_built_px"]],
        on="h3", how="left",
    ).merge(v.rename(columns={"sum": "ghsl_volume_m3"})[["h3", "ghsl_volume_m3"]], on="h3", how="left")
    ghsl = ghsl.fillna(0.0)
    ghsl["ghsl_built_px"] = ghsl["ghsl_built_px"].astype("int64")
    ghsl["ghsl_volume_m3"] = ghsl["ghsl_volume_m3"].round(0)
    path = inter / f"ghsl_r{res}.parquet"
    ghsl.to_parquet(path, index=False)
    print(f"GHSL: {(ghsl['ghsl_built_px'] > 0).sum():,} hexes with built pixels, "
          f"{(ghsl['ghsl_volume_m3'] > 0).sum():,} with volume ({time.time() - t0:.0f} s) -> {path}")

    rwi_csv = raw / "rwi" / "turkey_relative_wealth_index.csv"
    rwi_raw = pd.read_csv(rwi_csv)
    idw = cfg["layers"]["rwi_idw"]
    rwi = rwi_to_cells(rwi_raw, grid, k=idw["k"], max_km=idw["max_km"], fallback_km=idw["fallback_km"])
    path = inter / f"rwi_r{res}.parquet"
    rwi.to_parquet(path, index=False)
    print(f"RWI: {len(rwi_raw):,} tiles (rwi {rwi_raw['rwi'].min():.2f} … {rwi_raw['rwi'].max():.2f}) -> "
          f"{rwi['rwi'].notna().sum():,} of {len(rwi):,} hexes ({time.time() - t0:.0f} s) -> {path}")

    feats = cfg["paths"]["processed"] / f"features_r{res}.parquet"
    if feats.exists():
        t = pd.read_parquet(feats, columns=["h3", "population"]).merge(ghsl, on="h3").merge(rwi, on="h3")
        inh = t[t["population"] >= 1]
        print(f"\nInhabited hexes: {len(inh):,}; with GHSL built pixels {(inh['ghsl_built_px'] > 0).mean():.1%}, "
              f"with RWI {inh['rwi'].notna().mean():.1%} (people covered "
              f"{inh.loc[inh['rwi'].notna(), 'population'].sum() / inh['population'].sum():.1%})")
        print("Spearman with population:",
              {c: round(inh[c].corr(inh["population"], method="spearman"), 3)
               for c in ("ghsl_volume_m3", "ghsl_height_m", "rwi")})


if __name__ == "__main__":
    main()
