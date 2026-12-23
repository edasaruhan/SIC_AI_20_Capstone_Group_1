"""Build the H3 grids for Turkey and save them as Parquet.

Usage:  python scripts/build_grid.py                 (analysis + siting resolution from config)
        python scripts/build_grid.py --res 8 --simplify 0.001
Needs:  data/external/turkey_adm0.geojson  (see data/README.md)
--simplify D smooths the outline by D degrees first (0.001° ≈ 100 m). Polyfill time grows with
the number of outline vertices × cells, so this makes res 8 much faster; 0 = exact outline.
"""
import argparse
import time

from shapely.geometry import mapping, shape

from gapmap.config import load_config
from gapmap.grid import build_grid, load_boundary_geojson


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, nargs="*", help="resolution(s) to build (default: from config)")
    ap.add_argument("--simplify", type=float, default=0.0, help="outline simplification in degrees")
    a = ap.parse_args()
    geom = load_boundary_geojson(cfg["paths"]["boundary"])
    if a.simplify:
        geom = mapping(shape(geom).simplify(a.simplify, preserve_topology=True))
    out_dir = cfg["paths"]["interim"]
    out_dir.mkdir(parents=True, exist_ok=True)
    resolutions = a.res or [cfg["grid"]["analysis_resolution"], cfg["grid"]["siting_resolution"]]
    for res in resolutions:
        t0 = time.time()
        grid = build_grid(geom, res)
        path = out_dir / f"grid_r{res}.parquet"
        grid.to_parquet(path, index=False)
        print(f"res {res}: {len(grid):,} cells, mean area {grid.area_km2.mean():.2f} km² "
              f"({time.time() - t0:.0f} s) -> {path}")


if __name__ == "__main__":
    main()
