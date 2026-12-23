"""VIIRS night lights per hex from the EOG annual VNL composite.

Usage:  python scripts/build_viirs.py [--res 8] [--file data/raw/viirs/VNL_...average_masked.dat.tif.gz]
Needs:  the global annual file, downloaded by hand from https://eogdata.mines.edu/products/vnl/
        (free account; see data/README.md) into data/raw/viirs/. The newest file is used by default.
Writes: data/interim/viirs_tur.tif (Turkey window, once) and data/interim/viirs_r{res}.parquet
        (h3, viirs_mean, viirs_max, viirs_log, viirs_px).
Tested as a model feature in Dec 2026, not adopted (README "Key findings"). The raster is the app's night-lights background.
"""
import time
from pathlib import Path

import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.nightlights import extract_window, viirs_to_cells


def main() -> None:
    cfg = load_config()
    a, res, _ = resolution_args(cfg, extra=[(("--file",), {"default": None})])
    raw, inter = cfg["paths"]["raw"], cfg["paths"]["interim"]
    src = Path(a.file) if a.file else max((raw / "viirs").glob("VNL_*average_masked*.tif*"), default=None)
    if src is None:
        raise SystemExit("No VNL file in data/raw/viirs/ – see data/README.md")
    t0 = time.time()
    tur = inter / f"viirs_tur_{src.name.split('_')[2]}.tif"          # e.g. viirs_tur_2025.tif
    if not tur.exists():
        print(f"Cutting Turkey out of {src.name} (reads the gzip up to Turkey's rows) ...", flush=True)
        extract_window(src, cfg["ookla"]["bbox"], tur)
    print(f"{tur.name} ready ({time.time() - t0:.0f} s)")

    grid = pd.read_parquet(inter / f"grid_r{res}.parquet", columns=["h3", "lat", "lon"])
    v = viirs_to_cells(tur, grid, res)
    path = inter / f"viirs_r{res}.parquet"
    v.to_parquet(path, index=False)
    print(f"{len(v):,} hexes, {(v['viirs_px'] == 0).sum():,} filled from the hex centre, "
          f"{(v['viirs_mean'] > 0).mean():.1%} lit ({time.time() - t0:.0f} s) -> {path}")
    print(v[["viirs_mean", "viirs_max", "viirs_px"]].describe(percentiles=[0.5, 0.9, 0.99]).T.round(2).to_string())

    feats = cfg["paths"]["processed"] / f"features_r{res}.parquet"
    if feats.exists():
        t = pd.read_parquet(feats, columns=["h3", "population", "fixed_tests"]).merge(v, on="h3")
        inh = t[t["population"] >= 1]
        print(f"\nInhabited hexes: {(inh['viirs_mean'] > 0).mean():.1%} lit "
              f"({inh.loc[inh['viirs_mean'] > 0, 'population'].sum() / inh['population'].sum():.1%} of people); "
              f"Spearman with population {inh['viirs_mean'].corr(inh['population'], method='spearman'):.3f}, "
              f"with fixed tests {inh['viirs_mean'].corr(inh['fixed_tests'].fillna(0), method='spearman'):.3f}")


if __name__ == "__main__":
    main()
