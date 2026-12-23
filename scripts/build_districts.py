"""District (ilçe) of every hex from geoBoundaries ADM2.

Usage:  python scripts/build_districts.py [--res 8]
Needs:  data/external/turkey_adm2.geojson and turkey_adm1.geojson (data/README.md),
        data/reference/tuik_district_2025.csv (official district names)
Writes: data/interim/districts_r{res}.parquet  (h3, district_key, district, district_province)
"""
import time

import pandas as pd

from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.context import assign_province
from gapmap.districts import add_key, adm2_table


def main() -> None:
    cfg = load_config()
    _, res, _ = resolution_args(cfg)
    ext, inter = cfg["paths"]["external"], cfg["paths"]["interim"]
    t0 = time.time()
    adm2 = adm2_table(ext / "turkey_adm2.geojson", cfg["paths"]["provinces"])
    names = add_key(pd.read_csv(REPO_ROOT / "data" / "reference" / "tuik_district_2025.csv"))
    missing = sorted(set(adm2["key"]) ^ set(names["key"]))
    if missing:
        raise SystemExit(f"ADM2 and the official district list do not match: {missing} – extend districts.ALIASES")
    grid = pd.read_parquet(inter / f"grid_r{res}.parquet", columns=["h3", "lat", "lon"])
    key = assign_province(grid, adm2["key"].tolist(), list(adm2.geometry))
    out = pd.DataFrame({"h3": grid["h3"], "district_key": key.to_numpy()})
    out = out.merge(names[["key", "district", "province"]].rename(
        columns={"key": "district_key", "province": "district_province"}), on="district_key", how="left")
    path = inter / f"districts_r{res}.parquet"
    out.to_parquet(path, index=False)
    print(f"{len(out):,} hexes -> {out['district_key'].nunique()} districts ({time.time() - t0:.0f} s) -> {path}")


if __name__ == "__main__":
    main()
