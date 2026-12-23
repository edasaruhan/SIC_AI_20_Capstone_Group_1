"""Cell registry (MLS archive + OpenCelliD) and LTE eNodeB site estimates.

Usage:  python scripts/build_towers.py [--res 8]
Needs:  data/raw/mls/MLS-full-cell-export-final.csv.gz (data/README.md), data/interim/opencellid_tur.parquet
Writes: data/interim/mls_tur.parquet (cache of the MLS scan), cells_registry.parquet (one row per cell),
        lte_sites.parquet (LTE cells grouped by eNodeB, with position spread),
        cell_groups.parquet (GSM / UMTS / NR cells grouped per operator in ~400 m squares; map layer)
The model's cell features still come from opencellid_tur.parquet; registry-based candidates
were tested in Dec 2026 and not adopted (README "Key findings").
"""
import time

import h3
import numpy as np
import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.towers import cell_groups, lte_sites, merge_sources, read_mls


def in_grid(df: pd.DataFrame, res: int, cells: set) -> np.ndarray:
    return np.array([h3.latlng_to_cell(a, b, res) in cells for a, b in zip(df["lat"], df["lon"])])


def main() -> None:
    cfg = load_config()
    _, res, _ = resolution_args(cfg)
    raw, inter = cfg["paths"]["raw"], cfg["paths"]["interim"]
    oc = cfg["opencellid"]
    t0 = time.time()

    mls_cache = inter / "mls_tur.parquet"
    if mls_cache.exists():
        mls = pd.read_parquet(mls_cache)
    else:
        print("Scanning the MLS archive for MCC 286 (a few minutes) ...", flush=True)
        mls = read_mls(raw / "mls" / "MLS-full-cell-export-final.csv.gz", oc["mcc"], oc["operators"],
                       oc["radios"], cfg["ookla"]["bbox"])
        mls.to_parquet(mls_cache, index=False)
    ocid = pd.read_parquet(inter / "opencellid_tur.parquet").assign(source="OpenCelliD")
    print(f"MLS {len(mls):,} cells, OpenCelliD {len(ocid):,} cells ({time.time() - t0:.0f} s)")

    reg = merge_sources(mls, ocid)
    cells = set(pd.read_parquet(inter / f"grid_r{res}.parquet", columns=["h3"])["h3"])
    keep = in_grid(reg, res, cells)
    print(f"Merged: {len(reg):,} unique cells, {(~keep).sum():,} outside Turkey dropped")
    reg = reg[keep].reset_index(drop=True)
    reg["updated_year"] = pd.to_datetime(reg["updated"], unit="s").dt.year
    reg.to_parquet(inter / "cells_registry.parquet", index=False)

    sites = lte_sites(reg)
    sites.to_parquet(inter / "lte_sites.parquet", index=False)
    groups = cell_groups(reg)
    groups.to_parquet(inter / "cell_groups.parquet", index=False)

    print("\nCells by operator × radio:")
    print(pd.crosstab(reg["operator"], reg["radio"], margins=True).to_string())
    print("\nCells by source:", reg["source"].value_counts().to_dict())
    print("Last updated:", reg["updated_year"].value_counts().sort_index().to_dict())
    east = (reg["lon"] >= 36).mean()
    print(f"East of 36° E: {east:.1%} of registry cells "
          f"(OpenCelliD alone: {(ocid['lon'] >= 36).mean():.1%}; ~28% of people live there)")
    burak_key = reg.assign(site=np.where(reg["radio"] == "LTE", reg["cell"] // 256,
                                         np.where(reg["radio"] == "NR", reg["cell"] // 4096, reg["cell"])))
    print(f"Burak's dedup key (operator, radio, area, eNodeB-or-cell) on this registry: "
          f"{len(burak_key.drop_duplicates(['operator', 'radio', 'area', 'site'])):,} (no OSM masts)")
    print(f"\nLTE eNodeB sites: {len(sites):,} ({sites.groupby('operator').size().to_dict()}); "
          f"cells per site median {sites['n_cells'].median():.0f}; position spread median "
          f"{sites['spread_km'].median():.2f} km, 90th pct {sites['spread_km'].quantile(0.9):.2f} km; "
          f"east of 36° E {(sites['lon'] >= 36).mean():.1%}")
    print("Cell groups (map layer, ~400 m squares):", groups["radio"].value_counts().to_dict(),
          "from cells:", groups.groupby("radio")["n_cells"].sum().to_dict())
    print(f"-> cells_registry.parquet, lte_sites.parquet, cell_groups.parquet ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
