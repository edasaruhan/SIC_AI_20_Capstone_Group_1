"""Recommend expansion zones with greedy maximal coverage.

Usage:  python scripts/select_sites.py [--n 50]     (after train_classifier.py)
Reads:  data/processed/predictions.parquet, features_r{res}.parquet (province)
Writes: data/processed/sites.parquet and sites.csv

Demand of a hex = population × risk × (1 − special land-use share), where risk = 1 for
measured underserved hexes, 0 for measured served hexes and P(slow) for unmeasured hexes.
The land-use factor (data/interim/landuse_r{res}.parquet from build_landuse.py; skipped with a
warning if missing) removes WorldPop people placed in OSB / industrial / airport / military /
port areas. Demand is summed into siting-resolution cells (res 6, ~39 km² in Turkey); a chosen
zone covers its own cell + k rings.
'Risk-weighted people' is a ranking score, not a count of people below 10 Mb/s.
"""
import h3
import numpy as np
import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.landuse import residential_factor
from gapmap.siting import greedy_max_coverage


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--n",), {"type": int, "default": cfg["siting"]["budget_sites"]})])
    sres, k = cfg["grid"]["siting_resolution"], cfg["siting"]["coverage_k"]
    proc = cfg["paths"]["processed"]
    p = pd.read_parquet(proc / f"predictions{sfx}.parquet")
    feats = pd.read_parquet(proc / f"features_r{res}.parquet", columns=["h3", "province"])
    p = p.merge(feats, on="h3", how="left")

    risk = np.select([p.status == "underserved", p.status == "served", p.status == "unmeasured"],
                     [1.0, 0.0, p.p_underserved], 0.0)
    lu_path = cfg["paths"]["interim"] / f"landuse_r{res}.parquet"
    landuse = None
    if cfg["siting"].get("discount_special_landuse", True):
        if lu_path.exists():
            landuse = pd.read_parquet(lu_path, columns=["h3", "share_special"])
        else:
            print(f"WARNING: {lu_path.name} missing – no land-use correction (run scripts/build_landuse.py)")
    factor = residential_factor(p["h3"], landuse)
    p["demand"] = p["population"] * risk * factor
    p["special"] = (factor <= 0.5).astype(int)           # at least half special land use
    removed = (p["population"] * risk * (1 - factor)).sum()
    if landuse is not None:
        print(f"Land-use correction removed {removed:,.0f} risk-weighted people "
              f"({100 * removed / (p['population'] * risk).sum():.1f}%)")
    p["parent"] = [h3.cell_to_parent(c, sres) for c in p["h3"]]
    cell = p.groupby("parent").agg(demand=("demand", "sum"), population=("population", "sum"),
                                   province=("province", lambda s: s.mode().iat[0] if s.notna().any() else None),
                                   underserved_hexes=("status", lambda s: int((s == "underserved").sum())),
                                   special_landuse_hexes=("special", "sum"),
                                   unmeasured_people=("population", lambda s: 0))
    um = p[p.status == "unmeasured"].groupby("parent")["population"].sum()
    cell["unmeasured_people"] = um.reindex(cell.index).fillna(0)

    sites = greedy_max_coverage(cell["demand"], n_sites=a.n, k=k)
    if sites.empty:
        raise SystemExit("No demand found – run train_model.py and train_classifier.py first")
    lat, lon = zip(*(h3.cell_to_latlng(c) for c in sites["h3"]))
    sites["lat"], sites["lon"] = lat, lon
    zone_cells = [list(set(h3.grid_disk(c, k)) & set(cell.index)) for c in sites["h3"]]
    sites["province"] = cell.loc[sites["h3"], "province"].to_numpy()
    sites["people_in_zone"] = [cell.loc[z, "population"].sum() for z in zone_cells]
    sites["unmeasured_people_in_zone"] = [cell.loc[z, "unmeasured_people"].sum() for z in zone_cells]
    sites["underserved_hexes_in_zone"] = [int(cell.loc[z, "underserved_hexes"].sum()) for z in zone_cells]
    sites["special_landuse_hexes_in_zone"] = [int(cell.loc[z, "special_landuse_hexes"].sum()) for z in zone_cells]
    sites = sites.rename(columns={"h3": "h3_r6", "gain": "risk_weighted_people",
                                  "cumulative": "cumulative_risk_weighted_people"})
    sites.to_parquet(proc / f"sites{sfx}.parquet", index=False)
    sites.to_csv(proc / f"sites{sfx}.csv", index=False)

    total = cell["demand"].sum()
    print(f"{len(sites)} zones cover {100 * sites.cumulative_risk_weighted_people.iloc[-1] / total:.1f}% "
          f"of all risk-weighted people ({total:,.0f})")
    show = sites[["rank", "province", "people_in_zone", "unmeasured_people_in_zone",
                  "underserved_hexes_in_zone", "risk_weighted_people", "lat", "lon"]].head(15)
    print(show.round({"people_in_zone": 0, "unmeasured_people_in_zone": 0, "risk_weighted_people": 0,
                      "lat": 3, "lon": 3}).to_string(index=False))
    print("->", proc / f"sites{sfx}.parquet", "and .csv")


if __name__ == "__main__":
    main()
