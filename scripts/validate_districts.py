"""District-level external check: WorldPop vs TÜİK, and our data / model vs SEGE-2022.

Usage:  python scripts/validate_districts.py
Needs:  data/interim/districts_r8.parquet (build_districts.py), features_r8 / predictions parquet,
        data/reference/sege_2022_district.csv and tuik_district_2025.csv
Writes: data/processed/validation_districts.csv       (one row per district, 973)
        data/processed/validation_districts_corr.csv  (Spearman correlations)
        data/processed/validation_districts_tiers.csv (population-weighted measures per SEGE tier)
SEGE is not a model input, but it includes ADSL subscriptions per household, so part of any
link with broadband measures is built into SEGE ("external", not "independent").
"""
import pandas as pd

from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.districts import DISTRICT_PAIRS, district_table, tier_summary
from gapmap.province_check import correlations


def main() -> None:
    cfg = load_config()
    _, res, sfx = resolution_args(cfg)
    proc, inter, ref = cfg["paths"]["processed"], cfg["paths"]["interim"], REPO_ROOT / "data" / "reference"
    hexes = (pd.read_parquet(proc / f"predictions{sfx}.parquet",
                             columns=["h3", "population", "status", "p_underserved", "risk_band"])
             .merge(pd.read_parquet(proc / f"features_r{res}.parquet",
                                    columns=["h3", "fixed_tests", "fixed_download_kbps"]), on="h3", how="left")
             .merge(pd.read_parquet(inter / f"districts_r{res}.parquet", columns=["h3", "district_key"]), on="h3"))
    table = district_table(hexes.rename(columns={"district_key": "key"}),
                           pd.read_csv(ref / "sege_2022_district.csv"), pd.read_csv(ref / "tuik_district_2025.csv"))
    corr = correlations(table, DISTRICT_PAIRS)
    tiers = tier_summary(table)
    table.to_csv(proc / "validation_districts.csv", index=False)
    corr.to_csv(proc / "validation_districts_corr.csv", index=False)
    tiers.to_csv(proc / "validation_districts_tiers.csv", index=False)

    pd.set_option("display.width", 220)
    r = table["worldpop_over_tuik"]
    print(f"{len(table)} districts. WorldPop / TÜİK: median {r.median():.3f}, within ±10% {r.between(0.9, 1.1).mean():.1%}, "
          f"within ±25% {r.between(0.75, 1.25).mean():.1%}")
    print("Lowest:", table.nsmallest(5, "worldpop_over_tuik")[["province", "district", "tuik_population", "worldpop_over_tuik"]].round(2).to_string(index=False))
    print("Highest:", table.nlargest(5, "worldpop_over_tuik")[["province", "district", "tuik_population", "worldpop_over_tuik"]].round(2).to_string(index=False))
    print("\nSpearman:")
    print(corr[["x", "y", "kind", "n", "spearman", "p_value"]].round(3).to_string(index=False))
    print("\nBy SEGE tier (1 = most developed), population-weighted:")
    cols = ["sege_tier", "districts", "population", "measured_share", "slow_share_measured", "risk_share",
            "high_band_share", "tests_per_100_people"]
    print(tiers[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
