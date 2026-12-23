"""Province-level external check: our population, Ookla data and model risk vs BTK (and TÜİK).

Usage:  python scripts/validate_provinces.py [--res 8]
Needs:  data/processed/features_r{res}.parquet, data/processed/predictions.parquet,
        data/reference/btk_province_2025.csv,
        optional data/reference/tuik_province_2025.csv (columns province,population) for the
        WorldPop vs TÜİK population check – skipped if the file is missing.
Writes: data/processed/validation_provinces.csv       (one row per province)
        data/processed/validation_provinces_corr.csv  (Spearman correlations)

This is a plausibility check, not a ground-truth test: BTK publishes subscriptions, not speeds,
and the BTK rates are model features, so model-vs-BTK pairs are marked "circular".
"""
import pandas as pd

from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.province_check import correlations, province_table

TUIK_CSV = REPO_ROOT / "data" / "reference" / "tuik_province_2025.csv"


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg)
    proc = cfg["paths"]["processed"]

    feats = pd.read_parquet(proc / f"features_r{res}.parquet",
                            columns=["h3", "province", "fixed_tests", "fixed_download_kbps"])
    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet",
                           columns=["h3", "population", "status", "p_underserved", "risk_band"])
    btk = pd.read_csv(REPO_ROOT / cfg["context"]["btk_province_csv"])
    tuik = pd.read_csv(TUIK_CSV) if TUIK_CSV.exists() else None
    if tuik is None:
        print(f"No {TUIK_CSV.name} – skipping the WorldPop vs TÜİK population check.")

    table = province_table(pred.merge(feats, on="h3", how="left"), btk, tuik)
    corr = correlations(table)

    pd.set_option("display.width", 200)
    print(f"\n{len(table)} provinces. Spearman rank correlations:")
    print(corr.drop(columns="checks").round(3).to_string(index=False))

    show = ["province", "population", "fixed_bb_per100", "fiber_share", "tests_per_1000_subs",
            "ookla_speed_mbps", "measured_share", "risk_share"]
    if tuik is not None:
        show.insert(2, "worldpop_over_tuik")
    for col, label in [("tests_per_1000_subs", "Ookla tests per 1,000 BTK subscriptions"),
                       ("risk_share", "Risk-weighted share of people (model)")]:
        s = table.sort_values(col)[show]
        print(f"\n{label} – lowest 5 / highest 5:")
        print(pd.concat([s.head(5), s.tail(5)]).round(3).to_string(index=False))

    table.to_csv(proc / f"validation_provinces{sfx}.csv", index=False)
    corr.to_csv(proc / f"validation_provinces_corr{sfx}.csv", index=False)
    print(f"\nWrote validation_provinces{sfx}.csv and validation_provinces_corr{sfx}.csv")


if __name__ == "__main__":
    main()
