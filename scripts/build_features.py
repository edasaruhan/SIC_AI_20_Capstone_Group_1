"""Build the model table data/processed/features_r{res}.parquet.

Usage:  python scripts/build_features.py [--year 2025] [--res 8]
Needs:  grid_r{res}, population_r{res}, opencellid_tur and ookla_{fixed,mobile}_{year}_r{res} parquet files
        in data/interim/ (a missing Ookla file is skipped with a warning); optional
        osm_features_r{res}.parquet from scripts/build_osm_features.py and
        terrain_r{res}.parquet from scripts/build_terrain.py; quarterly ookla_fixed_{year}q{1..4}
        and earlier-year ookla_fixed_{prior}_r{res} (+ quarterly) files (signals in config.yaml).
"""
import h3
import pandas as pd

from gapmap.build import build_feature_table
from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.context import assign_province, distance_to_places, load_provinces, province_features
from gapmap.forward import add_year_signals, year_files


def _read(path, required=True):
    if path.exists():
        return pd.read_parquet(path)
    if required:
        raise SystemExit(f"Missing {path} – run the earlier scripts first (see README quick start)")
    print(f"Warning: {path.name} not found, skipping")
    return None


def main() -> None:
    cfg = load_config()
    a, res, _ = resolution_args(cfg, extra=[(("--year",), {"type": int, "default": cfg["ookla"]["year"]})])
    inter = cfg["paths"]["interim"]

    table = build_feature_table(
        grid=_read(inter / f"grid_r{res}.parquet"),
        population=_read(inter / f"population_r{res}.parquet"),
        cells=_read(inter / "opencellid_tur.parquet"),
        fixed=_read(inter / f"ookla_fixed_{a.year}_r{res}.parquet", required=False),
        mobile=_read(inter / f"ookla_mobile_{a.year}_r{res}.parquet", required=False),
        site_radius_km=cfg["features"]["site_count_radius_km"],
    )
    # context features: distance to towns / cities and BTK province statistics
    ctx = cfg["context"]
    # thresholds are people per hex at the configured resolution; scale them by hex area so
    # "town" and "city" mean the same population density at any resolution
    scale = h3.average_hexagon_area(res, "km^2") / h3.average_hexagon_area(ctx.get("reference_resolution", 7), "km^2")
    for name, min_pop in ctx["places"].items():
        table[f"dist_{name}_km"] = distance_to_places(table, min_pop * scale)
    adm1 = cfg["paths"]["provinces"]
    if adm1.exists():
        names, geoms = load_provinces(adm1)
        table["province"] = assign_province(table, names, geoms)
        btk = pd.read_csv(REPO_ROOT / ctx["btk_province_csv"])
        table = table.merge(province_features(table, btk), on="h3", how="left")
    else:
        print(f"Warning: {adm1.name} not found – province features skipped (see data/README.md)")
    # OSM roads / buildings / telecom / special land use (scripts/build_osm_features.py)
    osm = _read(inter / f"osm_features_r{res}.parquet", required=False)
    if osm is not None:
        table = table.merge(osm, on="h3", how="left")
    # terrain from Copernicus DEM (scripts/build_terrain.py)
    terrain = _read(inter / f"terrain_r{res}.parquet", required=False)
    if terrain is not None:
        table = table.merge(terrain, on="h3", how="left")

    # measurement signals (src/gapmap/signals.py, forward.py): own sparse tests (leave-one-quarter-out
    # labels for training rows), the hex's own speed in earlier years (sparse for training rows if
    # signals.sparse_prior_training) and neighbour speeds (signals.neighbour_rings)
    quarters = year_files(inter, a.year, res)
    if len(quarters) < 4:
        print(f"Warning: only {len(quarters)} quarterly fixed files for {a.year} – fewer simulated sparse observations")
    table = add_year_signals(table, inter, res, a.year, cfg)
    print(f"Signals: {table['own_tests'].notna().sum():,} hexes with an own sparse observation, "
          f"{(table['prior_tests'] > 0).sum():,} with earlier tests, "
          f"{table.filter(like='_log_tests').gt(0).any(axis=1).sum():,} with measured neighbours")

    out = cfg["paths"]["processed"] / f"features_r{res}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    m = cfg["labels"]["min_tests"]
    inhabited = table[table.population >= 1]
    print(f"{len(table):,} hexes × {table.shape[1]} columns -> {out}")
    for kind in ("fixed", "mobile"):
        if f"{kind}_tests" in table:
            ok = inhabited[f"{kind}_tests"] >= m
            print(f"{kind:6s}: reliable in {ok.sum():,} inhabited hexes "
                  f"({100 * inhabited.population[ok].sum() / inhabited.population.sum():.1f}% of population)")
    if {"fixed_tests", "mobile_tests"} <= set(table.columns):
        either = (inhabited.fixed_tests >= m) | (inhabited.mobile_tests >= m)
        none = (inhabited.fixed_tests == 0) & (inhabited.mobile_tests == 0)
        pop = inhabited.population
        print(f"either : reliable in {either.sum():,} hexes ({100 * pop[either].sum() / pop.sum():.1f}% of population)")
        print(f"no test of any kind: {none.sum():,} inhabited hexes, {pop[none].sum():,.0f} people "
              f"({100 * pop[none].sum() / pop.sum():.1f}%)")
    print("\nMissing values per column (should be 0 except speed columns):")
    print(table.isna().sum()[table.isna().sum() > 0].to_string())


if __name__ == "__main__":
    main()
