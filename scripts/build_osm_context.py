"""Hex context from OpenStreetMap: schools, health care, pharmacies, places, peaks, rivers, lakes, bridges.

Usage:  python scripts/build_osm_context.py [--res 8] [--pbf ...] [--reread]
Needs:  data/raw/osm/turkey-latest.osm.pbf, data/interim/grid_r{res}.parquet
Writes: data/interim/osm_context_{points,river,stream,lake_shore}.parquet  (cache of the OSM pass)
        data/interim/osm_context_r{res}.parquet  (per hex: counts, nearest distance and name)
Also prints a per-province mapping check (schools / health facilities per 1,000 people): a count
is only usable as a model feature if mapping is roughly even across provinces.
"""
import time

import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.osm_context import POI_CATS, context_features, read_osm_context

KEYS = ("points", "river", "stream", "lake_shore")


def main() -> None:
    cfg = load_config()
    a, res, _ = resolution_args(cfg, extra=[(("--pbf",), {"default": None}),
                                            (("--reread",), {"action": "store_true"})])
    inter, proc = cfg["paths"]["interim"], cfg["paths"]["processed"]
    pbf = a.pbf or cfg["paths"]["raw"] / "osm" / "turkey-latest.osm.pbf"
    cache = {k: inter / f"osm_context_{k}.parquet" for k in KEYS}

    t0 = time.time()
    if all(p.exists() for p in cache.values()) and not a.reread:
        ctx = {k: pd.read_parquet(p) for k, p in cache.items()}
        print("Read cached OSM context")
    else:
        print("Reading", pbf, "(several minutes)")
        ctx = read_osm_context(pbf)
        for k, p in cache.items():
            ctx[k].to_parquet(p, index=False)
        print(f"OSM pass done in {time.time() - t0:.0f} s")
    print(ctx["points"]["cat"].value_counts().to_string())
    for k in ("river", "stream", "lake_shore"):
        print(f"  {k:10s}: {len(ctx[k]):>10,} samples")

    grid = pd.read_parquet(inter / f"grid_r{res}.parquet", columns=["h3", "lat", "lon"])
    feats = context_features(grid, ctx, res)
    out = inter / f"osm_context_r{res}.parquet"
    feats.to_parquet(out, index=False)
    print(f"\n{len(feats):,} hexes in {time.time() - t0:.0f} s -> {out}")
    num = feats.select_dtypes("number")
    print(num.describe(percentiles=[0.1, 0.5, 0.9]).T.round(2).to_string())

    # mapping check: facilities per 1,000 people by province (needs the feature table)
    fpath = proc / f"features_r{res}.parquet"
    if fpath.exists():
        f = pd.read_parquet(fpath, columns=["h3", "province", "population"]).merge(
            feats[["h3", *[f"n_{c}" for c in POI_CATS]]], on="h3")
        prov = f.groupby("province")[["population", *[f"n_{c}" for c in POI_CATS]]].sum()
        per = prov[[f"n_{c}" for c in POI_CATS]].div(prov["population"] / 1000, axis=0)
        print("\nPer 1,000 people by province (median, 10th / 90th percentile, max / min ratio):")
        for c in per.columns:
            s = per[c]
            ratio = s.max() / s[s > 0].min() if (s > 0).any() else float("nan")
            print(f"  {c:16s} median {s.median():.3f}  p10 {s.quantile(0.1):.3f}  p90 {s.quantile(0.9):.3f}  "
                  f"max/min {ratio:.0f}×  (min {s.idxmin()}, max {s.idxmax()})")


if __name__ == "__main__":
    main()
