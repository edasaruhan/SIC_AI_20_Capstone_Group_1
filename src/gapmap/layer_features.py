"""Candidate model features from the extra data layers (none adopted, see README "Key findings").

Every function adds columns to a hex table (needs h3, lat, lon, population; area_km2 optional)
from the interim layer files, so the same columns can be tested by scripts/backtest_features.py
(backtest + forward split) and scripts/compare_features.py (spatial CV). None of them is in
config.yaml's model.features until it passes those tests.

Time: the layers are single snapshots (Overture 2026-11, GHSL 2018 / 2020, RWI ~2021, VIIRS 2025,
OSM 2026, cell registry up to 2026) and are used for every training year, like the OSM roads.
"""
from __future__ import annotations

from pathlib import Path

import h3
import numpy as np
import pandas as pd

from .features import nearest_site_km, sites_within_km
from .osm_features import ring_sum

def _merge(t: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    return t.drop(columns=[c for c in extra.columns if c != "h3"], errors="ignore").merge(extra, on="h3", how="left")


def buildings(t: pd.DataFrame, inter: Path, res: int) -> pd.DataFrame:
    b = pd.read_parquet(inter / f"buildings_r{res}.parquet")
    n = b.set_index("h3")["n_buildings"]
    f = pd.DataFrame({"h3": t["h3"].to_numpy()})
    cnt = n.reindex(f["h3"]).fillna(0).to_numpy()
    m2 = b.set_index("h3")["building_m2"].reindex(f["h3"]).fillna(0).to_numpy()
    area = t["area_km2"].to_numpy() * 1e6 if "area_km2" in t else h3.average_hexagon_area(res, "m^2")
    f["bld_log_n"] = np.log1p(cnt)
    f["bld_log_n_k1"] = np.log1p(ring_sum(n, f["h3"]))
    f["bld_m2_share"] = m2 / area
    f["bld_mean_m2"] = np.where(cnt > 0, m2 / np.maximum(cnt, 1), np.nan)
    f["bld_per_person"] = cnt / np.maximum(t["population"].to_numpy(), 1.0)
    return _merge(t, f)


def ghsl_rwi(t: pd.DataFrame, inter: Path, res: int) -> pd.DataFrame:
    g = pd.read_parquet(inter / f"ghsl_r{res}.parquet")
    g = g.assign(ghsl_log_volume=np.log1p(g["ghsl_volume_m3"]))[["h3", "ghsl_height_m", "ghsl_log_volume"]]
    r = pd.read_parquet(inter / f"rwi_r{res}.parquet", columns=["h3", "rwi"])
    return _merge(_merge(t, g), r)


def viirs(t: pd.DataFrame, inter: Path, res: int) -> pd.DataFrame:
    v = pd.read_parquet(inter / f"viirs_r{res}.parquet", columns=["h3", "viirs_mean", "viirs_max"])
    mean = v.set_index("h3")["viirs_mean"]
    f = pd.DataFrame({"h3": t["h3"].to_numpy()})
    f["viirs_log"] = np.log1p(mean.reindex(f["h3"]).to_numpy())
    f["viirs_log_max"] = np.log1p(v.set_index("h3")["viirs_max"].reindex(f["h3"]).to_numpy())
    f["viirs_log_k1"] = np.log1p(ring_sum(mean, f["h3"]) / 7.0)
    return _merge(t, f)


def towers(t: pd.DataFrame, inter: Path, res: int, recent_year: int = 2021) -> pd.DataFrame:
    """Distances / counts from the MLS + OpenCelliD LTE eNodeB site estimates (lte_sites.parquet)."""
    s = pd.read_parquet(inter / "lte_sites.parquet")
    s["year"] = pd.to_datetime(s["updated"], unit="s").dt.year
    g = t[["h3", "lat", "lon"]]
    f = pd.DataFrame({"h3": t["h3"].to_numpy()})
    f["reg_dist_lte_km"] = nearest_site_km(g, s)
    f["reg_lte_sites_5km"] = sites_within_km(g, s, 5.0)
    f["reg_dist_lte_recent_km"] = nearest_site_km(g, s[s["year"] >= recent_year])
    for op, sub in s.groupby("operator"):
        key = op.lower().replace(" ", "_").replace("ü", "u")
        f[f"reg_dist_{key}_km"] = nearest_site_km(g, sub)
    return _merge(t, f)


def osm_infra(t: pd.DataFrame, inter: Path, res: int) -> pd.DataFrame:
    return _merge(t, pd.read_parquet(inter / f"osm_infra_r{res}.parquet"))


def mobile_fingerprint(t: pd.DataFrame, inter: Path, res: int, year: int) -> pd.DataFrame:
    """The hex's own mobile upload / latency in `year` (log1p) and the 2-ring test-weighted means."""
    from .signals import neighbour_means

    m = pd.read_parquet(inter / f"ookla_mobile_{year}_r{res}.parquet",
                        columns=["h3", "tests", "upload_kbps", "latency_ms"])
    m = m.assign(log_up=np.log1p(m["upload_kbps"]), log_lat=np.log1p(m["latency_ms"]))
    own = m.set_index("h3")
    f = pd.DataFrame({"h3": t["h3"].to_numpy()})
    f["mob_log_upload"] = own["log_up"].reindex(f["h3"]).to_numpy()
    f["mob_log_latency"] = own["log_lat"].reindex(f["h3"]).to_numpy()
    nb = neighbour_means(m, f["h3"], 2, {"nb2_mob_log_upload": "log_up", "nb2_mob_log_latency": "log_lat"})
    f = f.merge(nb, left_on="h3", right_index=True, how="left")
    return _merge(t, f)


STATIC = (buildings, ghsl_rwi, viirs, towers, osm_infra)


def add_static_layers(t: pd.DataFrame, inter: Path, res: int) -> pd.DataFrame:
    for fn in STATIC:
        t = fn(t, inter, res)
    return t
