"""Ookla Speedtest open data: download URL, Turkey filter, aggregation to H3.

Ookla publishes zoom-16 web-Mercator tiles (~610 m) per quarter with the fields
quadkey, tile (WKT), avg_d_kbps, avg_u_kbps, avg_lat_ms, tests, devices (+ tile_x, tile_y
since Q2 2023). Note: speeds are *averages* of all tests in the tile, not medians.
Licence: CC BY-NC-SA 4.0 – attribution required, non-commercial use only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely import wkt

from .grid import latlng_to_cells

BASE = "https://ookla-open-data.s3.amazonaws.com/parquet/performance"
QUARTER_MONTH = {1: "01", 2: "04", 3: "07", 4: "10"}


def ookla_url(kind: str, year: int, quarter: int) -> str:
    """HTTPS URL of a quarterly Ookla parquet file (kind = 'fixed' or 'mobile')."""
    if kind not in {"fixed", "mobile"}:
        raise ValueError("kind must be 'fixed' or 'mobile'")
    m = QUARTER_MONTH[quarter]
    return (f"{BASE}/type={kind}/year={year}/quarter={quarter}/"
            f"{year}-{m}-01_performance_{kind}_tiles.parquet")


def add_centroids(df: pd.DataFrame) -> pd.DataFrame:
    """Add lon/lat tile centroids (uses tile_x/tile_y when present, else the WKT polygon)."""
    out = df.copy()
    if {"tile_x", "tile_y"}.issubset(out.columns) and out["tile_x"].notna().all():
        out["lon"], out["lat"] = out["tile_x"], out["tile_y"]
    else:
        cents = [wkt.loads(t).centroid for t in out["tile"]]
        out["lon"] = [c.x for c in cents]
        out["lat"] = [c.y for c in cents]
    return out


def filter_bbox(df: pd.DataFrame, bbox) -> pd.DataFrame:
    min_lon, min_lat, max_lon, max_lat = bbox
    m = df["lon"].between(min_lon, max_lon) & df["lat"].between(min_lat, max_lat)
    return df.loc[m]


def aggregate_to_h3(df: pd.DataFrame, resolution: int, valid_cells=None) -> pd.DataFrame:
    """Test-weighted mean speed/latency per H3 cell plus total tests/devices.

    `valid_cells` (set of H3 ids) drops tiles outside the country grid.
    """
    d = df.copy()
    d["h3"] = latlng_to_cells(d["lat"].to_numpy(), d["lon"].to_numpy(), resolution)
    if valid_cells is not None:
        d = d[d["h3"].isin(valid_cells)]
    w = d["tests"].astype(float)
    agg = pd.DataFrame({
        "h3": d["h3"],
        "w": w,
        "wd": d["avg_d_kbps"] * w,
        "wu": d["avg_u_kbps"] * w,
        "wl": d["avg_lat_ms"] * w,
        "tests": d["tests"],
        "devices": d["devices"],
        "n_tiles": 1,
    }).groupby("h3", as_index=False).sum()
    agg["download_kbps"] = agg["wd"] / agg["w"]
    agg["upload_kbps"] = agg["wu"] / agg["w"]
    agg["latency_ms"] = agg["wl"] / agg["w"]
    agg["log_download"] = np.log1p(agg["download_kbps"])
    return agg[["h3", "download_kbps", "upload_kbps", "latency_ms", "log_download",
                "tests", "devices", "n_tiles"]]

def combine_periods(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge several per-hex tables (e.g. four quarters) into one.

    Speeds and latency are re-weighted by the number of tests, so the result equals the
    test-weighted mean over all periods. `n_periods` counts in how many periods a hex had tests.
    """
    d = pd.concat(frames, ignore_index=True)
    w = d["tests"].astype(float)
    agg = pd.DataFrame({
        "h3": d["h3"], "w": w,
        "wd": d["download_kbps"] * w, "wu": d["upload_kbps"] * w, "wl": d["latency_ms"] * w,
        "tests": d["tests"], "devices": d["devices"], "n_tiles": d["n_tiles"], "n_periods": 1,
    }).groupby("h3", as_index=False).sum()
    agg["download_kbps"] = agg["wd"] / agg["w"]
    agg["upload_kbps"] = agg["wu"] / agg["w"]
    agg["latency_ms"] = agg["wl"] / agg["w"]
    agg["log_download"] = np.log1p(agg["download_kbps"])
    return agg[["h3", "download_kbps", "upload_kbps", "latency_ms", "log_download",
                "tests", "devices", "n_tiles", "n_periods"]]
