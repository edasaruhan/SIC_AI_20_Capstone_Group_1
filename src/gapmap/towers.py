"""Cell registry: Mozilla Location Service (MLS) archive + OpenCelliD, and LTE site estimates.

Both sources are crowd-sourced: a row is one radio CELL (sector / carrier), and its position is
the centre of the places where phones saw it – not the antenna position, often hundreds of metres
off (more along highways). So:
- `registry` = one row per (operator, radio, area, cell), newest `updated` wins across sources.
- `lte_sites` = LTE cells grouped by eNodeB (ECI // 256 within an operator): a better proxy for
  a physical base station, with `spread_km` (how far its cells' estimates lie from the site
  estimate) as a position uncertainty. One mast carrying several operators or 2G / 3G / 4G still
  appears once per operator and technology; GSM / UMTS cells are not grouped (no site id in the
  cell id). Never present these counts as "towers".
- `cell_groups` = GSM / UMTS / NR cells of one operator whose estimates fall into the same
  ~0.004° grid square (~400 m): a map layer only (fewer, less stacked points), not a site estimate.
MLS final export (2014–2024): CC0. OpenCelliD: CC BY-SA 4.0.
Adapted from Burak Evren's GapMap-Turkiye (src/gapmap/opencellid.py, MIT): MLS streaming and the
eNodeB grouping; site positions here are sample-weighted means as in his version.
"""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

MLS_COLUMNS = ["radio", "mcc", "net", "area", "cell", "unit", "lon", "lat", "range",
               "samples", "changeable", "created", "updated", "averageSignal"]
KEEP = ["radio", "operator", "area", "cell", "lon", "lat", "range", "samples", "created", "updated", "source"]
KEY = ["operator", "radio", "area", "cell"]
KM_PER_DEG = 111.32


def read_mls(path, mcc: int, operators: dict, radios, bbox) -> pd.DataFrame:
    """Stream the gzipped MLS CSV and keep rows of one MCC inside bbox (a few minutes for 1.6 GB)."""
    needle = f",{int(mcc)},".encode()
    ops = {str(k): v for k, v in operators.items()}
    radios = {r.upper() for r in radios}
    min_lon, min_lat, max_lon, max_lat = bbox
    rows = []
    with gzip.open(path, "rb") as fh:
        next(fh)                                                   # header
        for line in fh:
            if needle not in line:
                continue
            p = line.decode("ascii", "ignore").rstrip("\r\n").split(",")
            if len(p) < 13 or p[1] != str(mcc) or p[2] not in ops or p[0].upper() not in radios:
                continue
            try:
                lon, lat = float(p[6]), float(p[7])
                if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                    continue
                rows.append((p[0].upper(), ops[p[2]], int(p[3] or 0), int(p[4] or 0), lon, lat,
                             int(float(p[8] or 0)), int(float(p[9] or 0)), int(p[11] or 0), int(p[12] or 0)))
            except ValueError:
                continue
    df = pd.DataFrame(rows, columns=["radio", "operator", "area", "cell", "lon", "lat", "range",
                                     "samples", "created", "updated"])
    df["source"] = "MLS"
    return df


def merge_sources(*frames: pd.DataFrame) -> pd.DataFrame:
    """One row per cell; the most recently updated observation wins."""
    d = pd.concat([f[KEEP] for f in frames if f is not None and not f.empty], ignore_index=True)
    d["radio"] = d["radio"].str.upper()
    d = d.sort_values("updated", ascending=False).drop_duplicates(KEY, keep="first")
    return d.reset_index(drop=True)


def lte_sites(registry: pd.DataFrame) -> pd.DataFrame:
    """Group LTE cells by (operator, eNodeB = cell // 256); sample-weighted position + spread."""
    d = registry[registry["radio"] == "LTE"].copy()
    if d.empty:
        return pd.DataFrame(columns=["operator", "enb", "lat", "lon", "n_cells", "samples", "spread_km",
                                     "updated", "n_sources"])
    d["enb"] = d["cell"].astype("int64") // 256
    d["w"] = np.maximum(d["samples"].astype(float), 1.0)
    d["wlat"] = d["lat"] * d["w"]
    d["wlon"] = d["lon"] * d["w"]
    g = d.groupby(["operator", "enb"])
    s = g.agg(wsum=("w", "sum"), wlat=("wlat", "sum"), wlon=("wlon", "sum"), n_cells=("cell", "size"),
              samples=("samples", "sum"), updated=("updated", "max"), n_sources=("source", "nunique"))
    s["lat"] = s["wlat"] / s["wsum"]
    s["lon"] = s["wlon"] / s["wsum"]
    s = s.reset_index()
    d = d.merge(s[["operator", "enb", "lat", "lon"]], on=["operator", "enb"], suffixes=("", "_site"))
    kx = KM_PER_DEG * np.cos(np.radians(d["lat_site"]))
    d["dist"] = np.hypot((d["lon"] - d["lon_site"]) * kx, (d["lat"] - d["lat_site"]) * KM_PER_DEG)
    spread = d.groupby(["operator", "enb"])["dist"].max().rename("spread_km").reset_index()
    s = s.merge(spread, on=["operator", "enb"])
    s["lat"] = s["lat"].round(5)
    s["lon"] = s["lon"].round(5)
    s["spread_km"] = s["spread_km"].round(3)
    return s[["operator", "enb", "lat", "lon", "n_cells", "samples", "spread_km", "updated", "n_sources"]]


GROUP_GRID_DEG = 0.004          # ~440 m north-south, ~350 m east-west in Turkey


def cell_groups(registry: pd.DataFrame, radios=("GSM", "UMTS", "NR"),
                grid_deg: float = GROUP_GRID_DEG) -> pd.DataFrame:
    """Cells of one operator and radio in the same grid square -> one point (sample-weighted
    position, number of cells, newest `updated`, sources). For the map's 2G / 3G / 5G layers."""
    cols = ["radio", "operator", "lat", "lon", "n_cells", "samples", "updated", "source"]
    d = registry[registry["radio"].isin(radios)].copy()
    if d.empty:
        return pd.DataFrame(columns=cols)
    d["gx"] = np.floor(d["lon"] / grid_deg).astype("int64")
    d["gy"] = np.floor(d["lat"] / grid_deg).astype("int64")
    d["w"] = np.maximum(d["samples"].fillna(0).astype(float), 1.0)
    d["wlat"] = d["lat"] * d["w"]
    d["wlon"] = d["lon"] * d["w"]
    g = d.groupby(["radio", "operator", "gx", "gy"])
    s = g.agg(wsum=("w", "sum"), wlat=("wlat", "sum"), wlon=("wlon", "sum"), n_cells=("cell", "size"),
              samples=("samples", "sum"), updated=("updated", "max"),
              source=("source", lambda x: " + ".join(sorted(set(x))))).reset_index()
    s["lat"] = (s["wlat"] / s["wsum"]).round(5)
    s["lon"] = (s["wlon"] / s["wsum"]).round(5)
    return s[cols]
