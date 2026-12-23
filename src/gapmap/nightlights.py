"""VIIRS night lights (EOG annual VNL V2) -> H3 cells.

Input: the global annual composite `VNL_npp_<year>_global_vcmslcfg_v2_*.average_masked.dat.tif.gz`
(Earth Observation Group, Colorado School of Mines; 15 arc-second pixels, ~460 × 360 m in Turkey;
radiance in nW/cm²/sr; "masked" = background and ephemeral lights set to 0). A free EOG account
allows browser downloads only, so the file is placed by hand in data/raw/viirs/.
The gzip is read through GDAL's /vsigzip/ and only the Turkey window is written out once.
Per hex: mean radiance over pixel centres in the hex (zeros count), max, and log1p(mean).
Hexes with no pixel centre (rare at res 8) take the pixel under the hex centre.
Licence: EOG VNL is CC BY 4.0 – cite Elvidge et al. (2021), "Annual time series of global VIIRS
nighttime lights derived from monthly averages: 2012 to 2019", Remote Sensing 13(5), 922.
(Burak Evren's version used the 2016 WorldPop VIIRS covariate; this uses the current EOG year.)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

from .rasters import raster_stats_to_h3

VIIRS_COLUMNS = ["h3", "viirs_mean", "viirs_max", "viirs_log", "viirs_px"]


def extract_window(src_path: str | Path, bbox, out_path: Path) -> Path:
    """Cut bbox (min_lon, min_lat, max_lon, max_lat) out of a (gzipped) global GeoTIFF."""
    src_str = str(src_path)
    if src_str.endswith(".gz") and not src_str.startswith("/vsigzip/"):
        src_str = "/vsigzip/" + Path(src_str).as_posix()
    with rasterio.open(src_str) as src:
        win = from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win)
        profile = src.profile.copy()
        profile.update(driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                       transform=src.window_transform(win), compress="deflate", tiled=True,
                       blockxsize=256, blockysize=256)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr, 1)
    return out_path


def sample_at(path, lat, lon) -> np.ndarray:
    """Raster value under each point (NaN outside the raster)."""
    with rasterio.open(path) as src:
        vals = np.array([v[0] for v in src.sample(zip(lon, lat))], dtype=float)
        r, c = rasterio.transform.rowcol(src.transform, lon, lat)
        outside = (np.asarray(r) < 0) | (np.asarray(r) >= src.height) | (np.asarray(c) < 0) | (np.asarray(c) >= src.width)
    vals[outside] = np.nan
    return vals


def viirs_to_cells(tif: Path, grid: pd.DataFrame, resolution: int, max_radiance: float = 1000.0) -> pd.DataFrame:
    """grid: h3, lat, lon. Radiance above max_radiance (gas flares, sensor artefacts) is clipped."""
    s = raster_stats_to_h3(tif, resolution, keep_zero=True, max_value=max_radiance,
                           valid_cells=set(grid["h3"]))
    out = grid[["h3", "lat", "lon"]].merge(s, on="h3", how="left")
    out["viirs_mean"] = out["sum"] / out["n"]
    out["viirs_max"] = out["max"]
    miss = out["n"].isna()
    if miss.any():
        v = np.clip(sample_at(tif, out.loc[miss, "lat"].to_numpy(), out.loc[miss, "lon"].to_numpy()), 0, max_radiance)
        out.loc[miss, "viirs_mean"] = v
        out.loc[miss, "viirs_max"] = v
    out["viirs_px"] = out["n"].fillna(0).astype("int64")
    out["viirs_mean"] = out["viirs_mean"].round(3)
    out["viirs_max"] = out["viirs_max"].round(2)
    out["viirs_log"] = np.log1p(out["viirs_mean"]).round(4)
    return out[VIIRS_COLUMNS]
