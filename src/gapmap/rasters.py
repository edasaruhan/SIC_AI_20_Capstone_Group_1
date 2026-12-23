"""Generic raster -> H3 aggregation for rasters in any CRS (GHSL Mollweide, VIIRS lat/lon).

Each pixel centre goes to exactly one H3 cell (same rule as population.raster_to_h3). The raster
is read in horizontal strips, so memory stays small. Returns per cell the sum, the number of
valid pixels and the maximum, from which callers derive means.
"""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

STATS_COLUMNS = ["h3", "sum", "n", "max"]


def pixel_centres(transform, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x, y of pixel centres for a north-up raster (rows / cols are absolute indices)."""
    if transform.b != 0 or transform.d != 0:
        raise ValueError("rotated rasters are not supported")
    x = transform.c + (cols + 0.5) * transform.a
    y = transform.f + (rows + 0.5) * transform.e
    return x, y


def raster_stats_to_h3(
    path,
    resolution: int,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    keep_zero: bool = False,
    max_value: float | None = None,
    rows_per_strip: int = 512,
    valid_cells=None,
) -> pd.DataFrame:
    """Aggregate a single-band raster to H3 cells.

    bbox = (min_lon, min_lat, max_lon, max_lat) drops pixels outside it before the H3 lookup.
    keep_zero=False skips pixels equal to 0 (e.g. "no building" in GHSL); keep it True when 0 is
    a real value that must enter a mean (e.g. night-light radiance).
    max_value clips larger values (sensor artefacts) instead of dropping them.
    """
    parts: list[pd.DataFrame] = []
    with rasterio.open(path) as src:
        nodata = src.nodata
        t = src.transform
        crs = src.crs
        to_lonlat = None
        if crs is not None and not crs.is_geographic:
            to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        for row0 in range(0, src.height, rows_per_strip):
            h = min(rows_per_strip, src.height - row0)
            a = src.read(1, window=Window(0, row0, src.width, h)).astype("float64")
            mask = np.isfinite(a) & (a >= 0 if keep_zero else a > 0)
            if nodata is not None and np.isfinite(nodata):
                mask &= a != nodata
            r, c = np.nonzero(mask)
            if r.size == 0:
                continue
            x, y = pixel_centres(t, r + row0, c)
            if to_lonlat is not None:
                x, y = to_lonlat.transform(x, y)
            vals = a[r, c]
            if bbox is not None:
                inside = (x >= bbox[0]) & (x <= bbox[2]) & (y >= bbox[1]) & (y <= bbox[3])
                x, y, vals = x[inside], y[inside], vals[inside]
                if vals.size == 0:
                    continue
            if max_value is not None:
                vals = np.minimum(vals, max_value)
            cells = [h3.latlng_to_cell(la, lo, resolution) for la, lo in zip(y, x)]
            parts.append(pd.DataFrame({"h3": cells, "v": vals}))
    if not parts:
        return pd.DataFrame(columns=STATS_COLUMNS)
    d = pd.concat(parts, ignore_index=True)
    out = d.groupby("h3")["v"].agg(["sum", "count", "max"]).reset_index()
    out = out.rename(columns={"count": "n"})
    if valid_cells is not None:
        out = out[out["h3"].isin(valid_cells)]
    return out[STATS_COLUMNS].reset_index(drop=True)


def combine_stats(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge stats of several tiles (a hex on a tile border gets pixels from both)."""
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=STATS_COLUMNS)
    d = pd.concat(frames, ignore_index=True)
    return d.groupby("h3").agg(sum=("sum", "sum"), n=("n", "sum"), max=("max", "max")).reset_index()
