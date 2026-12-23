"""Terrain per H3 hex from Copernicus DEM GLO-90 tiles: mean elevation, mean slope, ruggedness.

Per 1°×1° tile: slope is computed on the native ~90 m pixels, then pixels are averaged in
`block`×`block` blocks (default 2 → ~180 m) and each block centre is assigned to a hex. Sums are
accumulated across tiles, so hexes on tile borders are combined correctly.
Ruggedness = standard deviation of the ~90 m pixel elevations in the hex (exact: blocks keep the
mean of elevation² as well, so E[x²] − E[x]² is the pixel-level variance).
"""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd

M_PER_DEG_LAT = 110_574.0
M_PER_DEG_LON_EQ = 111_320.0


def slope_deg(elev: np.ndarray, top_lat: float, px_deg_x: float, px_deg_y: float) -> np.ndarray:
    """Slope (degrees) of a north-up lat/lon raster. Pixel width in metres shrinks with latitude."""
    rows = elev.shape[0]
    lat = top_lat - (np.arange(rows) + 0.5) * px_deg_y
    dx = px_deg_x * M_PER_DEG_LON_EQ * np.cos(np.radians(lat))          # metres, per row
    dy = px_deg_y * M_PER_DEG_LAT
    gy = np.gradient(elev, axis=0) / dy
    gx = np.gradient(elev, axis=1) / dx[:, None]
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def block_mean(a: np.ndarray, b: int) -> np.ndarray:
    r, c = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    return a[:r, :c].reshape(r // b, b, c // b, b).mean(axis=(1, 3))


def tile_sums(elev: np.ndarray, transform, resolution: int, block: int = 2) -> pd.DataFrame:
    """Per-hex sums (n, elev, elev², slope) for one north-up tile."""
    px_x, px_y = transform.a, -transform.e
    elev = elev.astype("float64")
    slope = slope_deg(elev, transform.f, px_x, px_y)
    e, e2, s = block_mean(elev, block), block_mean(elev ** 2, block), block_mean(slope, block)
    rows, cols = np.indices(e.shape)
    lat = transform.f - (rows + 0.5) * block * px_y
    lon = transform.c + (cols + 0.5) * block * px_x
    cells = [h3.latlng_to_cell(a, b, resolution) for a, b in zip(lat.ravel(), lon.ravel())]
    df = pd.DataFrame({"h3": cells, "n": 1, "elev": e.ravel(), "elev2": e2.ravel(), "slope": s.ravel()})
    return df.groupby("h3").sum()


def finalize(sums: pd.DataFrame) -> pd.DataFrame:
    """Turn accumulated sums into features."""
    n = sums["n"]
    mean = sums["elev"] / n
    var = (sums["elev2"] / n - mean ** 2).clip(lower=0)          # E[x²] − E[x]², per-block E[x²]
    return pd.DataFrame({"elev_mean_m": mean, "slope_mean_deg": sums["slope"] / n,
                         "elev_std_m": np.sqrt(var)}).rename_axis("h3").reset_index()


def terrain_from_tiles(paths, resolution: int, block: int = 2, progress=None) -> pd.DataFrame:
    import rasterio

    total = None
    for i, p in enumerate(paths, 1):
        with rasterio.open(p) as src:
            s = tile_sums(src.read(1), src.transform, resolution, block)
        total = s if total is None else total.add(s, fill_value=0)
        if progress:
            progress(i, len(paths))
    return finalize(total)
