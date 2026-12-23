"""Night-light map tiles (256 px PNG, web-mercator z/x/y) from the VIIRS window on disk.

The window (scripts/build_viirs.py -> data/interim/viirs_tur_<year>.tif, EPSG:4326, 15 arc-seconds)
covers Türkiye's bounding box. Zoomed out, every tile pixel takes the nearest raster pixel (keeps
single lit villages crisp); once a raster pixel (~460 m) spans >= SMOOTH_FROM tile pixels (zoom 10
and closer) the tile pixels are interpolated bilinearly between the four nearest raster pixels, in
log radiance, after a light blur (SMOOTH_SIGMA) - the nearest pixel drew hard squares when zoomed
in (user feedback, Dec 2026). Smooth tiles are a picture, not values: a lone lit pixel is dimmer. Colour = a dark "black marble" ramp on a log scale; outside the window the tile is
transparent. With a country outline (from_tif(..., clip=...)) only pixels inside Türkiye are drawn,
so the layer is the country's shape instead of its bounding-box rectangle (user feedback, Dec
2026); the outline is interpolated too, so coasts and borders get a soft edge instead of steps.
"""
from __future__ import annotations

import io
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

TILE = 256
SMOOTH_FROM = 2.0               # raster pixel width in tile pixels from which tiles are interpolated
SMOOTH_SIGMA = 0.6              # Gaussian blur (raster pixels) of the interpolated tiles: single dark /
                                # bright pixels otherwise leave hard "+"-shaped spots at 6x enlargement
# log10(radiance) from 0.3 to 300 nW/cm²/sr mapped to the ramp; below LOW = background
LOW, HIGH = 0.3, 300.0
RAMP = np.array([[10, 12, 24], [38, 34, 58], [120, 72, 40], [222, 150, 52], [255, 222, 120], [255, 255, 235]], float)
BACKGROUND = (10, 12, 24)


def log_radiance(rad: np.ndarray) -> np.ndarray:
    """log10 of the radiance clipped to [LOW, HIGH] (NaN -> LOW)."""
    return np.log10(np.clip(np.nan_to_num(rad, nan=0.0), LOW, HIGH)).astype(np.float32)


def colourise(rad: np.ndarray) -> np.ndarray:
    """(h, w) radiance -> (h, w, 3) uint8 colours of the ramp (NaN / <= LOW -> background)."""
    return colourise_log(log_radiance(rad))


def colourise_log(lr: np.ndarray) -> np.ndarray:
    """(h, w) log10 radiance (as log_radiance) -> (h, w, 3) uint8 colours of the ramp."""
    x = np.clip((lr - math.log10(LOW)) / (math.log10(HIGH) - math.log10(LOW)), 0, 1) * (len(RAMP) - 1)
    i = np.minimum(x.astype(int), len(RAMP) - 2)
    t = (x - i)[..., None]
    return (RAMP[i] * (1 - t) + RAMP[i + 1] * t).round().astype(np.uint8)


def tile_lonlat(z: int, x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
    """Longitude (256,) and latitude (256,) of the pixel centres of web-mercator tile z/x/y."""
    n = 2 ** z
    px = (np.arange(TILE) + 0.5) / TILE
    lon = (x + px) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + px) / n))))
    return lon, lat


class NightLights:
    """Tiles from a north-up EPSG:4326 raster (loaded once)."""

    def __init__(self, data: np.ndarray, west: float, north: float, res_deg: float,
                 mask: np.ndarray | None = None):
        self.data, self.west, self.north, self.res = data, west, north, res_deg
        self.h, self.w = data.shape
        self.mask = mask                      # bool (h, w): pixels to draw; None = the whole window
        self.log = log_radiance(data)         # interpolated in log space (the colour scale is logarithmic)
        self.maskf = None if mask is None else mask.astype(np.float32)
        self._log_smooth = None               # blurred self.log, made on the first close-zoom tile

    @property
    def log_smooth(self) -> np.ndarray:
        if self._log_smooth is None:
            from scipy.ndimage import gaussian_filter
            self._log_smooth = gaussian_filter(self.log, SMOOTH_SIGMA, mode="nearest")
        return self._log_smooth

    @classmethod
    def from_tif(cls, path: Path, clip: Path | None = None) -> "NightLights":
        """clip = polygon file (e.g. the ADM0 GeoJSON); pixels touching it are drawn."""
        import rasterio
        with rasterio.open(path) as r:
            a = r.read(1).astype(np.float32)
            if r.nodata is not None:
                a[a == r.nodata] = np.nan
            mask = None
            if clip is not None and Path(clip).exists():
                import geopandas as gpd
                from rasterio.features import geometry_mask
                shapes = gpd.read_file(clip).to_crs(r.crs).geometry
                mask = geometry_mask(shapes, out_shape=a.shape, transform=r.transform, invert=True,
                                     all_touched=True)
            return cls(a, r.bounds.left, r.bounds.top, r.res[0], mask)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.west, self.north - self.h * self.res, self.west + self.w * self.res, self.north

    def rgba(self, z: int, x: int, y: int) -> np.ndarray | None:
        """(256, 256, 4) uint8 tile, or None when it does not touch the raster."""
        lon, lat = tile_lonlat(z, x, y)
        fx = (lon - self.west) / self.res          # raster coordinates; pixel centres at i + 0.5
        fy = (self.north - lat) / self.res
        cin, rin = (fx >= 0) & (fx < self.w), (fy >= 0) & (fy < self.h)
        if not cin.any() or not rin.any():
            return None
        if self.res / (360.0 / 2 ** z / TILE) < SMOOTH_FROM:
            return self._nearest(fx, fy, cin, rin)
        # bilinear weights between the pixel centres around each tile pixel (clamped at the edges)
        gx, gy = fx - 0.5, fy - 0.5
        x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
        tx, ty = (gx - x0).astype(np.float32), (gy - y0).astype(np.float32)
        xa, xb = np.clip(x0, 0, self.w - 1), np.clip(x0 + 1, 0, self.w - 1)
        ya, yb = np.clip(y0, 0, self.h - 1)[:, None], np.clip(y0 + 1, 0, self.h - 1)[:, None]
        ty = ty[:, None]

        def interp(a):
            return (a[ya, xa] * (1 - tx) + a[ya, xb] * tx) * (1 - ty) + (a[yb, xa] * (1 - tx) + a[yb, xb] * tx) * ty

        alpha = (rin[:, None] & cin[None, :]).astype(np.float32)
        if self.maskf is not None:
            alpha = alpha * interp(self.maskf)
            if not (alpha > 0).any():
                return None
        out = np.zeros((TILE, TILE, 4), np.uint8)
        out[..., :3] = colourise_log(interp(self.log_smooth))
        out[..., 3] = np.round(255 * np.clip(alpha, 0, 1)).astype(np.uint8)
        return out

    def _nearest(self, fx, fy, cin, rin) -> np.ndarray | None:
        r = np.clip(np.floor(fy).astype(int), 0, self.h - 1)[:, None]
        c = np.clip(np.floor(fx).astype(int), 0, self.w - 1)[None, :]
        inside = rin[:, None] & cin[None, :]
        if self.mask is not None:
            inside = inside & self.mask[r, c]
            if not inside.any():
                return None
        out = np.zeros((TILE, TILE, 4), np.uint8)
        out[..., :3] = colourise_log(self.log[r, c])
        out[..., 3] = np.where(inside, 255, 0)
        return out

    @lru_cache(maxsize=2048)
    def png(self, z: int, x: int, y: int) -> bytes | None:
        a = self.rgba(z, x, y)
        if a is None:
            return None
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(a, "RGBA").save(buf, "PNG", optimize=False, compress_level=6)
        return buf.getvalue()


def find_viirs(inter: Path) -> Path | None:
    """Newest viirs_tur_<year>.tif in the interim folder."""
    files = sorted(inter.glob("viirs_tur_[0-9][0-9][0-9][0-9].tif"))
    return files[-1] if files else None
