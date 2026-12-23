"""Res-8 hex map as PNG raster tiles (web-mercator z/x/y), for the 3D terrain view.

deck.gl hexes stay a flat sheet at sea level when MapLibre terrain is on, but MapLibre raster
layers drape over the terrain. So the 3D view draws the same hex categories (same colours and
alphas as the 2D map in app/frontend/index.html) as images rendered here.

Tiles are 512 px (shown at 256 css px, sharp on high-DPI screens). From the zoom where a hex is
at least a few pixels wide every hex is drawn as its polygon; below that, each hex is one pixel
dot at its centre (draw order puts the measured-underserved and high-gap hexes on top).
"""
from __future__ import annotations

import io
import threading
from functools import lru_cache

import h3
import numpy as np

TILE = 512
# (r, g, b, alpha) as in the 2D map (CAT colours, fill alpha 150 served / 240 others)
FILL = {"served": (200, 200, 196, 150), "underserved": (224, 54, 44, 240), "high": (97, 27, 167, 240),
        "medium": (149, 91, 227, 240), "low": (192, 154, 255, 240), "sparse": (250, 250, 248, 40)}
SPARSE_LINE = (155, 155, 151, 255)
EDGE = (255, 255, 255, 200)
DOT = {**FILL, "sparse": (155, 155, 151, 60)}            # sparse as a faint dot of its outline colour
# later = on top where dots overlap at small zooms
DRAW_ORDER = ["sparse", "served", "low", "medium", "high", "underserved"]
POLYGON_MIN_PX = 3.0      # hex wider than this (tile pixels) -> polygons, else dots
EDGE_MIN_PX = 12.0        # white hex edges only when hexes are this wide
# Bigger, opaque dots for the 2D country view with a coverage filter (user feedback, Dec 2026): a
# res-8 hex is < 1 tile pixel there, so the chosen category was hard to see. Radius in tile pixels
# (512 px tiles shown at 256 px: radius 2 = a 5 x 5 block = about 2.5 screen pixels).
EMPH_DOT_R = 2
# Outline style (satellite background): coloured outline over a faint tint, as in the 2D map
OUTLINE_FILL_ALPHA = 28
OUTLINE_SPARSE_FILL = (250, 250, 248, 12)


@lru_cache(maxsize=1)
def blank_png() -> bytes:
    """A transparent 1 x 1 PNG: the empty tile for the 3D view (CesiumJS counts a 204 as a failed tile)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGBA", (1, 1), (0, 0, 0, 0)).save(buf, "PNG")
    return buf.getvalue()


def outline_width(w: float) -> int:
    """Outline width in tile pixels (tiles are shown at half size) for hexes w tile pixels wide."""
    return 2 if w < EDGE_MIN_PX else 4 if w < 60 else 6


def to_mercator(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 -> normalised web mercator (0..1, y down)."""
    lat = np.radians(np.clip(lat, -85.05112878, 85.05112878))
    return (np.asarray(lon) + 180.0) / 360.0, (1.0 - np.arcsinh(np.tan(lat)) / np.pi) / 2.0


class HexTiles:
    """Renders tiles from (h3 id, category) pairs; hex boundaries are prepared on first use."""

    def __init__(self, cells, categories):
        self.cells = np.asarray(cells)
        self.cats = np.asarray(categories)
        self._lock = threading.Lock()
        self._ready = False

    def _prepare(self) -> None:
        with self._lock:
            if self._ready:
                return
            n = len(self.cells)
            verts = np.empty((n, 6, 2))
            for i, c in enumerate(self.cells):
                b = h3.cell_to_boundary(c)                        # ((lat, lon), ...), 6 for hexagons
                b = (list(b) + [b[-1]] * 6)[:6]                    # (pentagons: none in Türkiye)
                verts[i] = b
            vx, vy = to_mercator(verts[..., 0], verts[..., 1])
            self.vx, self.vy = vx, vy
            self.cx, self.cy = vx.mean(1), vy.mean(1)
            self.radius = float(max(np.abs(vx - self.cx[:, None]).max(), np.abs(vy - self.cy[:, None]).max()))
            self.code = np.array([DRAW_ORDER.index(c) if c in DRAW_ORDER else 0 for c in self.cats], np.int8)
            self._ready = True

    def hex_px(self, z: int) -> float:
        """Approximate hex width in tile pixels at zoom z."""
        self._prepare()
        return 2 * self.radius * 2 ** z * TILE

    def rgba(self, z: int, x: int, y: int, hidden: frozenset = frozenset(),
             outline: bool = False, emph: bool = False) -> np.ndarray | None:
        """(512, 512, 4) uint8 tile, or None when no hex touches it. outline=True draws coloured
        outlines over a faint tint (satellite background) instead of filled hexes. emph=True draws
        the dots of small zooms bigger and opaque (2D country view with a coverage filter)."""
        self._prepare()
        n = 2 ** z
        pad = self.radius
        x0, x1, y0, y1 = x / n - pad, (x + 1) / n + pad, y / n - pad, (y + 1) / n + pad
        sel = (self.cx >= x0) & (self.cx <= x1) & (self.cy >= y0) & (self.cy <= y1)
        if hidden:
            sel &= ~np.isin(self.cats, list(hidden))
        idx = np.flatnonzero(sel)
        if not len(idx):
            return None
        w = self.hex_px(z)
        if w < POLYGON_MIN_PX:
            return self._dots(idx, z, x, y, w, emph)
        return self._polygons(idx, z, x, y, w, outline)

    def _dots(self, idx, z, x, y, w, emph: bool = False) -> np.ndarray:
        out = np.zeros((TILE, TILE, 4), np.uint8)
        n = 2 ** z
        px = np.floor((self.cx[idx] * n - x) * TILE).astype(int)
        py = np.floor((self.cy[idx] * n - y) * TILE).astype(int)
        r = 1 if w >= 1.5 else 0                                  # 3x3 dots when a hex is ~2 px
        if emph:
            r = max(r, EMPH_DOT_R)
        order = np.argsort(self.code[idx], kind="stable")
        px, py, codes = px[order], py[order], self.code[idx][order]
        colours = np.array([DOT[c] for c in DRAW_ORDER], np.uint8)
        if emph:
            colours[:, 3] = np.maximum(colours[:, 3], 235)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                qx, qy = px + dx, py + dy
                ok = (qx >= 0) & (qx < TILE) & (qy >= 0) & (qy < TILE)
                out[qy[ok], qx[ok]] = colours[codes[ok]]           # later rows (higher code) win
        return out

    def _polygons(self, idx, z, x, y, w, outline: bool = False) -> np.ndarray:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (TILE, TILE), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        n = 2 ** z
        px = (self.vx[idx] * n - x) * TILE
        py = (self.vy[idx] * n - y) * TILE
        edges = w >= EDGE_MIN_PX
        width = outline_width(w)
        order = np.argsort(self.code[idx], kind="stable") if outline else range(len(idx))
        for j in order:                      # outlines share edges: important categories drawn last
            i = idx[j]
            cat = self.cats[i]
            pts = np.column_stack([px[j], py[j]]).ravel().tolist()
            if outline:
                rgb = (SPARSE_LINE if cat == "sparse" else FILL.get(cat, FILL["low"]))[:3]
                fill = OUTLINE_SPARSE_FILL if cat == "sparse" else (*rgb, OUTLINE_FILL_ALPHA)
                draw.polygon(pts, fill=fill, outline=(*rgb, 255), width=width)
            elif cat == "sparse":
                draw.polygon(pts, fill=FILL["sparse"], outline=SPARSE_LINE, width=2 if w >= EDGE_MIN_PX else 1)
            else:
                draw.polygon(pts, fill=FILL.get(cat, FILL["low"]), outline=EDGE if edges else None, width=1)
        return np.asarray(img)

    @lru_cache(maxsize=1024)
    def png(self, z: int, x: int, y: int, hidden: frozenset = frozenset(), outline: bool = False,
            emph: bool = False) -> bytes | None:
        a = self.rgba(z, x, y, hidden, outline, emph)
        if a is None:
            return None
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(a, "RGBA").save(buf, "PNG", compress_level=6)
        return buf.getvalue()
