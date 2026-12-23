"""Hex raster tiles for the 3D view. Synthetic hexes near Ankara, NOT real data."""
import io
import math

import h3
import numpy as np
from PIL import Image

from gapmap.hextiles import FILL, OUTLINE_FILL_ALPHA, TILE, HexTiles, outline_width


def _tile(lat, lon, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return z, x, y


def _toy():
    centre = h3.latlng_to_cell(39.93, 32.85, 8)
    ring = sorted(h3.grid_disk(centre, 1))
    cats = ["underserved" if c == centre else "served" for c in ring]
    return centre, HexTiles(ring, cats)


def test_polygons_have_the_category_colours():
    centre, ht = _toy()
    lat, lon = h3.cell_to_latlng(centre)
    z, x, y = _tile(lat, lon, 12)
    a = ht.rgba(z, x, y)
    assert a is not None and a.shape == (TILE, TILE, 4)
    assert ht.hex_px(12) > 30                                            # polygons, not dots
    colours = {tuple(c) for c in a.reshape(-1, 4)}
    assert FILL["underserved"] in colours and FILL["served"] in colours
    assert (0, 0, 0, 0) in colours                                       # outside the hexes: transparent
    # hiding a category removes its colour
    b = ht.rgba(z, x, y, frozenset({"underserved"}))
    assert FILL["underserved"] not in {tuple(c) for c in b.reshape(-1, 4)}


def test_outline_style_keeps_the_imagery_visible():
    centre, ht = _toy()
    lat, lon = h3.cell_to_latlng(centre)
    z, x, y = _tile(lat, lon, 12)
    filled, outlined = ht.rgba(z, x, y), ht.rgba(z, x, y, outline=True)
    colours = {tuple(c) for c in outlined.reshape(-1, 4)}
    assert (*FILL["underserved"][:3], 255) in colours                    # opaque coloured outline
    assert (*FILL["underserved"][:3], OUTLINE_FILL_ALPHA) in colours     # faint tint inside
    assert FILL["underserved"] not in colours
    inside = outlined[..., 3] > 0
    # most covered pixels are now nearly transparent: the background shows through
    assert (outlined[..., 3][inside] <= OUTLINE_FILL_ALPHA).mean() > 0.6
    assert (filled[..., 3][filled[..., 3] > 0] >= 150).all()            # the filled style covers it
    assert outline_width(5) < outline_width(30) < outline_width(100)


def test_dots_at_small_zoom_and_empty_tiles():
    centre, ht = _toy()
    lat, lon = h3.cell_to_latlng(centre)
    a = ht.rgba(*_tile(lat, lon, 6))
    assert ht.hex_px(6) < 3 and a is not None
    assert 0 < (a[..., 3] > 0).sum() < 200                               # a few dots
    assert ht.rgba(*_tile(10.0, 10.0, 6)) is None                        # far away
    assert Image.open(io.BytesIO(ht.png(*_tile(lat, lon, 12)))).size == (TILE, TILE)
    assert np.isclose(ht.hex_px(13), 2 * ht.hex_px(12))


def test_emphasised_dots_are_bigger_and_opaque():
    centre, ht = _toy()
    lat, lon = h3.cell_to_latlng(centre)
    plain, emph = ht.rgba(*_tile(lat, lon, 6)), ht.rgba(*_tile(lat, lon, 6), emph=True)
    assert (emph[..., 3] > 0).sum() > (plain[..., 3] > 0).sum()
    assert emph[..., 3].max() >= 235
    # only the dots change: polygons at large zooms are the same
    z = _tile(lat, lon, 13)
    assert (ht.rgba(*z) == ht.rgba(*z, emph=True)).all()
