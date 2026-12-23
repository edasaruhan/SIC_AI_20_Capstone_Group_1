"""Night-light tiles from a synthetic raster (not VIIRS data)."""
import io

import numpy as np

from gapmap.tiles import BACKGROUND, NightLights, colourise, tile_lonlat


def test_tile_lonlat_corners():
    lon, lat = tile_lonlat(0, 0, 0)
    assert np.isclose(lon[0], -180 + 360 / 512) and np.isclose(lon[-1], 180 - 360 / 512)
    assert lat[0] > 85 - 1 and lat[-1] < -85 + 1 and np.all(np.diff(lat) < 0)


def test_colourise_ramp():
    c = colourise(np.array([[np.nan, 0.0, 0.3, 300.0, 5000.0]]))
    assert tuple(c[0, 0]) == tuple(c[0, 1]) == tuple(c[0, 2]) == BACKGROUND
    assert tuple(c[0, 3]) == tuple(c[0, 4]) == (255, 255, 235)


def test_tiles_inside_and_outside_the_raster():
    data = np.zeros((40, 80), np.float32)
    data[20, 40] = 500.0                                    # one bright pixel near (39.9 N, 35.0 E)
    nl = NightLights(data, west=34.0, north=40.0, res_deg=0.025)      # pixel ~1.1 tile pixels at z6: nearest
    assert nl.bounds == (34.0, 39.0, 36.0, 40.0)
    assert nl.rgba(6, 0, 0) is None                          # far away
    a = nl.rgba(6, 38, 24)                                   # covers 33.75–39.4 E, 36.6–40.98 N
    assert a is not None and a.shape == (256, 256, 4)
    assert a[..., 3].max() == 255 and a[..., 3].min() == 0   # partly outside the window -> transparent
    assert (a[..., :3].astype(int).sum(-1) > 600).any()      # the bright pixel is there
    from PIL import Image
    assert Image.open(io.BytesIO(nl.png(6, 38, 24))).size == (256, 256)


def test_mask_clips_the_tiles_to_the_country():
    data = np.full((40, 80), 50.0, np.float32)
    mask = np.zeros((40, 80), bool)
    mask[:, :40] = True                                      # only the western half is "inside"
    full = NightLights(data, west=34.0, north=40.0, res_deg=0.025).rgba(6, 38, 24)
    clipped = NightLights(data, west=34.0, north=40.0, res_deg=0.025, mask=mask).rgba(6, 38, 24)
    assert 0 < (clipped[..., 3] > 0).sum() < (full[..., 3] > 0).sum()
    lon, lat = tile_lonlat(6, 38, 24)
    rows = (lat > 39.05) & (lat < 39.95)                     # inside the raster window
    assert clipped[rows][:, lon > 35.05, 3].max() == 0       # east of the mask edge (35.0 E): transparent
    assert clipped[rows][:, (lon > 34.05) & (lon < 34.95), 3].min() == 255   # west of it: drawn
    # a mask with nothing inside the tile gives no tile at all
    assert NightLights(data, 34.0, 40.0, 0.025, mask=np.zeros((40, 80), bool)).rgba(6, 38, 24) is None


def test_from_tif_with_a_clip_polygon(tmp_path):
    import json

    import rasterio
    from rasterio.transform import from_origin
    tif = tmp_path / "viirs_tur_2025.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=40, width=80, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(34.0, 40.0, 0.025, 0.025)) as r:
        r.write(np.full((1, 40, 80), 50.0, np.float32))
    clip = tmp_path / "adm0.geojson"
    clip.write_text(json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[[34, 39], [35, 39], [35, 40], [34, 40], [34, 39]]]}}]}))
    nl = NightLights.from_tif(tif, clip=clip)
    assert nl.mask is not None and 0.45 < nl.mask.mean() < 0.6     # about the western half (all_touched)
    assert NightLights.from_tif(tif).mask is None


def test_close_zoom_tiles_are_smooth():
    data = np.zeros((40, 80), np.float32)
    data[19:22, 29:32] = 500.0                               # a bright 3 x 3 block around 34.76 E, 39.49 N
    mask = np.zeros((40, 80), bool)
    mask[:, :40] = True                                      # "inside" = west of 35.0 E
    nl = NightLights(data, west=34.0, north=40.0, res_deg=0.025, mask=mask)
    # zoom 8: a raster pixel is ~4.6 tile pixels -> blurred + interpolated; the light fades out gradually
    a = nl.rgba(8, 152, 97).astype(int)
    lon, lat = tile_lonlat(8, 152, 97)
    row = int(np.argmin(abs(lat - 39.4875)))                 # through the bright pixel centre
    lum = a[row, :, :3].sum(-1)
    peak = int(np.argmax(lum))
    assert abs(lon[peak] - 34.7625) < 0.01 and lum[peak] > 600
    edge = int(np.argmin(abs(lon - (34.7625 - 0.05))))       # 2 raster pixels west of the centre
    assert len(set(lum[edge:peak + 1])) >= 8                 # a gradient, not flat squares
    assert all(np.diff(lum[edge:peak + 1]) >= 0)             # brightening towards the block
    # the mask edge (35.0 E) is soft: some pixels are partly transparent
    alpha = a[row, :, 3]
    assert ((alpha > 0) & (alpha < 255)).any()
    assert alpha[lon > 35.02].max() == 0 and alpha[(lon > 34.05) & (lon < 34.98)].min() == 255
    # zoomed out (z 6) the same raster is drawn with the nearest pixel: hard mask edge
    b = nl.rgba(6, 38, 24)
    assert set(np.unique(b[..., 3])) <= {0, 255}
