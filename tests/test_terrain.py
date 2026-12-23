"""Terrain features. The DEM arrays here are synthetic planes, NOT real elevation data."""
import numpy as np
import pandas as pd
from rasterio.transform import from_origin

from gapmap.terrain import M_PER_DEG_LAT, block_mean, finalize, slope_deg, tile_sums

PX = 3 / 3600          # GLO-90 pixel: 3 arc-seconds


def test_slope_of_a_north_south_ramp():
    # elevation rises 10 m per pixel towards the south -> slope = atan(10 / pixel height in metres)
    rows = np.arange(50, dtype=float)[:, None] * 10.0
    elev = np.repeat(rows, 40, axis=1)
    s = slope_deg(elev, 40.0, PX, PX)
    expected = np.degrees(np.arctan(10.0 / (PX * M_PER_DEG_LAT)))
    assert np.allclose(s[1:-1, 1:-1], expected, rtol=1e-6)


def test_flat_tile_gives_zero_slope_and_std():
    elev = np.full((40, 40), 850.0)
    sums = tile_sums(elev, from_origin(32.0, 40.0, PX, PX), resolution=8, block=2)
    f = finalize(sums)
    assert np.allclose(f.elev_mean_m, 850.0) and np.allclose(f.slope_mean_deg, 0.0)
    assert np.allclose(f.elev_std_m, 0.0, atol=1e-6)


def test_block_mean_and_pixel_level_std():
    a = np.array([[0.0, 2.0], [4.0, 6.0]])
    assert block_mean(a, 2)[0, 0] == 3.0
    # one block: mean 3, E[x²] = (0+4+16+36)/4 = 14 -> std = sqrt(14 - 9) = sqrt(5) (pixel-level)
    sums = pd.DataFrame({"n": [1], "elev": [3.0], "elev2": [block_mean(a ** 2, 2)[0, 0]], "slope": [0.0]},
                        index=pd.Index(["x"], name="h3"))
    assert np.isclose(finalize(sums).elev_std_m.iloc[0], np.sqrt(5.0))
