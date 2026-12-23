import numpy as np
import rasterio
from rasterio.transform import from_origin

from gapmap.population import raster_to_h3


def test_raster_sum_is_preserved(tmp_path):
    # 20 x 20 pixels of 3 arc-seconds near Eskişehir; 2 people per pixel, one NoData pixel
    a = np.full((20, 20), 2.0, dtype="float32")
    a[0, 0] = -99999
    p = tmp_path / "pop.tif"
    with rasterio.open(p, "w", driver="GTiff", height=20, width=20, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(30.5, 39.8, 1 / 1200, 1 / 1200),
                       nodata=-99999) as dst:
        dst.write(a, 1)
    out = raster_to_h3(p, 7, rows_per_strip=7)
    assert out["population"].sum() == 2.0 * 399
    assert out["n_pixels"].sum() == 399
