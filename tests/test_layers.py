"""Extra data layers: raster -> H3 stats, Overture SQL / tidy, RWI join.
All rasters and tables here are synthetic, NOT real GHSL / Overture / RWI data."""
import h3
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from gapmap.buildings import overture_buildings_sql, province_spread, tidy_buildings
from gapmap.rasters import combine_stats, raster_stats_to_h3
from gapmap.wealth import rwi_to_cells


def _tif(path, arr, transform, crs, nodata=None):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=nodata) as dst:
        dst.write(arr.astype("float32"), 1)
    return path


def test_raster_stats_geographic_mean_and_zero_handling(tmp_path):
    px = 0.0005
    arr = np.full((20, 20), 4.0)
    arr[0, 0] = 0.0
    arr[1, 1] = -9999.0
    p = _tif(tmp_path / "a.tif", arr, from_origin(32.0, 40.0, px, px), "EPSG:4326", nodata=-9999.0)
    s = raster_stats_to_h3(p, 7, rows_per_strip=7)          # strips must not change the result
    assert s["n"].sum() == 400 - 2                           # zero and nodata skipped
    assert np.allclose(s["sum"] / s["n"], 4.0) and np.allclose(s["max"], 4.0)
    s0 = raster_stats_to_h3(p, 7, keep_zero=True)
    assert s0["n"].sum() == 400 - 1                          # zero kept, nodata still skipped


def test_raster_stats_reprojects_projected_rasters(tmp_path):
    # one 100 m pixel in Web Mercator at a known spot -> must land in the H3 cell of that spot
    lon, lat = 32.85, 39.93
    x = lon * 20037508.34 / 180
    y = np.log(np.tan((90 + lat) * np.pi / 360)) * 20037508.34 / np.pi
    p = _tif(tmp_path / "m.tif", np.array([[7.0]]), from_origin(x - 50, y + 50, 100, 100), "EPSG:3857")
    s = raster_stats_to_h3(p, 8)
    assert list(s["h3"]) == [h3.latlng_to_cell(lat, lon, 8)]
    assert raster_stats_to_h3(p, 8, bbox=(33.0, 39.0, 34.0, 40.0)).empty     # outside bbox
    assert raster_stats_to_h3(p, 8, max_value=5.0)["sum"].iloc[0] == 5.0      # clipped, not dropped


def test_combine_stats_merges_tile_borders():
    a = pd.DataFrame({"h3": ["x", "y"], "sum": [2.0, 1.0], "n": [1, 1], "max": [2.0, 1.0]})
    b = pd.DataFrame({"h3": ["x"], "sum": [6.0], "n": [2], "max": [5.0]})
    c = combine_stats([a, b, pd.DataFrame()]).set_index("h3")
    assert c.loc["x", "sum"] == 8.0 and c.loc["x", "n"] == 3 and c.loc["x", "max"] == 5.0


def test_overture_sql_has_bbox_pruning_and_osm_split():
    q = overture_buildings_sql("2026-11-18.0", [25.5, 35.7, 45.0, 42.2], 8)
    assert "release/2026-11-18.0/theme=buildings" in q
    assert "bbox.xmin >= 25.5" in q and "bbox.ymax <= 42.2" in q
    assert "ST_Area_Spheroid(geometry)" in q and "'OpenStreetMap'" in q and ", 8))" in q


def test_tidy_buildings_filters_to_grid_and_province_spread():
    raw = pd.DataFrame({"h3": ["b", "a", "z"], "n_buildings": [3, 1, 9], "building_m2": [300.04, 99.96, 1.0],
                        "n_buildings_osm": [1, 0, 9]})
    t = tidy_buildings(raw, valid_cells={"a", "b"})
    assert list(t["h3"]) == ["a", "b"] and t["building_m2"].tolist() == [100.0, 300.0]
    tab = pd.DataFrame({"province": ["P", "P", "Q"], "population": [1000, 1000, 500],
                        "n_buildings": [100, 300, 50]})
    s = province_spread(tab, "n_buildings")
    assert s.loc["P", "per_1000"] == 200 and s.loc["Q", "per_1000"] == 100


def test_rwi_idw_fallback_and_missing():
    rwi = pd.DataFrame({"latitude": [39.0, 39.0], "longitude": [32.0, 32.02], "rwi": [1.0, -1.0],
                        "error": [0.2, 0.4]})
    cells = pd.DataFrame({"h3": ["mid", "near_a", "coast", "far"],
                          "lat": [39.0, 39.0, 39.0, 39.0],
                          "lon": [32.01, 32.0, 32.0 - 0.12, 32.0 - 0.6]})    # ~0, 0.86, ~10 km, ~52 km
    out = rwi_to_cells(rwi, cells, k=2, max_km=6.0, fallback_km=30.0).set_index("h3")
    assert abs(out.loc["mid", "rwi"]) < 1e-9                  # equidistant -> mean of +1 and -1
    assert out.loc["near_a", "rwi"] > 0.5                     # nearer tile dominates
    assert out.loc["coast", "rwi"] == 1.0 and out.loc["coast", "rwi_error"] == 0.2   # nearest-tile fallback
    assert np.isnan(out.loc["far", "rwi"]) and out.loc["far", "rwi_dist_km"] > 30


def test_viirs_window_and_cells(tmp_path):
    import gzip

    from gapmap.nightlights import extract_window, viirs_to_cells

    px = 1 / 240                                              # 15 arc-seconds, like EOG VNL
    arr = np.zeros((480, 480))
    arr[:240, :] = 2.0                                        # northern half lit
    arr[0, 0] = 5000.0                                        # flare -> clipped
    src = _tif(tmp_path / "g.tif", arr, from_origin(31.0, 41.0, px, px), "EPSG:4326")
    gz = tmp_path / "g.tif.gz"
    gz.write_bytes(gzip.compress(src.read_bytes()))
    cut = extract_window(gz, (31.5, 39.5, 32.5, 40.5), tmp_path / "cut.tif")
    with rasterio.open(cut) as c:
        assert c.width == 240 and c.height == 240
    lat_n, lat_s, lon = 40.25, 39.75, 32.0
    grid = pd.DataFrame({"h3": [h3.latlng_to_cell(lat_n, lon, 8), h3.latlng_to_cell(lat_s, lon, 8)],
                         "lat": [lat_n, lat_s], "lon": [lon, lon]})
    v = viirs_to_cells(cut, grid, 8).set_index("h3")
    assert np.isclose(v["viirs_mean"].iloc[0], 2.0) and v["viirs_mean"].iloc[1] == 0.0
    assert (v["viirs_px"] > 0).all()
    full = viirs_to_cells(src, pd.DataFrame({"h3": [h3.latlng_to_cell(41.0 - px / 2, 31.0 + px / 2, 8)],
                                             "lat": [41.0 - px / 2], "lon": [31.0 + px / 2]}), 8)
    assert full["viirs_max"].iloc[0] == 1000.0


def test_layer_features_from_interim_files(tmp_path):
    from gapmap import layer_features as lf

    lat, lon = 39.0, 32.0
    c = h3.latlng_to_cell(lat, lon, 8)
    nb = [x for x in h3.grid_disk(c, 1) if x != c][0]
    t = pd.DataFrame({"h3": [c], "lat": [lat], "lon": [lon], "population": [50.0], "area_km2": [0.75]})
    pd.DataFrame({"h3": [c, nb], "n_buildings": [10, 5], "building_m2": [1500.0, 500.0],
                  "n_buildings_osm": [0, 0]}).to_parquet(tmp_path / "buildings_r8.parquet")
    pd.DataFrame({"h3": [c], "viirs_mean": [3.0], "viirs_max": [9.0]}).to_parquet(tmp_path / "viirs_r8.parquet")
    pd.DataFrame({"operator": ["Turkcell", "Vodafone"], "lat": [lat, lat + 0.1], "lon": [lon, lon],
                  "updated": [1_500_000_000, 1_700_000_000]}).to_parquet(tmp_path / "lte_sites.parquet")
    pd.DataFrame({"h3": [nb], "tests": [4], "upload_kbps": [np.expm1(2.0)], "latency_ms": [np.expm1(3.0)]}) \
        .to_parquet(tmp_path / "ookla_mobile_2025_r8.parquet")

    f = lf.buildings(t, tmp_path, 8).iloc[0]
    assert np.isclose(f["bld_log_n"], np.log1p(10)) and np.isclose(f["bld_log_n_k1"], np.log1p(15))
    assert np.isclose(f["bld_m2_share"], 1500 / 750_000) and f["bld_mean_m2"] == 150 and f["bld_per_person"] == 0.2
    v = lf.viirs(t, tmp_path, 8).iloc[0]
    assert np.isclose(v["viirs_log"], np.log1p(3.0)) and np.isclose(v["viirs_log_k1"], np.log1p(3.0 / 7))
    w = lf.towers(t, tmp_path, 8).iloc[0]
    assert w["reg_dist_lte_km"] < 0.01 and 11 < w["reg_dist_lte_recent_km"] < 11.3     # 2017 site is not recent
    assert w["reg_lte_sites_5km"] == 1 and w["reg_dist_turkcell_km"] < 0.01
    m = lf.mobile_fingerprint(t, tmp_path, 8, 2025).iloc[0]
    assert np.isnan(m["mob_log_upload"]) and np.isclose(m["nb2_mob_log_upload"], 2.0)   # own none, neighbour yes
