"""Special land use. Tags and polygons are hand-made, NOT real OSM data."""
import h3
import numpy as np
import pandas as pd
import shapely

from gapmap.landuse import classify, coverage_by_hex, hex_landuse, residential_factor


def test_classify():
    assert classify({"landuse": "industrial", "name": "Gebze Organize Sanayi Bölgesi"}) == "osb"
    assert classify({"landuse": "industrial", "name": "Kayseri OSB"}) == "osb"
    assert classify({"landuse": "industrial", "name": "Demir Çelik Fabrikası"}) == "industrial"
    assert classify({"aeroway": "aerodrome", "name": "Esenboğa"}) == "airport"
    assert classify({"landuse": "military"}) == "military"
    assert classify({"landuse": "port"}) == "port"
    assert classify({"landuse": "residential"}) is None


def _hex_poly(cell):
    return shapely.Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(cell)])


def test_coverage_full_half_and_no_double_count():
    cell = h3.latlng_to_cell(39.93, 32.85, 8)
    hp = _hex_poly(cell)
    s = coverage_by_hex([hp], 8)
    assert np.isclose(s[cell], 1.0)
    # the same polygon twice must not count twice (union first)
    assert np.isclose(coverage_by_hex([hp, hp], 8)[cell], 1.0)
    # west half of the hex
    x0, y0, x1, y1 = hp.bounds
    half = shapely.box(x0 - 1, y0 - 1, hp.centroid.x, y1 + 1)
    assert abs(coverage_by_hex([half], 8)[cell] - 0.5) < 0.02


def test_hex_landuse_union_across_classes():
    cell = h3.latlng_to_cell(39.93, 32.85, 8)
    hp = _hex_poly(cell)
    areas = pd.DataFrame({"cls": ["osb", "industrial"], "geometry": [hp, hp]})   # OSB outline + factory inside
    lu = hex_landuse(areas, 8).set_index("h3").loc[cell]
    assert np.isclose(lu.share_osb, 1.0) and np.isclose(lu.share_industrial, 1.0)
    assert np.isclose(lu.share_special, 1.0)           # not 2.0
    assert lu.landuse_class == "osb"


def test_residential_factor():
    lu = pd.DataFrame({"h3": ["a", "b"], "share_special": [1.0, 0.4]})
    f = residential_factor(pd.Series(["a", "b", "c"]), lu)
    assert np.allclose(f, [0.0, 0.6, 1.0])                       # hex not in table -> 1
    assert np.allclose(residential_factor(pd.Series(["a"]), None), [1.0])


def test_webdata_carries_landuse():
    from gapmap import webdata

    cell = h3.latlng_to_cell(39.93, 32.85, 8)
    pred = pd.DataFrame({"h3": [cell], "population": [500.0], "status": ["unmeasured"], "risk_band": ["medium"],
                         "p_underserved": [0.6], "fixed_tests": [0], "fixed_download_kbps": [np.nan],
                         "pred_download_kbps": [50000.0]})
    feats = pd.DataFrame({"h3": [cell], "lat": [39.93], "lon": [32.85], "province": ["Ankara"]})
    lu = pd.DataFrame({"h3": [cell], "share_special": [0.8], "landuse_class": ["osb"]})
    d = webdata.hex_detail(webdata.MapData(fine=webdata.build_fine(pred, feats, lu)), cell)
    assert np.isclose(d["share_special"], 0.8) and d["landuse_class"] == "osb"
    d0 = webdata.hex_detail(webdata.MapData(fine=webdata.build_fine(pred, feats)), cell)
    assert d0["share_special"] == 0.0 and d0["landuse_class"] == ""
