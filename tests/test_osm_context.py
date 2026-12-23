import h3
import numpy as np
import pandas as pd

from gapmap.osm_context import POI_CATS, context_features, poi_category


def test_poi_category_from_tags():
    assert poi_category({"amenity": "school"}) == "school"
    assert poi_category({"amenity": "college"}) == "university"
    assert poi_category({"healthcare": "hospital"}) == "hospital"
    assert poi_category({"amenity": "doctors"}) == "clinic"           # e.g. aile sağlığı merkezi
    assert poi_category({"healthcare": "pharmacy"}) == "pharmacy"
    assert poi_category({"amenity": "cafe"}) is None


def test_context_features_counts_distances_and_names():
    # two hexes ~30 km apart; synthetic points only
    a = h3.latlng_to_cell(39.90, 32.85, 8)
    b = h3.latlng_to_cell(40.17, 32.85, 8)
    grid = pd.DataFrame({"h3": [a, b]})
    grid["lat"] = [h3.cell_to_latlng(c)[0] for c in grid.h3]
    grid["lon"] = [h3.cell_to_latlng(c)[1] for c in grid.h3]
    la, lo = grid.loc[0, ["lat", "lon"]]
    points = pd.DataFrame([
        ("school", "Atatürk İlkokulu", la, lo, np.nan),
        ("school", "", la + 0.0005, lo, np.nan),
        ("village", "Karaköy", la + 0.27, lo, np.nan),
        ("peak", "Elmadağ", la + 0.01, lo + 0.01, 1855.0),
        ("bridge", "", la, lo + 0.001, np.nan),
    ], columns=["cat", "name", "lat", "lon", "ele"])
    empty = pd.DataFrame({"lat": [], "lon": [], "name": []})
    river = pd.DataFrame({"lat": [la + 0.27], "lon": [lo], "name": ["Kızılırmak"]})
    ctx = {"points": points, "river": river, "stream": empty, "lake_shore": empty}
    f = context_features(grid, ctx, 8).set_index("h3")
    assert f.loc[a, "n_school"] == 2 and f.loc[b, "n_school"] == 0
    assert f.loc[a, "dist_school_km"] < 0.5 and f.loc[b, "dist_school_km"] > 25
    assert f.loc[b, "village_name"] == "Karaköy" and f.loc[b, "dist_village_km"] < 1
    assert f.loc[a, "peak_name"] == "Elmadağ" and f.loc[a, "peak_ele_m"] == 1855
    assert f.loc[a, "n_bridge_k1"] == 1
    assert f.loc[b, "river_name"] == "Kızılırmak" and f.loc[b, "dist_river_km"] < 1
    assert np.isnan(f.loc[a, "dist_stream_km"])                         # no streams at all
    assert np.isnan(f.loc[a, "dist_hospital_km"]) and f.loc[a, "hospital_name"] == ""
    assert all(f"n_{c}" in f.columns for c in POI_CATS)


def test_refine_health_uses_names():
    from gapmap.osm_context import refine_health
    p = pd.DataFrame({"cat": ["hospital", "hospital", "hospital", "clinic", "hospital"],
                      "name": ["Uzunhacı Sağlık Evi", "Erzin Devlet Hastanesi", "", "Merkez Hastanesi",
                               "İSTANBUL AİLE SAĞLIĞI MERKEZİ"]})
    assert refine_health(p)["cat"].tolist() == ["clinic", "hospital", "hospital", "hospital", "clinic"]


def test_hex_around_block_and_thresholds():
    from gapmap.around import hex_around
    row = pd.Series({"dist_place_km": 1.94, "place_name": "Ağıdere", "place_type": "village",
                     "n_school": 1, "dist_school_km": 0.2, "school_name": "Ağıdere İlkokulu",
                     "n_hospital": 0, "dist_hospital_km": 61.0, "hospital_name": "Uzak Devlet Hastanesi",
                     "dist_peak_km": 20.0, "peak_name": "Uzak Dağ", "peak_ele_m": 2000.0,
                     "dist_river_km": 0.8, "river_name": "", "dist_stream_km": 5.0,
                     "dist_lake_shore_km": np.nan, "lake_shore_name": "",
                     "dist_bridge_km": 0.3, "n_bridge_k1": 2.0,
                     "elev_mean_m": 617.4, "slope_mean_deg": 12.94, "elev_std_m": 38.2})
    a = hex_around(row)
    assert a["place"] == {"name": "Ağıdere", "type": "village", "km": 1.9}
    s = {x["cat"]: x for x in a["services"]}
    assert s["school"]["in_hex"] == 1 and s["hospital"]["near"] is False       # 61 km > 50 km
    kinds = [n["kind"] for n in a["nature"]]
    assert kinds == ["river", "bridge"]                     # peak 20 km and stream 5 km are too far
    assert a["terrain"] == {"elev_m": 617, "slope_deg": 12.9, "ruggedness_m": 38}


def test_zone_around_counts_inside_the_zone_only():
    from gapmap.around import zone_around
    c = h3.latlng_to_cell(39.9, 32.85, 8)
    r6 = h3.cell_to_parent(c, 6)
    la, lo = h3.cell_to_latlng(c)
    pts = pd.DataFrame([("school", "A", la, lo, np.nan, r6), ("school", "B", 41.0, 29.0, np.nan, "other"),
                        ("village", "Küçükköy", la, lo, np.nan, r6), ("peak", "Tepe", la, lo, 1200.0, r6),
                        ("bridge", "", la, lo, np.nan, r6)],
                       columns=["cat", "name", "lat", "lon", "ele", "r6"])
    osm = {"points": pts, "river": pd.DataFrame({"r6": [r6, "other"], "name": ["Çubuk Çayı", "Sakarya"], "samples": [5, 9]})}
    fine = pd.DataFrame({"h3": [c], "population": [500.0]})
    z = zone_around(osm, {r6}, fine, pd.DataFrame({"elev_mean_m": [900.0, 1100.0]}))
    assert z["counts"]["school"] == 1 and z["counts"]["bridge"] == 1
    assert z["places"] == [{"name": "Küçükköy", "type": "village"}] and z["rivers"] == ["Çubuk Çayı"]
    assert z["peak"] == {"name": "Tepe", "ele": 1200.0} and z["elev"] == {"min": 900, "max": 1100}
    assert z["lakes"] == []
