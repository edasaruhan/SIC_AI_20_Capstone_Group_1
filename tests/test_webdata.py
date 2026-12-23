"""Web-map data layer. All data here is synthetic (a few hexes near Ankara), NOT real results."""
import h3
import numpy as np
import pandas as pd
import pytest

from gapmap import webdata

CENTRE = h3.latlng_to_cell(39.93, 32.85, 8)


def _toy():
    cells = sorted(h3.grid_disk(CENTRE, 1))                        # 7 res-8 hexes
    status = ["served", "underserved", "unmeasured", "unmeasured", "unmeasured", "uninhabited", "served"]
    pred = pd.DataFrame({
        "h3": cells, "population": [100, 50, 200, 10, 40, 0, 300], "status": status,
        "risk_band": ["", "", "high", "low", "medium", "", ""],
        "p_underserved": [0.1, 0.9, 0.8, 0.1, 0.5, 0.0, 0.05],
        "fixed_tests": [20, 8, 0, 1, 2, 0, 50],
        "fixed_download_kbps": [50000, 6000, np.nan, np.nan, np.nan, np.nan, 90000],
        "pred_download_kbps": [48000, 30000, 40000, 60000, 50000, 70000, 85000],
    })
    ll = [h3.cell_to_latlng(c) for c in cells]
    feats = pd.DataFrame({"h3": cells, "lat": [p[0] for p in ll], "lon": [p[1] for p in ll], "province": "Ankara"})
    return pred, feats


def test_build_fine_drops_uninhabited_and_sets_risk():
    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    assert len(fine) == 6 and (fine.status != "uninhabited").all()
    r = fine.set_index("status")["risk"]
    assert r["underserved"] == 1.0 and (r["served"] == 0.0).all()
    assert sorted(fine[fine.status == "unmeasured"].risk) == [0.1, 0.5, 0.8]   # = P(slow)


def test_aggregate_sums_people_and_risk():
    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    g = webdata.aggregate(fine, 6)
    assert g["people"].sum() == fine["population"].sum() == 700
    # risk-weighted people: 50*1 + 200*0.8 + 10*0.1 + 40*0.5 = 231
    assert np.isclose(g["risk_people"].sum(), 231)
    assert np.isclose(g["risk_people"].sum() / g["people"].sum(), (g.risk_share * g.people).sum() / g.people.sum())
    assert g["underserved_hexes"].sum() == 1 and g["high_risk_people"].sum() == 200


def test_in_bbox():
    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    assert len(webdata.in_bbox(fine, (32.0, 39.5, 33.5, 40.5))) == 6
    assert len(webdata.in_bbox(fine, (26.0, 36.0, 27.0, 37.0))) == 0


def test_hex_detail_hides_predicted_speed_and_finds_zone():
    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    unm = fine[fine.risk_band == "high"].h3.iloc[0]
    reasons = pd.DataFrame({"h3": [unm], "reason1": ["Distance to nearest city: 48 km"],
                            "reason1_feature": ["dist_city_km"], "reason1_shap": [0.7],
                            "reason2": [None], "reason3": [None]}).set_index("h3")
    sites = pd.DataFrame({"h3_r6": [h3.cell_to_parent(CENTRE, 6)], "rank": [1], "province": ["Ankara"],
                          "lat": [39.93], "lon": [32.85], "people_in_zone": [700.0],
                          "unmeasured_people_in_zone": [250.0], "underserved_hexes_in_zone": [1],
                          "risk_weighted_people": [231.0]})
    data = webdata.MapData(fine=fine, reasons=reasons, sites=sites)
    d = webdata.hex_detail(data, unm)
    assert "pred_download_kbps" not in d
    assert d["reasons"] == [{"text": "Distance to nearest city: 48 km", "feature": "dist_city_km", "shap": 0.7, "ref": None}]
    assert d["reasons_down"] == [] and d["reasons_shift"] is None
    assert d["zone_rank"] == 1 and d["fixed_download_kbps"] is None
    assert webdata.hex_detail(data, "8800000000fffff") is None
    # neighbourhood: 2 rings = 18 hexes; the toy grid has 6 other cells (1 of them uninhabited)
    nb = d["neighbourhood"]["counts"]
    assert sum(nb.values()) == 18 and nb["uninhabited"] == 18 - 5
    assert nb["served"] == 2 and nb["underserved"] == 1 and nb["low"] == 1 and nb["medium"] == 1

    fc = webdata.site_geojson(sites, k=1)
    assert fc["features"][0]["properties"]["rank"] == 1
    assert fc["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_validation_bands_reach_the_panel(tmp_path):
    # hand-made band table, NOT real validation results
    pd.DataFrame({"hexes": [10, 20, 70], "slow_later": [0.3, 0.2, 0.1]},
                 index=pd.Index(["high", "medium", "low"], name="risk_band")
                 ).to_csv(tmp_path / "validation_forward_2026_bands.csv")
    (tmp_path / "validation_forward_2026_bands_r7.csv").write_text("ignored")   # suffixed experiment file
    v = webdata.load_validation(tmp_path)
    assert v == {"year": 2026, "bands": {"high": 0.3, "medium": 0.2, "low": 0.1}}
    (tmp_path / "empty").mkdir()
    assert webdata.load_validation(tmp_path / "empty") is None

    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    data = webdata.MapData(fine=fine, validation=v)
    high = fine[fine.risk_band == "high"].h3.iloc[0]
    assert webdata.hex_detail(data, high)["band_check"] == {"year": 2026, "slow_share": 0.3}
    served = fine[fine.status == "served"].h3.iloc[0]
    assert webdata.hex_detail(data, served)["band_check"] is None            # measured: no band check


def test_context_percentiles_risk_pct_later_and_summary():
    pred, feats = _toy()
    feats["dist_city_km"] = [5.0, 10.0, 40.0, 20.0, 30.0, 50.0, 1.0]       # synthetic distances
    fine = webdata.build_fine(pred, feats)
    later = pd.DataFrame({"tests": [12], "download_kbps": [8000.0]},
                         index=pd.Index([fine[fine.risk_band == "high"].h3.iloc[0]], name="h3"))
    data = webdata.MapData(fine=fine, later=later, later_year=2026)
    high = fine[fine.risk_band == "high"].h3.iloc[0]
    d = webdata.hex_detail(data, high)
    ctx = {c["feature"]: c for c in d["context"]}
    assert ctx["dist_city_km"]["value"] == 40.0
    assert np.isclose(ctx["dist_city_km"]["pct"], 1.0)                 # farthest of the 6 inhabited hexes
    assert np.isclose(d["risk_pct"], 1.0) and d["category"] == "high"  # highest P among the 3 unmeasured
    assert d["later"] == {"year": 2026, "tests": 12, "kbps": 8000.0}
    served = fine[fine.status == "served"].h3.iloc[0]
    assert webdata.hex_detail(data, served)["risk_pct"] is None and webdata.hex_detail(data, served)["later"] is None

    s = webdata.summary(data)
    assert s["people"] == 700 and s["hexes"] == 6
    assert s["categories"]["high"] == {"people": 200.0, "hexes": 1}
    assert np.isclose(s["measured_share"], (100 + 50 + 300) / 700)
    p = s["provinces"][0]
    assert p["name"] == "Ankara" and p["people"] == 700 and np.isclose(p["risk_share"], 231 / 700, atol=1e-4)
    assert p["bbox"][0] < p["bbox"][2] and p["bbox"][1] < p["bbox"][3]


def test_records_rounds_and_nulls():
    df = pd.DataFrame({"h3": ["a", "b"], "x": [0.123456, np.nan]})
    assert webdata.records(df, ["h3", "x"], decimals=2) == [{"h3": "a", "x": 0.12}, {"h3": "b", "x": None}]


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from app.backend import main

    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    data = webdata.MapData(fine=fine, coarse={6: webdata.aggregate(fine, 6), 7: webdata.aggregate(fine, 7)})
    monkeypatch.setattr(main, "get_data", lambda: data)
    main._hex_tiles.cache_clear()
    yield TestClient(main.app)
    main._hex_tiles.cache_clear()


def test_api_hexes(client):
    j = client.get("/api/hexes?res=6").json()
    assert j["count"] == 1 and j["items"][0]["people"] == 700
    assert client.get("/api/hexes?res=8").status_code == 400                     # bbox required
    assert client.get("/api/hexes?res=8&bbox=33,40,32,39").status_code == 400    # min > max
    assert client.get("/api/hexes?res=5").status_code == 400
    j = client.get("/api/hexes?res=8&bbox=32,39.5,33.5,40.5").json()
    assert j["count"] == 6 and set(j["items"][0]) == {"h3", "category", "population"}
    assert client.get("/api/summary").json()["people"] == 700
    assert client.get("/api/hex/8800000000fffff").status_code == 404
    assert client.get("/api/sites").status_code == 503                           # no sites in toy data


def test_api_hex_tiles(client):
    import math
    n = 2 ** 12
    x = int((32.85 + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(39.93))) / math.pi) / 2 * n)
    r = client.get(f"/api/tiles/hexes/12/{x}/{y}.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get(f"/api/tiles/hexes/12/{x}/{y}.png?hide=served,underserved,high,medium,low,sparse").status_code == 204
    assert client.get("/api/tiles/hexes/12/0/0.png").status_code == 204          # no hex there
    assert client.get("/api/tiles/hexes/3/9/0.png").status_code == 400
    # blank=1 (CesiumJS 3D view): an empty tile is a transparent PNG, not a 204
    r = client.get("/api/tiles/hexes/12/0/0.png?blank=1")
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG")


def test_3d_view_config(client, monkeypatch):
    from app.backend import main
    from gapmap import imagery
    monkeypatch.setattr(imagery, "env_value", lambda name, env_file=None: {"CESIUM_ION_TOKEN": "tok"}.get(name))
    j = client.get("/api/earth").json()
    assert j["ion_token"] == "tok" and j["imagery"]["provider"] == "eox"      # no Esri key -> EOX imagery
    monkeypatch.setattr(imagery, "env_value", lambda name, env_file=None: None)
    assert client.get("/api/earth").json()["ion_token"] is None
    assert main.earth_config()["ion_token"] is None


def test_prior_measurement_reaches_the_panel():
    pred, feats = _toy()
    feats["prior_log_kbps"] = [np.nan, np.nan, np.log1p(4000), np.nan, np.nan, np.nan, np.nan]
    feats["prior_tests"] = [np.nan, np.nan, 3, np.nan, np.nan, np.nan, np.nan]
    data = webdata.MapData(fine=webdata.build_fine(pred, feats), prior_label="2023–24")
    cells = sorted(h3.grid_disk(CENTRE, 1))
    d = webdata.hex_detail(data, cells[2])
    assert d["prior"]["years"] == "2023–24" and d["prior"]["tests"] == 3
    assert d["prior"]["kbps"] == pytest.approx(4000)
    assert webdata.hex_detail(data, cells[3])["prior"] is None


def test_sparse_hex_is_its_own_category_with_zero_risk_and_band_check():
    pred, feats = _toy()
    i = pred.index[pred.risk_band == "low"][0]                    # the 10-person unmeasured hex
    pred.loc[i, ["status", "risk_band"]] = ["sparse", ""]
    fine = webdata.build_fine(pred, feats)
    row = fine.set_index("h3").loc[pred.loc[i, "h3"]]
    assert row["category"] == "sparse" and row["risk"] == 0.0 and np.isnan(row["risk_pct"])
    data = webdata.MapData(fine=fine, validation={"year": 2026, "bands": {"high": 0.4, "sparse": 0.2}})
    d = webdata.hex_detail(data, pred.loc[i, "h3"])
    assert d["band_check"] == {"year": 2026, "slow_share": 0.2}
    s = webdata.summary(data)
    assert s["categories"]["sparse"] == {"people": 10.0, "hexes": 1}


def test_load_validation_reads_calibrated_band_means(tmp_path):
    pd.DataFrame({"risk_band": ["high", "low"], "slow_later": [0.37, 0.06], "mean_p_cal": [0.39, 0.06]}).to_csv(
        tmp_path / "validation_forward_2026_bands.csv", index=False)
    v = webdata.load_validation(tmp_path)
    assert v == {"year": 2026, "bands": {"high": 0.37, "low": 0.06}, "bands_cal": {"high": 0.39, "low": 0.06}}


def test_point_layers(client, monkeypatch):
    from app.backend import main

    data = main.get_data()
    assert client.get("/api/points?layer=cells").status_code == 503              # not loaded
    assert client.get("/api/points?layer=towers").status_code == 400
    data.cells = pd.DataFrame({"lon": [32.85, 40.0], "lat": [39.93, 40.0], "operator": ["Turkcell", "Vodafone"],
                               "radio": ["LTE", "GSM"], "samples": [5, 2]})
    pts = pd.DataFrame({"cat": ["school", "peak", "pharmacy"], "name": ["A", "B", ""],
                        "lat": [39.93, 39.94, 39.95], "lon": [32.85, 32.86, 32.87]})
    data.osm = {"points": pts}
    j = client.get("/api/points?layer=cells").json()
    assert j["count"] == 2 and set(j["items"][0]) == {"lon", "lat", "operator", "radio", "samples"}
    j = client.get("/api/points?layer=cells&bbox=32,39.5,33.5,40.5").json()
    assert j["count"] == 1 and j["items"][0]["operator"] == "Turkcell"
    c = client.get("/api/summary").json()["cells"]
    assert c["n"] == 2 and c["share_east"] == 0.5 and c["people_share_east"] == 0.0
    j = client.get("/api/points?layer=services").json()
    assert [x["cat"] for x in j["items"]] == ["school", "pharmacy"]             # peaks are not services
    assert client.get("/api/points?layer=cells&bbox=1,2,3").status_code == 400


def test_load_cells(tmp_path):
    assert webdata.load_cells(tmp_path) is None
    pd.DataFrame({"lon": [30.0], "lat": [40.0], "operator": ["Turkcell"], "radio": ["LTE"], "samples": [3],
                  "cell": [1]}).to_parquet(tmp_path / "opencellid_tur.parquet")
    assert list(webdata.load_cells(tmp_path).columns) == webdata.CELL_COLUMNS


def test_districts_speed_agrees_and_area_outline(tmp_path):
    pred, feats = _toy()
    pred["pred_download_kbps_raw"] = [48000, 30000, 8000, 60000, 9000, 70000, 85000]   # high hex: 8 Mb/s
    cells = sorted(h3.grid_disk(CENTRE, 1))
    dist = pd.DataFrame({"h3": cells, "district": ["Çankaya"] * 4 + ["Keçiören"] * 3,
                         "district_key": ["ankara/cankaya"] * 4 + ["ankara/kecioren"] * 3,
                         "district_province": "Ankara"})
    fine = webdata.build_fine(pred, feats, districts=dist[["h3", "district", "district_key"]])
    # only the HIGH-band hex with a raw prediction < 10 Mb/s agrees (the medium one at 9 Mb/s does not)
    assert fine.loc[fine.speed_agrees, "h3"].tolist() == [cells[2]]
    ds = {d["key"]: d for d in webdata.district_summaries(fine)}
    assert ds["ankara/cankaya"]["people"] == 100 + 50 + 200 + 10 and ds["ankara/kecioren"]["people"] == 340
    assert ds["ankara/cankaya"]["underserved_hexes"] == 1 and ds["ankara/cankaya"]["province"] == "Ankara"

    dist.to_parquet(tmp_path / "districts_r8.parquet")
    data = webdata.MapData(fine=fine, area_cells=webdata.load_area_cells(tmp_path / "districts_r8.parquet"),
                           agree_check={"year": 2026, "both": 0.44, "n_both": 128, "band": 0.37})
    g = webdata.area_outline(data, "district", "ankara/cankaya")
    assert g["type"] in ("Polygon", "MultiPolygon")
    whole = webdata.area_outline(data, "province", "ANKARA")                    # normalised name
    assert whole["type"] == "Polygon" and len(whole["coordinates"][0]) == 6 * 3 + 1   # 7 hexes: 18 edges
    assert webdata.area_outline(data, "district", "nowhere/none") is None
    d = webdata.hex_detail(data, cells[2])
    assert d["district"] == "Çankaya" and d["speed_agrees"] and d["agree_check"]["both"] == 0.44
    assert webdata.hex_detail(data, cells[4])["agree_check"] is None
    assert webdata.summary(data)["speed_agrees_hexes"] == 1


def test_load_agree_check(tmp_path):
    assert webdata.load_agree_check(tmp_path) is None
    pd.DataFrame({"subset": ["all test hexes", "ranked only (no sparse)", "ranked only (no sparse)"],
                  "rule": ["bands: high", "bands: high", "combined: high AND speed < 10"],
                  "flagged": [400, 375, 128], "precision": [0.36, 0.371, 0.4375]}).to_csv(tmp_path / "labelling_2026.csv", index=False)
    assert webdata.load_agree_check(tmp_path) == {"year": 2026, "both": 0.4375, "n_both": 128, "band": 0.371}


def test_telecom_lte_layers_search_and_district_routes(client, tmp_path):
    from app.backend import main
    from gapmap.search import build_index

    data = main.get_data()
    pd.DataFrame({"cat": ["comm_mast", "police", "telecom"], "name": ["A", "B", "C"], "lat": [39.9, 39.9, 39.9],
                  "lon": [32.8, 32.8, 32.9]}).to_parquet(tmp_path / "osm_infra_points.parquet")
    pd.DataFrame({"operator": ["Turkcell", "Vodafone"], "enb": [1, 2], "lat": [39.9, 40.0], "lon": [32.8, 33.0],
                  "n_cells": [3, 1], "samples": [9, 2], "spread_km": [0.4, 250.0], "updated": [1735689600, 1600000000],
                  "n_sources": [1, 1]}).to_parquet(tmp_path / "lte_sites.parquet")
    data.telecom = webdata.load_telecom(tmp_path)
    data.lte, data.lte_dropped = webdata.load_lte(tmp_path)
    j = client.get("/api/points?layer=telecom").json()
    assert sorted(x["cat"] for x in j["items"]) == ["comm_mast", "telecom"]       # police is not telecom
    j = client.get("/api/points?layer=lte").json()
    assert j["count"] == 1 and j["items"][0]["year"] == 2025                      # 250 km spread dropped
    assert client.get("/api/summary").json()["lte"]["dropped"] == 1

    # 2G / 3G / 5G groups of the base-station layer
    from gapmap.towers import cell_groups
    reg = pd.DataFrame({"radio": ["GSM", "GSM", "GSM", "UMTS", "NR", "LTE"],
                        "operator": ["Turkcell", "Turkcell", "Vodafone", "Turkcell", "Turkcell", "Turkcell"],
                        "cell": [1, 2, 3, 4, 5, 6], "lat": [39.9001, 39.9003, 39.9001, 39.9, 39.9, 39.9],
                        "lon": [32.8001, 32.8003, 32.8001, 32.8, 32.8, 32.8], "samples": [1, 3, 1, 1, 1, 1],
                        "updated": [1500000000, 1780000000, 1500000000, 1500000000, 1780000000, 1780000000],
                        "source": ["MLS", "OpenCelliD", "MLS", "MLS", "OpenCelliD", "MLS"]})
    g = cell_groups(reg)
    assert len(g) == 4 and "LTE" not in set(g["radio"])                          # 2 Turkcell GSM cells -> 1 point
    tg = g[(g["radio"] == "GSM") & (g["operator"] == "Turkcell")].iloc[0]
    assert tg["n_cells"] == 2 and tg["source"] == "MLS + OpenCelliD" and abs(tg["lat"] - 39.90025) < 1e-6
    g.to_parquet(tmp_path / "cell_groups.parquet")
    data.cell_groups = webdata.load_cell_groups(tmp_path)
    j = client.get("/api/points?layer=gsm").json()
    assert j["count"] == 2 and {x["year"] for x in j["items"]} == {2017, 2026}
    assert client.get("/api/points?layer=nr").json()["count"] == 1
    data.cache.clear()
    assert client.get("/api/summary").json()["cell_groups"]["gsm"] == {"n": 2, "cells": 3, "share_before_2021": 0.5}

    data.districts = [{"key": "ankara/cankaya", "name": "Çankaya", "province": "Ankara", "people": 360,
                       "bbox": [32.8, 39.9, 32.9, 40.0]}]
    data.search_index = build_index(data.fine, webdata.summary(data)["provinces"], data.districts, None)
    r = client.get("/api/search?q=cankaya").json()["items"]
    assert r[0]["type"] == "district" and r[0]["key"] == "ankara/cankaya"
    assert client.get("/api/search?q=").json()["items"] == []
    d = client.get("/api/district/ankara/cankaya").json()
    assert d["people"] == 360 and d["outline"] is None                           # no area cells in the toy data
    assert client.get("/api/district/ankara/none").status_code == 404
    assert client.get("/api/province/Ankara").json()["name"] == "Ankara"
    assert client.get("/api/province/Atlantis").status_code == 404
