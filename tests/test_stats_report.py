"""Stats reports of the inspector card (hexagon, province / district) and Street View points.
All hexes, people and places here are synthetic, NOT real results."""
import h3
import numpy as np
import pandas as pd
from starlette.routing import Match

from app.backend.main import app
from gapmap import stats_report, webdata
from gapmap.report import render_html

CENTRE = h3.latlng_to_cell(37.58, 43.74, 8)          # near Hakkari


def _data():
    cells = sorted(h3.grid_disk(CENTRE, 2))                       # 19 res-8 hexes
    n = len(cells)
    rng = np.random.default_rng(2)
    status = np.where(np.arange(n) % 4 == 0, "served", "unmeasured").astype(object)
    status[1] = "underserved"
    pop = rng.integers(20, 500, n).astype(float)
    pop[3] = 5000.0                                               # the most populous hex
    pred = pd.DataFrame({"h3": cells, "population": pop, "status": status, "p_underserved": rng.uniform(0, 1, n),
                         "fixed_tests": 0, "fixed_download_kbps": np.nan, "pred_download_kbps": 50000.0})
    pred["risk_band"] = np.where(pred.status == "unmeasured", np.where(pred.p_underserved > 0.7, "high", "low"), "")
    ll = [h3.cell_to_latlng(c) for c in cells]
    feats = pd.DataFrame({"h3": cells, "lat": [p[0] for p in ll], "lon": [p[1] for p in ll],
                          "province": "Hakkari",                  # ADM1 spelling; BTK / summary say "Hakkâri"
                          "dist_city_km": rng.uniform(0, 30, n), "dist_turkcell_km": rng.uniform(0, 30, n)})
    districts = pd.DataFrame({"h3": cells, "district": np.where(np.arange(n) < 10, "Merkez", "Yüksekova"),
                              "district_key": np.where(np.arange(n) < 10, "hakkari/merkez", "hakkari/yuksekova")})
    fine = webdata.build_fine(pred, feats, districts=districts)
    around = pd.DataFrame({"place_name": ["Bayköy", "Uzakköy"], "place_type": ["village", "village"],
                           "dist_place_km": [1.2, 7.5]}, index=pd.Index([cells[3], cells[4]], name="h3"))
    sites = pd.DataFrame({"h3_r6": [h3.cell_to_parent(CENTRE, 6)], "rank": [1], "province": ["Hakkâri"],
                          "lat": [37.58], "lon": [43.74], "people_in_zone": [float(pop.sum())],
                          "unmeasured_people_in_zone": [0.0], "underserved_hexes_in_zone": [1],
                          "risk_weighted_people": [123.0]})
    top = fine[fine.status == "unmeasured"].h3.iloc[0]
    later = pd.DataFrame({"tests": [9], "download_kbps": [6000.0]}, index=pd.Index([top], name="h3"))
    return webdata.MapData(fine=fine, sites=sites, later=later, later_year=2026, around=around,
                           validation={"year": 2026, "bands": {"high": 0.3, "medium": 0.2, "low": 0.1}}), cells


def test_look_point_is_the_most_populous_hex_named_after_a_near_place():
    data, cells = _data()
    p = stats_report.look_point(data, data.fine)
    assert p["h3"] == cells[3] and p["name"] == "Bayköy"
    assert np.isclose(p["lat"], h3.cell_to_latlng(cells[3])[0], atol=1e-5)
    # a place farther than LOOK_PLACE_KM is not used as the name
    other = data.fine[data.fine.h3 == cells[4]]
    assert stats_report.look_point(data, other)["name"] is None
    assert stats_report.look_point(data, data.fine.iloc[:0]) is None
    assert stats_report.zone_look_points(data)[1]["h3"] == cells[3]


def test_area_rows_match_province_spellings_and_districts():
    data, _ = _data()
    assert len(stats_report.area_rows(data, "province", "Hakkâri")) == len(data.fine)
    assert len(stats_report.area_rows(data, "province", "Van")) == 0
    assert len(stats_report.area_rows(data, "district", "hakkari/merkez")) == 10
    assert stats_report.area_report_data(data, "district", "nowhere/none") is None


def test_area_report_content_and_template():
    data, _ = _data()
    r = stats_report.area_report_data(data, "province", "Hakkâri")
    f = data.fine
    assert np.isclose(r["people"], f.population.sum()) and r["hexes"] == len(f)
    assert np.isclose(sum(s["share"] for s in r["status_mix"]), 1.0)
    assert np.isclose(r["risk_share"], (f.population * f.risk).sum() / f.population.sum())
    assert [z["rank"] for z in r["zones"]] == [1] and np.isclose(r["zones"][0]["share"], 1.0)
    assert {d["name"] for d in r["districts"]} == {"Merkez", "Yüksekova"}
    rwp = [h["people"] * h["score"] for h in r["top_hexes"]]
    assert rwp == sorted(rwp, reverse=True) and len(r["top_hexes"]) <= 5
    assert r["svg"].startswith("<svg") and ">1</text>" in r["svg"]          # zone number on the map
    html = render_html({"r": r, "pdf_available": False, "pdf_url": ""}, "area_report.html")
    assert "Province summary" in html and "Hakkari" in html and "Save as PDF" in html
    d = stats_report.area_report_data(data, "district", "hakkari/yuksekova")
    assert d["name"] == "Yüksekova" and not d["districts"]
    assert "District summary" in render_html({"r": d, "pdf_available": True, "pdf_url": "/x.pdf"}, "area_report.html")


def test_hex_report_content_and_template():
    data, cells = _data()
    assert stats_report.hex_report_data(data, "8828308281fffff") is None          # not inhabited here
    r = stats_report.hex_report_data(data, cells[3])
    assert r["d"]["h3"] == cells[3]
    assert not any(c["feature"] in stats_report.HEX_REPORT_SKIP for c in r["d"]["context"])
    assert r["svg"].count("<polygon") >= len(cells) - 1
    html = render_html({"r": r, "pdf_available": True}, "hex_report.html")
    assert "Hexagon fact sheet" in html and cells[3] in html and "Nearest Turkcell" not in html


def test_report_routes_send_pdf_paths_to_the_pdf_handlers():
    def handler(path):
        scope = {"type": "http", "path": path, "method": "GET", "root_path": ""}
        return next(r.endpoint.__name__ for r in app.routes if r.matches(scope)[0] == Match.FULL)
    assert handler("/report/hex/882c1554bbfffff.pdf") == "hex_report_pdf"
    assert handler("/report/hex/882c1554bbfffff") == "hex_report_html"
    assert handler("/report/district/sanliurfa/siverek.pdf") == "district_report_pdf"
    assert handler("/report/district/sanliurfa/siverek") == "district_report_html"
    assert handler("/report/province/Şanlıurfa.pdf") == "province_report_pdf"
    assert handler("/report/zone/3.pdf") == "zone_report_pdf"
