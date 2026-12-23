"""Zone report. All hexes, people and reasons here are synthetic, NOT real results."""
import h3
import numpy as np
import pandas as pd

from gapmap import webdata, zone_report
from gapmap.report import render_html

CENTRE = h3.latlng_to_cell(39.93, 32.85, 8)


def _data():
    cells = sorted(h3.grid_disk(CENTRE, 2))                       # 19 res-8 hexes around Ankara
    n = len(cells)
    rng = np.random.default_rng(1)
    # object dtype: a numpy '<U10' array would silently cut "underserved" to "underserve"
    status = np.where(np.arange(n) % 4 == 0, "served", "unmeasured").astype(object)
    status[1] = "underserved"
    pred = pd.DataFrame({"h3": cells, "population": rng.integers(1, 500, n).astype(float), "status": status,
                         "p_underserved": rng.uniform(0, 1, n), "fixed_tests": 0,
                         "fixed_download_kbps": np.nan, "pred_download_kbps": 50000.0})
    pred["risk_band"] = np.where(pred.status == "unmeasured", np.where(pred.p_underserved > 0.7, "high", "low"), "")
    ll = [h3.cell_to_latlng(c) for c in cells]
    feats = pd.DataFrame({"h3": cells, "lat": [p[0] for p in ll], "lon": [p[1] for p in ll], "province": "Ankara",
                          "dist_city_km": rng.uniform(0, 30, n), "dist_major_road_km": rng.uniform(0, 10, n)})
    fine = webdata.build_fine(pred, feats)
    top = fine[fine.status == "unmeasured"].h3.iloc[0]
    reasons = pd.DataFrame({"h3": [top], "reason1": ["Settlement size: …"], "reason1_feature": ["settlement_group"],
                            "reason2": ["Distance to nearest main road: 9.0 km"], "reason2_feature": ["dist_major_road_km"],
                            "reason3": [None], "reason3_feature": [None]}).set_index("h3")
    sites = pd.DataFrame({"h3_r6": [h3.cell_to_parent(CENTRE, 6)], "rank": [1], "province": ["Ankara"],
                          "lat": [39.93], "lon": [32.85], "people_in_zone": [float(pred.population.sum())],
                          "unmeasured_people_in_zone": [0.0], "underserved_hexes_in_zone": [1],
                          "risk_weighted_people": [123.0]})
    later = pd.DataFrame({"tests": [9], "download_kbps": [6000.0]}, index=pd.Index([top], name="h3"))
    return webdata.MapData(fine=fine, reasons=reasons, sites=sites, later=later, later_year=2026,
                           validation={"year": 2026, "bands": {"high": 0.3, "medium": 0.2, "low": 0.1}}), top


def test_report_data_content():
    data, top = _data()
    z = zone_report.report_data(data, 1)
    assert zone_report.report_data(data, 99) is None
    assert z["hexes"] == len(data.fine) and np.isclose(z["people"], data.fine.population.sum())
    assert np.isclose(sum(s["share"] for s in z["status_mix"]), 1.0)
    # top hexes sorted by people × risk, and the settlement group is skipped as "specific reason"
    rwp = [h["rwp"] for h in z["top_hexes"]]
    assert rwp == sorted(rwp, reverse=True) and len(z["top_hexes"]) <= 8
    row = next(h for h in z["top_hexes"] if h["h3"] == top) if any(h["h3"] == top for h in z["top_hexes"]) else None
    if row:
        assert row["reason"] == "Distance to nearest main road: 9.0 km" and row["later"] == {"tests": 9, "mbps": 6.0}
    assert z["reasons"][0]["label"] == "Small settlement / sparse road network"
    assert {c["label"] for c in z["compare"]} == {"Nearest city", "Nearest main road"}
    assert z["svg"].startswith("<svg") and z["svg"].count("<polygon") >= len(data.fine)


def test_template_renders():
    data, _ = _data()
    html = render_html({"z": zone_report.report_data(data, 1), "metrics": {"cv_roc": 0.8, "fwd_roc": 0.69}})
    assert "Expansion zone #1 – Ankara" in html and "ROC-AUC 0.80" in html and "high 30%" in html
    assert "<svg" in html                                           # map not escaped


def test_zone_districts_shares():
    import pandas as pd

    from gapmap.zone_report import zone_districts

    inside = pd.DataFrame({"district": ["A", "A", "B", "C", "D", None], "population": [60, 20, 10, 6, 4, 50]})
    d = zone_districts(inside, top=2)
    assert [n for n, _ in d["names"]] == ["A", "B"] and d["more"] == 2
    assert abs(d["names"][0][1] - 0.8) < 1e-9                      # 80 of the 100 people with a district
    assert zone_districts(inside.drop(columns="district")) is None


def test_pdf_link_and_msys2_pango(monkeypatch, tmp_path):
    from gapmap import report

    data, _ = _data()
    ctx = {"z": zone_report.report_data(data, 1), "metrics": {"cv_roc": 0.8, "fwd_roc": 0.69}}
    assert "Download PDF" not in render_html(ctx)
    assert 'href="/report/zone/1.pdf"' in render_html({**ctx, "pdf_available": True})
    # an explicit WEASYPRINT_DLL_DIRECTORIES wins; otherwise the first MSYS2 folder with Pango is used
    monkeypatch.setattr(report.os, "name", "nt")
    monkeypatch.setenv("WEASYPRINT_DLL_DIRECTORIES", "X:/mine")
    assert report.use_msys2_pango() == "X:/mine"
    monkeypatch.delenv("WEASYPRINT_DLL_DIRECTORIES")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "libpango-1.0-0.dll").write_bytes(b"")
    monkeypatch.setattr(report, "PANGO_DIRS", [str(tmp_path / "a"), str(tmp_path / "b")])
    assert report.use_msys2_pango() == str(tmp_path / "b")
    assert report.os.environ["WEASYPRINT_DLL_DIRECTORIES"] == str(tmp_path / "b")
