"""Coverage scenario on a synthetic DEM (flat land at 100 m with a 700 m ridge), NOT real data."""
import math

import h3
import numpy as np
import pandas as pd
import pytest

from gapmap import rf

PLACES = {"town": 2000, "city": 20000}
RF = {"rx_height_m": 1.5, "margin_db": 8, "radius_km": 15, "tiers_dbm": {"good": -95, "fair": -105, "weak": -115},
      "backhaul": {"max_km": 25, "freq_ghz": 7, "clearance": 0.6, "fibre_km": 1.2},
      "upgrade": {"max_km": 10, "target_max_km": 6, "share_of_new": 0.88}}
LTE800 = {"label": "4G macro, 800 MHz", "freq_mhz": 800, "bandwidth_mhz": 10, "eirp_dbm": 61, "mast_m": 30}
SITE = (39.5, 32.3)
RIDGE_LON = 32.36


@pytest.fixture
def dem(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    n = 1200
    a = np.full((n, n), 100.0, np.float32)
    lon = 32 + (np.arange(n) + 0.5) / n
    a[:, (lon > RIDGE_LON) & (lon < RIDGE_LON + 0.01)] = 700.0          # ~0.85 km wide wall
    with rasterio.open(tmp_path / "Copernicus_DSM_COG_30_N39_00_E032_00_DEM.tif", "w", driver="GTiff",
                       height=n, width=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(32.0, 40.0, 1 / n, 1 / n)) as w:
        w.write(a, 1)
    return rf.Dem(tmp_path)


def _fine():
    cells = list(h3.grid_disk(h3.latlng_to_cell(*SITE, 8), 15))
    ll = np.array([h3.cell_to_latlng(c) for c in cells])
    return pd.DataFrame({"h3": cells, "lat": ll[:, 0], "lon": ll[:, 1], "population": 100.0,
                         "category": "high", "risk": 0.5})


def test_hata_and_knife_edge_formulas():
    # 800 MHz, 30 m mast, 1.5 m phone, 5 km: urban 149.7 dB; open area 28 dB less
    u = rf.hata_loss_db(5.0, 800, 30.0, 1.5, "urban")
    o = rf.hata_loss_db(5.0, 800, 30.0, 1.5, "open")
    s = rf.hata_loss_db(5.0, 800, 30.0, 1.5, "suburban")
    assert abs(float(u) - 149.7) < 0.2 and abs(float(u - o) - 28.0) < 0.1 and o < s < u
    assert rf.hata_loss_db(10.0, 800, 30.0, 1.5, "open") > o                 # farther = more loss
    assert rf.hata_loss_db(5.0, 1800, 30.0, 1.5, "open") > o                 # COST-231 branch, higher f
    assert abs(float(rf.knife_edge_db(0.0)) - 6.0) < 0.1                     # grazing edge ~6 dB
    assert float(rf.knife_edge_db(-1.0)) == 0.0 and rf.knife_edge_db(2.0) > rf.knife_edge_db(1.0)


def test_dem_and_ridge_shadow(dem):
    assert dem.available and np.isnan(dem.sample(np.array([45.0]), np.array([10.0]))[0])
    assert dem.sample(np.array([39.5, 39.5]), np.array([32.3, RIDGE_LON + 0.005])).tolist() == [100.0, 700.0]
    cov = rf.coverage(_fine(), dem, *SITE, LTE800, RF, PLACES)
    front = cov[cov["lon"] < RIDGE_LON - 0.01]
    behind = cov[cov["lon"] > RIDGE_LON + 0.02]
    assert front["los_clear"].all() and not behind["los_clear"].any()
    # flat ground still cuts into the Fresnel zone of long low paths: a few dB, less than grazing (6 dB)
    assert behind["diffraction_db"].min() > 10 and front["diffraction_db"].max() < 6
    # same distance, either side of the ridge: the shadowed hex is much weaker
    d = cov["dist_km"].to_numpy()
    f = front.iloc[np.argmin(np.abs(front["dist_km"] - 7))]
    b = behind.iloc[np.argmin(np.abs(behind["dist_km"] - 7))]
    assert abs(f["dist_km"] - b["dist_km"]) < 1 and f["rsrp_dbm"] - b["rsrp_dbm"] > 15
    assert set(cov["tier"]) <= set(rf.TIERS) and d.max() <= RF["radius_km"]
    s = rf.summarise(cov)
    assert s["usable"]["hexes"] == s["good"]["hexes"] + s["fair"]["hexes"]
    assert math.isclose(sum(s[t]["people"] for t in rf.TIERS), cov["population"].sum())


def test_scenario_upgrade_rule_and_backhaul(dem):
    fine = _fine()
    lte = pd.DataFrame({"operator": ["A", "B"], "lat": [SITE[0], SITE[0]], "lon": [SITE[1] + 0.003, RIDGE_LON + 0.04],
                        "spread_km": [0.2, 0.2], "year": [2023, 2019]})
    masts = rf.backhaul_candidates(lte, pd.DataFrame({"cat": ["telecom"], "name": ["X"], "lat": [SITE[0] + 0.005],
                                                      "lon": [SITE[1]]}))
    s = rf.scenario(fine, dem, *SITE, LTE800, RF, PLACES, lte=lte, masts=masts)
    a, b = s["upgrades"]
    assert a["operator"] == "A" and a["reaches_target"] and a["share_of_new"] > 0.88
    assert b["operator"] == "B" and not b["reaches_target"]                     # behind the ridge
    assert s["recommendation"]["action"] == "upgrade" and s["recommendation"]["site"]["operator"] == "A"
    assert s["backhaul"]["type"] == "fibre"                                      # exchange 0.56 km away
    # without the near site: a new site; the only link end lies behind the ridge -> blocked
    s2 = rf.scenario(fine, dem, *SITE, LTE800, RF, PLACES, lte=lte.iloc[[1]],
                     masts=rf.backhaul_candidates(lte.iloc[[1]], None))
    assert s2["recommendation"]["action"] == "new" and s2["backhaul"]["type"] == "blocked"
    assert s2["backhaul"]["best"]["obstruction_m"] > 400
    j = rf.scenario_json(s, LTE800, RF)
    assert j["new"]["hexes"][0].keys() == {"h3", "tier", "rsrp", "los"} and j["assumptions"]["eirp_dbm"] == 61


def test_api_simulate(dem, monkeypatch):
    from fastapi.testclient import TestClient

    from app.backend import main
    from gapmap import webdata

    data = webdata.MapData(fine=_fine(), coarse={})
    monkeypatch.setattr(main, "get_data", lambda: data)
    monkeypatch.setattr(main, "_rf", lambda: (dem, rf.backhaul_candidates(None, None)))
    c = TestClient(main.app)
    j = c.get(f"/api/simulate?lat={SITE[0]}&lon={SITE[1]}").json()
    assert j["recommendation"]["action"] == "new" and j["upgrades"] == [] and j["backhaul"]["type"] == "none"
    assert j["new"]["target_row"]["tier"] == "good" and 700 < len(j["new"]["hexes"]) <= len(data.fine)   # within 15 km
    assert j["assumptions"]["freq_mhz"] == 800 and "lte1800" in j["profiles"]
    assert c.get(f"/api/simulate?lat={SITE[0]}&lon={SITE[1]}&profile=5g").status_code == 400
    assert c.get("/api/simulate?lat=10&lon=10").status_code == 400
    k = c.get(f"/api/coverage?lat={SITE[0]}&lon={SITE[1]}&profile=lte1800").json()
    assert sum(v["hexes"] for t, v in k["summary"].items() if t != "usable") == len(k["hexes"])


def test_tr38901_formulas():
    """Hand-computed values from 3GPP TR 38.901 V17.0.0 Table 7.4.1-1 (fc in GHz, d in m)."""
    hb, hm = 30.0, 1.5
    # UMa NLOS at d3D = 1,000 m, 3.5 GHz: 13.54 + 39.08·3 + 20·log10(3.5) = 141.66 dB (NLOS when the terrain blocks)
    d2 = math.sqrt(1000 ** 2 - (hb - hm) ** 2) / 1000
    assert rf.tr38901_loss_db(np.array([d2]), 3500, hb, hm, np.array(["urban"]), np.array([False]))[0] == pytest.approx(141.66, abs=0.01)
    # RMa LOS at d2D = 10 m (LOS probability 1): free space + building-height terms, h = 5 m
    d3 = math.hypot(10, hb - hm)
    pl1 = (20 * math.log10(40 * math.pi * d3 * 3.5 / 3) + min(0.03 * 5 ** 1.72, 10) * math.log10(d3)
           - min(0.044 * 5 ** 1.72, 14.77) + 0.002 * math.log10(5) * d3)
    assert rf.tr38901_loss_db(np.array([0.01]), 3500, hb, hm, np.array(["open"]), np.array([True]), min_d_m=10)[0] == pytest.approx(pl1, abs=0.01)
    assert np.ptp(rf.tr38901_loss_db(np.array([0.0, 0.2]), 3500, hb, hm, np.array(["open"] * 2), np.array([True] * 2))) == 0
    # loss grows with distance and frequency, blocked terrain = NLOS >= the LOS-weighted value
    d = np.linspace(0.05, 15, 400)
    for env in ("open", "urban"):
        e = np.full(len(d), env)
        clear = rf.tr38901_loss_db(d, 3500, hb, hm, e, np.ones(len(d), bool))
        blocked = rf.tr38901_loss_db(d, 3500, hb, hm, e, np.zeros(len(d), bool))
        assert np.all(np.diff(clear) > -0.5) and np.all(blocked >= clear - 1e-9)
        assert np.all(rf.tr38901_loss_db(d, 3500, hb, hm, e, np.ones(len(d), bool))
                      > rf.tr38901_loss_db(d, 700, hb, hm, e, np.ones(len(d), bool)))


def test_profiles_and_carrier_aggregation(dem):
    profiles = {"lte800": {**LTE800, "resource_blocks": 50, "model": "hata"},
                "lte1800": {**LTE800, "freq_mhz": 1800, "bandwidth_mhz": 20, "resource_blocks": 100},
                "lte_ca": {"label": "4.5G", "carriers": ["lte800", "lte1800"], "note": "n"}}
    ca = rf.resolve_profile(profiles, "lte_ca")
    assert ca["freq_mhz"] == 800 and [c["key"] for c in ca["carriers"]] == ["lte800", "lte1800"] and ca["note"] == "n"
    assert rf.resolve_profile(profiles, "nope") is None
    assert rf.resource_elements(profiles["lte800"]) == 600 and rf.resource_elements(LTE800) == 600
    fine = _fine()
    c800 = rf.coverage(fine, dem, *SITE, profiles["lte800"], RF, PLACES)
    cca = rf.coverage(fine, dem, *SITE, ca, RF, PLACES)
    c1800 = rf.coverage(fine, dem, *SITE, profiles["lte1800"], RF, PLACES)
    assert (cca["tier"] == c800["tier"]).all()                   # coverage = the 800 MHz anchor
    both = c800["tier"].isin(rf.USABLE).to_numpy() & c1800["tier"].isin(rf.USABLE).to_numpy()
    assert (cca["ca"].to_numpy() == both).all() and 0 < both.sum() < cca["tier"].isin(rf.USABLE).sum()
    s = rf.summarise(cca)
    assert s["ca"]["hexes"] == both.sum() and s["ca"]["people"] <= s["usable"]["people"]
    assert "ca" not in rf.summarise(c800)
    a = rf.assumptions(ca, RF)
    assert [x["freq_mhz"] for x in a["carriers"]] == [800, 1800] and a["model"] == "hata"


def test_api_5g_profiles(dem, monkeypatch):
    from fastapi.testclient import TestClient

    from app.backend import main
    from gapmap import webdata

    data = webdata.MapData(fine=_fine(), coarse={})
    monkeypatch.setattr(main, "get_data", lambda: data)
    monkeypatch.setattr(main, "_rf", lambda: (dem, rf.backhaul_candidates(None, None)))
    c = TestClient(main.app)
    n78 = c.get(f"/api/simulate?lat={SITE[0]}&lon={SITE[1]}&profile=nr3500").json()
    n28 = c.get(f"/api/simulate?lat={SITE[0]}&lon={SITE[1]}&profile=nr700").json()
    assert n78["assumptions"]["model"] == "tr38901" and n78["assumptions"]["resource_blocks"] == 273
    assert {"lte800", "lte1800", "lte_ca", "nr700", "nr3500"} <= set(n78["profiles"])
    assert n78["new"]["summary"]["usable"]["hexes"] < n28["new"]["summary"]["usable"]["hexes"]   # 3.5 GHz reaches less
    ca = c.get(f"/api/simulate?lat={SITE[0]}&lon={SITE[1]}&profile=lte_ca").json()
    assert "ca" in ca["new"]["summary"] and ca["assumptions"]["note"]
