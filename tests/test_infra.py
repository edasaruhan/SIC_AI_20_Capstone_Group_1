"""Cell registry and OSM infrastructure. All rows here are synthetic, NOT real MLS / OSM data."""
import gzip

import h3
import numpy as np
import pandas as pd

from gapmap.osm_infra import infra2_features, line_category, point_category
from gapmap.towers import lte_sites, merge_sources, read_mls

HEADER = "radio,mcc,net,area,cell,unit,lon,lat,range,samples,changeable,created,updated,averageSignal\n"
OPS = {1: "Turkcell", 2: "Vodafone", 3: "Türk Telekom"}


def test_read_mls_keeps_turkey_mcc_and_operators(tmp_path):
    rows = [
        "LTE,286,1,100,25600,,32.85,39.93,500,10,1,1500000000,1700000000,",   # kept
        "GSM,286,3,200,1234,,29.0,41.0,0,1,1,1500000000,1600000000,",         # kept
        "LTE,286,9,100,1,,32.85,39.93,0,1,1,1,1,",                            # unknown operator
        "LTE,202,1,100,1,,23.8,37.9,0,1,1,1,1,",                              # Greece
        "LTE,286,2,100,1,,10.0,50.0,0,1,1,1,1,",                              # outside bbox
        "NR,286,2,100,1,,33.0,39.0,0,1,1,1,1,",                               # radio not wanted
        "LTE,286,2,bad,1,,33.0,39.0,0,1,1,1,1,",                              # broken row
    ]
    p = tmp_path / "mls.csv.gz"
    p.write_bytes(gzip.compress((HEADER + "\n".join(rows) + "\n").encode()))
    d = read_mls(p, 286, OPS, ["GSM", "UMTS", "LTE"], [25.5, 35.7, 45.0, 42.2])
    assert list(d["operator"]) == ["Turkcell", "Türk Telekom"]
    assert d["updated"].tolist() == [1700000000, 1600000000] and (d["source"] == "MLS").all()


def _cells(**kw):
    base = dict(radio="LTE", operator="Turkcell", area=1, cell=256 * 7, lon=32.0, lat=39.0, range=0,
                samples=1, created=0, updated=0, source="MLS")
    base.update(kw)
    return base


def test_merge_sources_newest_wins():
    mls = pd.DataFrame([_cells(updated=100, lon=32.0)])
    oc = pd.DataFrame([_cells(updated=200, lon=32.5, source="OpenCelliD"), _cells(cell=999, radio="gsm")])
    m = merge_sources(mls, oc)
    assert len(m) == 2
    assert m.loc[m["cell"] == 256 * 7, "source"].item() == "OpenCelliD"
    assert set(m["radio"]) == {"LTE", "GSM"}


def test_lte_sites_group_by_enodeb_with_spread():
    reg = pd.DataFrame([
        _cells(cell=256 * 7 + 1, lat=39.0, lon=32.0, samples=3),
        _cells(cell=256 * 7 + 2, lat=39.0, lon=32.01, samples=1),     # same eNodeB, ~0.86 km east
        _cells(cell=256 * 8 + 1, lat=40.0, lon=33.0),                 # another eNodeB
        _cells(cell=256 * 7 + 1, operator="Vodafone"),                # same id, other operator
        _cells(cell=55, radio="GSM"),                                 # not LTE
    ])
    s = lte_sites(reg).set_index(["operator", "enb"])
    assert len(s) == 3
    site = s.loc[("Turkcell", 7)]
    assert site["n_cells"] == 2 and np.isclose(site["lon"], 32.0025)   # weighted 3:1
    assert 0.6 < site["spread_km"] < 0.7                               # far cell is 0.0075° from the site


def test_osm_infra_categories():
    assert point_category({"power": "substation"}) == "substation"
    assert point_category({"man_made": "mast", "tower:type": "communication"}) == "comm_mast"
    assert point_category({"man_made": "mast"}) is None                  # untagged mast: unknown use
    assert point_category({"amenity": "townhall"}) == "townhall"
    assert point_category({"office": "government"}) == "government"
    assert line_category({"power": "minor_line"}) == "power_line"
    assert line_category({"railway": "abandoned"}) is None
    assert line_category({"highway": "motorway_link"}) == "motorway"
    assert line_category({"highway": "primary"}) is None


def test_infra2_features_distances_and_counts():
    lat, lon = 39.0, 32.0
    c = h3.latlng_to_cell(lat, lon, 8)
    grid = pd.DataFrame({"h3": [c], "lat": [lat], "lon": [lon]})
    line = pd.DataFrame({"lat": [lat], "lon": [lon + 0.1]})               # ~8.6 km east
    pts = pd.DataFrame({"cat": ["townhall", "comm_mast", "substation"], "name": ["", "", ""],
                        "lat": [lat, lat, lat + 0.1], "lon": [lon, lon, lon]})
    f = infra2_features(grid, {"points": pts, "power_line": line, "railway": line,
                               "motorway": pd.DataFrame({"lat": [], "lon": []})}, 8).iloc[0]
    assert 8.4 < f["dist_power_line_km"] < 8.8 and np.isnan(f["dist_motorway_km"])
    assert 11.0 < f["dist_substation_km"] < 11.3
    assert f["n_public"] == 1 and f["dist_townhall_km"] < 0.01 and f["n_comm_mast_k1"] == 1
