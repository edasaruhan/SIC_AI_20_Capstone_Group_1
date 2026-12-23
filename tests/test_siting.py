import h3
import pandas as pd

from gapmap.siting import greedy_max_coverage


def test_greedy_picks_the_dense_cluster_first():
    centre = h3.latlng_to_cell(39.78, 30.52, 6)
    far = h3.latlng_to_cell(37.0, 40.0, 6)
    cluster = list(h3.grid_disk(centre, 1))
    demand = pd.Series({**{c: 10.0 for c in cluster}, far: 15.0})
    res = greedy_max_coverage(demand, n_sites=2, k=1)
    assert res.loc[0, "h3"] == centre and res.loc[0, "gain"] == 70.0   # 7 hexes × 10
    assert res.loc[1, "h3"] == far
    assert res["cumulative"].iloc[-1] == 85.0


def test_stops_when_nothing_left():
    c = h3.latlng_to_cell(39.78, 30.52, 6)
    res = greedy_max_coverage(pd.Series({c: 1.0}), n_sites=5, k=1)
    assert len(res) == 1
