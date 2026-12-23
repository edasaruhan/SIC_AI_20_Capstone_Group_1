import h3
import numpy as np
import pandas as pd
import pytest

from gapmap.signals import NeighbourIndex, own_sparse, prior_years

C = h3.latlng_to_cell(39.9, 32.85, 8)


def _q(rows):
    """rows: list of (h3, kbps, tests) -> one quarter table."""
    d = pd.DataFrame(rows, columns=["h3", "download_kbps", "tests"])
    return d.assign(upload_kbps=1.0, latency_ms=10.0, devices=1, n_tiles=1)


def test_own_sparse_leave_one_quarter_out():
    a, b, c = "a", "b", "c"
    quarters = [
        _q([(a, 2000, 2), (b, 50000, 3), (c, 9000, 1)]),   # a: sparse quarter for a training hex
        _q([(a, 20000, 4), (b, 40000, 1)]),
        _q([(a, 30000, 4)]),
        _q([]),
    ]
    o = own_sparse(quarters, min_tests=5, seed=0).set_index("h3")
    # c: 1 test in the year -> unmeasured, own = annual
    assert o.loc[c, "own_tests"] == 1 and o.loc[c, "own_kbps"] == 9000
    # b: 4 tests in the year -> unmeasured too
    assert o.loc[b, "own_tests"] == 4
    # a: 10 tests; only Q1 (2 tests) leaves >= 5 in the other quarters (Q2 and Q3 have 4 but
    # leaving them out leaves 6 -> also allowed). Whatever is chosen, label excludes it.
    own_t = o.loc[a, "own_tests"]
    assert own_t in (2, 4)
    assert o.loc[a, "label_tests"] == 10 - own_t
    if own_t == 2:
        assert o.loc[a, "own_kbps"] == 2000
        assert o.loc[a, "label_kbps"] == pytest.approx((20000 * 4 + 30000 * 4) / 8)


def test_own_sparse_no_candidate_keeps_annual_label():
    quarters = [_q([("a", 10000, 6)]), _q([("a", 20000, 4)])]
    o = own_sparse(quarters, min_tests=5).set_index("h3")
    # leaving out the 4-test quarter leaves 6 -> allowed; the 6-test quarter is not sparse
    assert o.loc["a", "own_tests"] == 4 and o.loc["a", "label_tests"] == 6
    quarters = [_q([("a", 10000, 3)]), _q([("a", 20000, 3)])]
    o = own_sparse(quarters, min_tests=5).set_index("h3")
    # leaving out either quarter leaves only 3 -> no simulated observation
    assert np.isnan(o.loc["a", "own_tests"]) and o.loc["a", "label_tests"] == 6


def test_neighbour_index_excludes_self_and_held_out():
    ring1 = sorted(h3.grid_ring(C, 1))
    n1, n2 = ring1[0], ring1[1]
    far = h3.grid_ring(C, 4)[0]
    src = pd.DataFrame({"h3": [C, n1, n2, far], "download_kbps": [1e6, 5000, 50000, 5000],
                        "tests": [10, 1, 3, 2]})
    idx = NeighbourIndex(src, [C, n1], ks=(2,))
    f = idx.features()
    # C sees n1 and n2 (self excluded, far is 4 rings away)
    assert f.loc[C, "nb2_log_tests"] == pytest.approx(np.log1p(4))
    assert f.loc[C, "nb2_slow_share"] == pytest.approx(1 / 4)
    exp = (1 * np.log1p(5000) + 3 * np.log1p(50000)) / 4
    assert f.loc[C, "nb2_log_kbps"] == pytest.approx(exp)
    # held-out n2 removed from the sources
    g = idx.features(exclude=[n2])
    assert g.loc[C, "nb2_log_kbps"] == pytest.approx(np.log1p(5000))
    assert g.loc[C, "nb2_slow_share"] == pytest.approx(1.0)
    # nothing left -> NaN speed, 0 tests
    h = idx.features(exclude=[n1, n2])
    assert np.isnan(h.loc[C, "nb2_log_kbps"]) and h.loc[C, "nb2_log_tests"] == 0


def test_prior_years_test_weighted():
    p = prior_years([_q([("a", 1000, 1)]), _q([("a", 4000, 3), ("b", 9, 2)])]).set_index("h3")
    assert p.loc["a", "prior_tests"] == 4
    assert p.loc["a", "prior_log_kbps"] == pytest.approx(np.log1p((1000 + 12000) / 4))


def test_add_signal_features_and_training_label():
    from gapmap.model import training_label
    from gapmap.signals import add_signal_features
    table = pd.DataFrame({"h3": ["a", "b", "c"], "fixed_tests": [10, 2, np.nan],
                          "fixed_download_kbps": [30000.0, 4000.0, np.nan]})
    quarters = [_q([("a", 2000, 2), ("b", 4000, 2)]), _q([("a", 35000, 8)])]
    prior = [_q([("c", 8000, 4)])]
    t = add_signal_features(table, quarters, prior, min_tests=5).set_index("h3")
    assert t.loc["a", "own_tests"] == 2 and t.loc["a", "label_tests"] == 8
    assert t.loc["b", "own_log_kbps"] == pytest.approx(np.log1p(4000))
    assert np.isnan(t.loc["c", "own_tests"]) and t.loc["c", "prior_tests"] == 4
    kbps, tests = training_label(t.loc[["a"]].reset_index(), "fixed")
    assert kbps.iloc[0] == 35000 and tests.iloc[0] == 8           # label excludes the own quarter
    kbps, _ = training_label(table, "fixed")                         # no label columns -> annual
    assert kbps.iloc[0] == 30000
    # without quarterly files: own_* only for sparse hexes, label = annual
    t2 = add_signal_features(table, [], [], min_tests=5).set_index("h3")
    assert np.isnan(t2.loc["a", "own_tests"]) and t2.loc["a", "label_kbps"] == 30000
    assert t2.loc["b", "own_tests"] == 2 and np.isnan(t2.loc["a", "prior_tests"])


def test_measurement_reasons_only_when_tests_exist():
    from gapmap.reasons import top_reasons
    X = pd.DataFrame({"own_log_kbps": [np.log1p(5400), np.nan], "own_tests": [3, np.nan],
                      "prior_log_kbps": [np.nan, np.log1p(7000)], "prior_tests": [np.nan, 53],
                      "dist_city_km": [40.0, 12.0]})
    contrib = pd.DataFrame({"own_log_kbps": [0.5, 0.9], "own_tests": [0.1, 0.2],
                            "prior_log_kbps": [0.8, 0.4], "prior_tests": [0.1, 0.0],
                            "dist_city_km": [0.3, 0.1], "bias": [-2.0, -2.0]})
    r = top_reasons(X, contrib, k=3)
    # row 0: no earlier tests -> prior_group is never a reason, even with the largest SHAP
    assert r.loc[0, "reason1_feature"] == "own_group"
    assert r.loc[0, "reason1"] == "Few speed tests here in 2025: 3 tests, mean 5.4 Mb/s"
    assert "prior_group" not in set(r.loc[0, ["reason1_feature", "reason2_feature", "reason3_feature"]])
    # row 1: no own tests -> own_group skipped; earlier measurement is reason 1
    assert r.loc[1, "reason1"] == "Earlier measurement (2023–24): mean 7.0 Mb/s from 53 tests"
    assert r.loc[1, "reason2_feature"] == "dist_city_km" and r.loc[1, "reason3_feature"] is None


def test_sparse_prior_for_training_rows_and_neighbours():
    from gapmap.signals import add_signal_features, sparse_prior
    n1 = h3.grid_ring(C, 1)[0]                                   # direct neighbour of C
    far = h3.latlng_to_cell(36.9, 30.7, 8)                       # Antalya, far away
    table = pd.DataFrame({"h3": [C, n1, far], "fixed_tests": [20, 3, 0],
                          "fixed_download_kbps": [50000.0, 5000.0, np.nan]})
    prior_q = [_q([(C, 20000, 30), (n1, 8000, 2)]), _q([(C, 40000, 50)])]
    prior_annual = [_q([(C, 32500, 80), (n1, 8000, 2)])]
    # one random quarter per training hex: either 30 or 50 tests, never the 80 of both quarters
    sp = sparse_prior(prior_q, [C], seed=0).set_index("h3")
    assert sp.loc[C, "prior_tests"] in (30, 50)
    t = add_signal_features(table, [], prior_annual, min_tests=5, prior_quarters=prior_q,
                            neighbour_rings=(2,)).set_index("h3")
    assert t.loc[C, "prior_tests"] in (30, 50)                   # training row: sparse prior
    assert t.loc[n1, "prior_tests"] == 2                         # blind spot: all its prior tests
    # neighbours: C sees n1 (3 tests, 5 Mb/s, slow), n1 sees C (20 tests, fast); far sees nobody
    assert t.loc[C, "nb2_slow_share"] == 1.0 and t.loc[C, "nb2_log_kbps"] == pytest.approx(np.log1p(5000))
    assert t.loc[n1, "nb2_slow_share"] == 0.0
    assert np.isnan(t.loc[far, "nb2_log_kbps"]) and t.loc[far, "nb2_log_tests"] == 0


def test_calibration_line_and_level():
    from gapmap.forward import apply_calibration, fit_calibration, national_level
    # synthetic: next year = level + 0.2 + 0.9 * (pred - level), exactly
    level = 10.0
    pred = np.array([9.0, 10.0, 11.0, 12.0])
    y = level + 0.2 + 0.9 * (pred - level)
    cal = fit_calibration(pred, y, level)
    assert cal["a"] == pytest.approx(0.2) and cal["b"] == pytest.approx(0.9)
    assert apply_calibration(pred, level, cal) == pytest.approx(y)
    assert apply_calibration(pred, level, None) == pytest.approx(pred)
    assert national_level([1000, 9999, 3000, 5000], [5, 1, 10, 7], 5) == pytest.approx(np.log1p(3000))


def test_neighbour_reason_sentence():
    from gapmap.reasons import GROUP_SENTENCES
    row = pd.Series({"nb2_log_tests": 0.0, "nb2_log_kbps": np.nan, "nb2_slow_share": np.nan,
                     "nb5_log_tests": np.log1p(40), "nb5_log_kbps": np.log1p(8000), "nb5_slow_share": 0.25})
    s = GROUP_SENTENCES["neighbour_group"](row)
    assert "~4 km" in s and "8.0 Mb/s" in s and "25% of 40 tests" in s
    empty = row.copy(); empty["nb5_log_tests"] = 0.0
    assert GROUP_SENTENCES["neighbour_group"](empty).startswith("No measured hex")


def test_neighbour_means_weighted_and_self_excluded():
    from gapmap.signals import neighbour_means
    n1, n2 = h3.grid_ring(C, 1)[:2]
    src = pd.DataFrame({"h3": [C, n1, n2], "tests": [100, 1, 3], "v": [99.0, 2.0, 6.0]})
    out = neighbour_means(src, [C, n1], 1, {"m": "v"})
    assert out.loc[C, "m"] == pytest.approx((1 * 2 + 3 * 6) / 4)      # C itself (v=99) excluded
    assert out.loc[n1, "m"] != 2.0                                      # n1 sees C (and n2 if adjacent)


def test_own_sparse_carries_upload_and_latency_of_the_same_tests():
    q1 = _q([("a", 2000, 2), ("b", 4000, 3)]).assign(upload_kbps=[500.0, 700.0], latency_ms=[60.0, 30.0])
    q2 = _q([("a", 35000, 8)]).assign(upload_kbps=[9000.0], latency_ms=[8.0])
    o = own_sparse([q1, q2], min_tests=5, seed=0).set_index("h3")
    assert o.loc["a", "own_tests"] == 2 and o.loc["a", "own_upload_kbps"] == 500 and o.loc["a", "own_latency_ms"] == 60
    assert o.loc["b", "own_upload_kbps"] == 700                         # unmeasured hex: annual values
