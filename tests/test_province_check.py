import numpy as np
import pandas as pd
import pytest

from gapmap.province_check import correlations, province_table


def _hexes():
    return pd.DataFrame({
        "h3": list("abcde"),
        "province": ["Ankara", "Ankara", "İçel", "İçel", "İçel"],
        "population": [100.0, 300.0, 200.0, 50.0, 50.0],
        "fixed_tests": [10, 30, 5, 2, np.nan],
        "fixed_download_kbps": [20000.0, 40000.0, 5000.0, 8000.0, np.nan],
        "status": ["served", "served", "underserved", "unmeasured", "unmeasured"],
        "p_underserved": [np.nan, np.nan, np.nan, 0.8, 0.2],
        "risk_band": [None, None, None, "high", "low"],
    })


def _btk():
    return pd.DataFrame({"province": ["ANKARA", "İÇEL"], "fixed_broadband": [80, 30], "fiber": [40, 6]})


def test_province_table_aggregates_and_matches_names():
    t = province_table(_hexes(), _btk()).set_index("province")
    ank, mer = t.loc["Ankara"], t.loc["İçel"]
    assert ank["population"] == 400 and ank["ookla_tests"] == 40
    assert ank["tests_per_100_people"] == pytest.approx(10)
    assert ank["ookla_speed_mbps"] == pytest.approx((10 * 20 + 30 * 40) / 40)   # test-weighted
    assert ank["fixed_bb_per100"] == pytest.approx(20) and ank["fiber_share"] == pytest.approx(0.5)
    assert ank["risk_share"] == 0 and ank["measured_share"] == 1
    # İçel (= Mersin in BTK): 200 measured slow, 50 × 0.8 + 50 × 0.2 risk from unmeasured hexes
    assert mer["risk_share"] == pytest.approx((200 + 40 + 10) / 300)
    assert mer["slow_share_measured"] == pytest.approx(1.0)
    assert mer["high_band_share"] == pytest.approx(50 / 300)
    assert mer["tests_per_1000_subs"] == pytest.approx(1000 * 7 / 30)
    assert "tuik_population" not in t


def test_province_table_with_tuik_and_missing_province():
    tuik = pd.DataFrame({"province": ["Ankara", "Mersin"], "population": [500, 300]})
    t = province_table(_hexes(), _btk(), tuik).set_index("province")
    assert t.loc["Ankara", "worldpop_over_tuik"] == pytest.approx(0.8)
    with pytest.raises(ValueError, match="BTK"):
        province_table(_hexes(), _btk().iloc[:1])
    with pytest.raises(ValueError, match="TÜİK"):
        province_table(_hexes(), _btk(), tuik.iloc[:1])


def test_correlations_skip_missing_columns():
    t = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 9]})
    c = correlations(t, [("a", "b", "independent", "x"), ("a", "zzz", "circular", "y")])
    assert len(c) == 1 and c.loc[0, "spearman"] == pytest.approx(1.0) and c.loc[0, "n"] == 4
