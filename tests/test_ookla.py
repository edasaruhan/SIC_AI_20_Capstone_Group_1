import pandas as pd
import pytest

from gapmap.ookla import aggregate_to_h3, ookla_url


def test_url_pattern():
    assert ookla_url("fixed", 2025, 4).endswith(
        "type=fixed/year=2025/quarter=4/2025-10-01_performance_fixed_tiles.parquet")
    with pytest.raises(ValueError):
        ookla_url("satellite", 2025, 1)


def test_test_weighted_mean():
    # two tiles in the same hex: 20 Mb/s with 1 test, 5 Mb/s with 3 tests -> 8.75 Mb/s
    df = pd.DataFrame({"lat": [39.776, 39.7761], "lon": [30.520, 30.5201],
                       "avg_d_kbps": [20000, 5000], "avg_u_kbps": [4000, 1000],
                       "avg_lat_ms": [20, 40], "tests": [1, 3], "devices": [1, 2]})
    out = aggregate_to_h3(df, 7)
    assert len(out) == 1
    assert out.loc[0, "download_kbps"] == pytest.approx(8750)
    assert out.loc[0, "tests"] == 4


def test_combine_periods_is_test_weighted():
    from gapmap.ookla import combine_periods

    q1 = pd.DataFrame({"h3": ["a"], "download_kbps": [20000.0], "upload_kbps": [1.0], "latency_ms": [10.0],
                       "tests": [1], "devices": [1], "n_tiles": [1]})
    q2 = pd.DataFrame({"h3": ["a", "b"], "download_kbps": [5000.0, 7000.0], "upload_kbps": [1.0, 1.0],
                       "latency_ms": [30.0, 5.0], "tests": [3, 2], "devices": [2, 1], "n_tiles": [1, 1]})
    out = combine_periods([q1, q2]).set_index("h3")
    assert out.loc["a", "download_kbps"] == pytest.approx(8750)
    assert out.loc["a", "tests"] == 4 and out.loc["a", "n_periods"] == 2
    assert out.loc["b", "n_periods"] == 1



