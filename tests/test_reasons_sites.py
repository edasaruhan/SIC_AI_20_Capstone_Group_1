import lightgbm as lgb
import numpy as np
import pandas as pd

from gapmap.classify import risk_bands
from gapmap.reasons import contributions, format_value, sentence, top_reasons


def test_format_and_sentence():
    assert format_value("dist_city_km", 48.2) == "48 km"
    assert format_value("dist_town_km", 3.25) == "3.2 km"
    assert format_value("prov_fiber_share", 0.42) == "42%"
    assert sentence("dist_city_km", 48.2) == "Distance to nearest city: 48 km"
    assert format_value("slope_mean_deg", 0.4) == "0.4° (flat)"
    assert format_value("slope_mean_deg", 6.25) == "6.2°"
    assert format_value("slope_mean_deg", 21.0) == "21° (steep)"
    assert format_value("elev_std_m", 108.3) == "108 m"


def test_risk_bands_relative():
    p = pd.Series(np.linspace(0, 1, 100))
    mask = np.ones(100, dtype=bool)
    mask[:10] = False                                   # 90 rows in scope
    b = risk_bands(p, mask)
    assert (b[:10] == "").all()
    assert (b == "high").sum() == 9 and (b == "medium").sum() == 18
    assert b.iloc[-1] == "high" and b.iloc[10] == "low"


def test_top_reasons_point_to_the_driving_feature():
    # Synthetic data only to test the pipeline; NOT real measurements.
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"dist_city_km": rng.uniform(0, 80, 3000), "sites_5km": rng.poisson(5, 3000).astype(float)})
    y = (X.dist_city_km + rng.normal(0, 5, 3000) > 60).astype(int)
    m = lgb.LGBMClassifier(n_estimators=80, num_leaves=15, verbose=-1).fit(X, y)
    far = X[X.dist_city_km > 75].head(20)
    c = contributions(m.booster_, far)
    assert np.allclose(c.sum(axis=1), m.booster_.predict(far, raw_score=True))   # SHAP adds up
    r = top_reasons(far, c, k=2)
    assert (r.reason1_feature == "dist_city_km").all()
    assert r.reason1.str.startswith("Distance to nearest city").all()


def test_population_features_become_one_reason():
    # Hand-made SHAP values, NOT model output: the population group sums to 1.0 + 0.6 - 0.1 = 1.5.
    X = pd.DataFrame({"population": [120.0], "pop_density_km2": [160.0], "population_k1": [354.0],
                      "dist_city_km": [48.2], "dist_vodafone_km": [12.0]})
    c = pd.DataFrame({"population": [0.6], "pop_density_km2": [-0.1], "population_k1": [1.0],
                      "dist_city_km": [0.8], "dist_vodafone_km": [0.3], "bias": [-3.0]})
    r = top_reasons(X, c, k=3).iloc[0]
    assert r.reason1_feature == "settlement_group" and np.isclose(r.reason1_shap, 1.5)
    assert r.reason1 == "Settlement size: 120 people in the hex, 354 with its 6 neighbours"
    assert [r.reason2_feature, r.reason3_feature] == ["dist_city_km", "dist_vodafone_km"]


def test_road_length_joins_the_settlement_reason():
    # Hand-made SHAP values, NOT model output: group = 0.9 (population_k1) + 1.1 (road_km_k1) = 2.0
    X = pd.DataFrame({"population": [80.0], "population_k1": [300.0], "road_km_k1": [9.9], "dist_city_km": [40.0]})
    c = pd.DataFrame({"population": [0.0], "population_k1": [0.9], "road_km_k1": [1.1], "dist_city_km": [0.5],
                      "bias": [-3.0]})
    r = top_reasons(X, c, k=2).iloc[0]
    assert r.reason1_feature == "settlement_group" and np.isclose(r.reason1_shap, 2.0)
    assert r.reason1 == "Settlement size: 80 people in the hex, 300 with its 6 neighbours; 9.9 km of road nearby"
    assert r.reason2_feature == "dist_city_km"


def test_blind_spot_explainer_compares_with_the_background():
    # Synthetic data only to test the pipeline; NOT real measurements.
    from gapmap.reasons import BlindSpotExplainer, typical_values
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"dist_city_km": rng.uniform(0, 80, 3000), "sites_5km": rng.poisson(5, 3000).astype(float)})
    y = (X.dist_city_km + rng.normal(0, 5, 3000) > 60).astype(int)
    b = lgb.LGBMClassifier(n_estimators=60, num_leaves=15, verbose=-1).fit(X, y).booster_
    bg = X.sample(50, random_state=0)
    ex = BlindSpotExplainer(b, bg, typical_values(X))
    far = X[X.dist_city_km > 75].head(5)
    c = ex.contributions(far)
    # interventional SHAP adds up to the score minus the background's mean score
    assert np.allclose(c.sum(axis=1), b.predict(far, raw_score=True), atol=1e-6)
    assert np.isclose(ex.base_value, b.predict(bg, raw_score=True).mean())
    r = top_reasons(far, c, k=1, typical=ex.typical)
    assert (r.reason1_feature == "dist_city_km").all()
    assert r.reason1_ref.isna().all()          # single features: no median next to them (see reasons.reference)


def test_explainer_round_trip(tmp_path):
    from gapmap.reasons import BlindSpotExplainer
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    X.loc[:20, "b"] = np.nan
    b = lgb.LGBMClassifier(n_estimators=20, verbose=-1).fit(X, (X.a > 0).astype(int)).booster_
    ex = BlindSpotExplainer(b, X.head(30), {"a": 0.1})
    ex.save(tmp_path / "bg.json")
    ex2 = BlindSpotExplainer.load(b, tmp_path / "bg.json")
    assert ex2.typical == {"a": 0.1} and ex2.background["b"].isna().sum() == ex.background["b"].isna().sum()
    assert np.allclose(ex.contributions(X.tail(5)), ex2.contributions(X.tail(5)))


def test_lowering_factors_and_references():
    # Hand-made SHAP values, NOT model output.
    X = pd.DataFrame({"population": [120.0], "population_k1": [354.0], "dist_city_km": [48.2],
                      "dist_town_km": [0.9], "own_log_kbps": [np.nan], "own_tests": [0.0]})
    c = pd.DataFrame({"population": [0.2], "population_k1": [0.1], "dist_city_km": [0.8], "dist_town_km": [-0.6],
                      "own_log_kbps": [-0.9], "own_tests": [0.0], "bias": [-2.0]})
    typical = {"population": 26.0, "population_k1": 273.0, "dist_city_km": 14.0, "dist_town_km": 2.6}
    r = top_reasons(X, c, k=2, typical=typical, k_down=2).iloc[0]
    assert r.reason1 == "Distance to nearest city: 48 km" and r.reason1_ref is None
    assert r.reason2_feature == "settlement_group"
    assert r.reason2_ref == "typical unmeasured hex: 26 people, 273 with its neighbours"
    # the own-test group (no tests here) is never a factor, also not a lowering one
    assert r.down1_feature == "dist_town_km" and np.isclose(r.down1_shap, -0.6)
    assert r.down1_ref is None and r.down2_feature is None


def test_neighbour_sentence_follows_the_ring_that_carries_the_shap():
    # Hand-made SHAP values, NOT model output: both rings have tests, ring 5 carries the contribution.
    X = pd.DataFrame({"nb2_log_kbps": [np.log1p(26_000)], "nb2_slow_share": [0.04], "nb2_log_tests": [np.log1p(700)],
                      "nb5_log_kbps": [np.log1p(16_000)], "nb5_slow_share": [0.24], "nb5_log_tests": [np.log1p(400)]})
    c = pd.DataFrame({"nb2_log_kbps": [-0.1], "nb2_slow_share": [0.0], "nb2_log_tests": [-0.2],
                      "nb5_log_kbps": [0.4], "nb5_slow_share": [0.6], "nb5_log_tests": [0.1], "bias": [-2.0]})
    typical = {"nb2_kbps": 24_400.0, "nb2_slow_share": 0.0, "nb5_kbps": 27_800.0, "nb5_slow_share": 0.01}
    r = top_reasons(X, c, k=1, typical=typical).iloc[0]
    assert r.reason1.startswith("Measured hexes within ~4 km") and "24% of 400 tests" in r.reason1
    assert r.reason1_ref == "typical unmeasured hex: 27.8 Mb/s, 1% below 10 Mb/s"
