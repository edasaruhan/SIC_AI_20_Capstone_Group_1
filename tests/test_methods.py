import numpy as np
import pandas as pd

from gapmap.methods import (LocalMaternKriging, inverse_propensity_weights, precision_weights, sampling_kappa,
                            simplex_weights)


def test_ipw_upweights_rarely_measured_rows():
    rng = np.random.default_rng(0)
    x = rng.random(4000)
    measured = rng.random(4000) < np.where(x > 0.5, 0.6, 0.05)      # x <= 0.5 rarely measured
    w, diag = inverse_propensity_weights(pd.DataFrame({"x": x}), measured)
    xm = x[measured]
    assert len(w) == measured.sum() and np.isclose(w.mean(), 1.0)
    assert w[xm <= 0.5].mean() > 2 * w[xm > 0.5].mean()
    assert 0 < diag["ess_ratio"] <= 1


def test_sampling_kappa_recovers_variance_ratio():
    rng = np.random.default_rng(1)
    n = rng.integers(1, 200, 20000)
    y = rng.normal(0, 1.0, len(n)) + rng.normal(0, np.sqrt(4.0 / n))   # between 1, within 4 -> kappa 4
    assert 3.0 < sampling_kappa(y, n) < 5.0
    assert np.allclose(precision_weights([1, 4, 100], 4.0), [0.2, 0.5, 100 / 104])


def test_kriging_interpolates_smooth_residuals():
    rng = np.random.default_rng(2)
    lat, lon = 39 + rng.random(3000) * 0.5, 32 + rng.random(3000) * 0.5
    field = lambda la, lo: np.sin(la * 40) + np.cos(lo * 40)         # ~10 km waves
    res = field(lat, lon) + rng.normal(0, 0.1, len(lat))
    kr = LocalMaternKriging(16).fit(lat, lon, res)
    qa, qo = 39.1 + rng.random(200) * 0.3, 32.1 + rng.random(200) * 0.3
    pred = kr.predict(qa, qo) + kr.mean
    truth = field(qa, qo)
    assert np.corrcoef(pred, truth)[0, 1] > 0.9
    assert np.all(kr.predict(np.array([45.0]), np.array([20.0])) == 0)    # far away: no adjustment


def test_simplex_weights_pick_the_better_model():
    rng = np.random.default_rng(3)
    y = rng.normal(size=2000)
    w = simplex_weights({"good": y + rng.normal(0, 0.1, 2000), "bad": rng.normal(size=2000)}, y)
    assert np.isclose(sum(w.values()), 1.0) and w["good"] > 0.9


def test_speed_stack_weights_and_prediction():
    from sklearn.model_selection import KFold

    from gapmap.methods import SpeedStack

    rng = np.random.default_rng(4)
    X = pd.DataFrame({"a": rng.random(600), "b": rng.random(600)})
    y = 3 * X["a"] + rng.normal(0, 0.1, 600)
    lgb_p = {"n_estimators": 50, "learning_rate": 0.1, "num_leaves": 7}
    s = SpeedStack(lgb_p, {"n_estimators": 50, "max_depth": 3}, {"iterations": 50, "depth": 3})
    s.fit(X, y, folds=list(KFold(3, shuffle=True, random_state=0).split(X)))
    assert np.isclose(sum(s.weights.values()), 1.0) and set(s.models) == {"lgb", "xgb", "cat"}
    assert np.corrcoef(s.predict(X), y)[0, 1] > 0.95 and np.corrcoef(s.oof_prediction(), y)[0, 1] > 0.9
    only = SpeedStack(lgb_p, {}, {}, families=["lgb"]).fit(X, y, folds=list(KFold(3).split(X)))
    assert only.weights == {"lgb": 1.0}


def test_recency_panel_scales_older_year_and_keeps_recent_values():
    from gapmap.methods import recency_panel

    hexes = [f"h{i}" for i in range(30)]
    recent = pd.DataFrame({"h3": hexes, "download_kbps": 20_000.0, "tests": 10})
    older = pd.DataFrame({"h3": hexes + ["new"], "download_kbps": 10_000.0, "tests": [10] * 30 + [4]})
    sparse_recent = pd.DataFrame({"h3": ["new"], "download_kbps": [30_000.0], "tests": [2]})
    pan = recency_panel([(recent, 1.0), (sparse_recent, 0.9), (older, 0.45)],
                        pd.concat([recent, sparse_recent]), min_tests=5)
    assert pan.attrs["drift_factors"] == [1.0, 1.0, 2.0]          # older year x2 to the recent level
    row = pan.set_index("h3").loc["new"]
    # 2 recent tests at 30 Mb/s (weight 0.9) + 4 older at 10 -> 20 Mb/s (weight 0.45)
    assert row["tests"] == 6 and np.isclose(row["tests_eff"], 2 * 0.9 + 4 * 0.45)
    assert np.isclose(row["download_kbps"], (1.8 * 30_000 + 1.8 * 20_000) / 3.6)
    assert np.allclose(pan.set_index("h3").loc[hexes, "download_kbps"], 20_000)   # recent >= 5 tests kept


def test_conformal_margin_reaches_coverage():
    from gapmap.methods import conformal_margin

    rng = np.random.default_rng(5)
    y = rng.normal(size=5000)
    lo, hi = np.full(5000, -0.5), np.full(5000, 0.5) + 0.3          # too narrow, shifted up
    m = conformal_margin(y, lo, hi, 0.8)
    yn = rng.normal(size=5000)
    assert abs(np.mean((yn >= lo - m) & (yn <= hi + m)) - 0.8) < 0.02
    m_lo, m_hi = conformal_margin(y, lo, hi, 0.8, asymmetric=True)
    assert m_lo > m_hi                                               # misses mostly below
    assert abs(np.mean(yn < lo - m_lo) - 0.1) < 0.02 and abs(np.mean(yn > hi + m_hi) - 0.1) < 0.02
