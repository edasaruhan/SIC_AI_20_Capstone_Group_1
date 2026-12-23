import numpy as np
import pandas as pd

from gapmap.explain import shap_values, top_reasons
from gapmap.model import fit, spatial_cv


def test_model_and_shap_on_synthetic_data():
    # Synthetic data only to test the pipeline; NOT real measurements.
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"dist_lte_km": rng.uniform(0, 30, 400), "population": rng.uniform(0, 5000, 400)})
    y = pd.Series(10 - 0.2 * X["dist_lte_km"] + rng.normal(0, 0.1, 400))
    groups = np.repeat(np.arange(20), 20)
    params = {"n_estimators": 50, "learning_rate": 0.1, "num_leaves": 15}
    cv = spatial_cv(X, y, groups, params, n_splits=4)
    assert cv["r2"].mean() > 0.8
    m = fit(X, y, params)
    sv = shap_values(m, X)
    far = int(X["dist_lte_km"].idxmax())
    assert top_reasons(X.iloc[far], sv[far], k=1)[0]["feature"] == "dist_lte_km"


def test_speed_metrics_perfect_and_slow_recall():
    import numpy as np

    from gapmap.model import speed_metrics

    y = np.log1p(np.array([5000.0, 20000.0, 50000.0]))
    m = speed_metrics(y, y, 10_000)
    assert m["r2_log"] == 1.0 and m["slow_recall"] == 1.0 and m["median_abs_err_mbps"] == 0.0


def test_bootstrap_r2_ci_contains_point_estimate_and_paired_gain():
    # Synthetic data only; NOT real measurements.
    from sklearn.metrics import r2_score

    from gapmap.model import bootstrap_r2

    rng = np.random.default_rng(1)
    y = rng.normal(10, 1, 500)
    good = y + rng.normal(0, 0.3, 500)
    flat = np.full(500, np.median(y))
    ci = bootstrap_r2(y, {"good": good, "flat": flat}, n_boot=200, seed=0, reference="flat")
    assert ci["good"]["r2_ci_low"] < r2_score(y, good) < ci["good"]["r2_ci_high"]
    assert ci["flat"]["r2_ci_high"] <= 0.01            # a constant cannot explain variance
    assert ci["good"]["r2_gain_ci_low"] > 0.5            # clearly better than the constant
    assert "r2_gain_vs_ref" not in ci["flat"]
