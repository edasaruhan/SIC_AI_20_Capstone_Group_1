import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from gapmap.backtest import Split, calibration_from, metrics, paired_bootstrap, predict


def _split(rng, n_train=600, n_test=300, shift=0.3):
    # Synthetic data only; NOT real measurements. Speed depends on x; next year is `shift` faster.
    def frame(n):
        x = rng.uniform(0, 1, n)
        return pd.DataFrame({"x": x, "noise": rng.normal(0, 1, n)}), np.exp(9 + 2 * x + rng.normal(0, 0.2, n))
    tr, ytr = frame(n_train)
    te, yte = frame(n_test)
    tr = tr.assign(label_kbps=ytr, label_tests=10, fixed_tests=10)
    te = te.assign(later_kbps=yte * np.exp(shift))
    return Split("synthetic", 2024, tr, te, level=10.0)


def test_predict_metrics_and_calibration_on_synthetic_split():
    rng = np.random.default_rng(0)
    s = _split(rng)
    params = {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 7, "random_state": 0}
    p = predict(s, ["x", "noise"], params, thr=20_000)
    m = metrics(s, p, thr=20_000)
    assert m["corr2"] > 0.8                       # x explains the speed
    assert m["bias_raw"] < -0.2                   # next year is faster than the training year
    cal = calibration_from(s, p)
    m2 = metrics(s, p, thr=20_000, cal=cal)
    assert m2["r2_calibrated"] > m["r2_raw"]      # the line removes the shift
    assert 0.5 < m["roc_auc"] <= 1.0


def test_paired_bootstrap_sign_and_reference():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 400)
    preds = {"current": y + rng.normal(0, 1.0, 400), "better": y + rng.normal(0, 0.3, 400)}
    ci = paired_bootstrap(y, preds, r2_score, "current", n_boot=200, seed=0)
    assert list(ci.index) == ["better"]
    assert ci.loc["better", "ci_low"] > 0 and ci.loc["better", "diff"] > 0
