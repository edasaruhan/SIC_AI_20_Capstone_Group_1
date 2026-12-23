import numpy as np
import pandas as pd

from gapmap.classify import classification_metrics, oof_probabilities, pick_threshold


def test_pick_threshold_best_f1():
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9])
    cut = pick_threshold(y, p)
    m = classification_metrics(y, p, cut)
    assert cut == 0.5 and m["recall"] == 1.0 and m["precision"] == 0.75   # F1 = 0.857 is the best


def test_threshold_does_not_flag_everything_when_positives_are_common():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    p = np.clip(y * 0.6 + rng.uniform(0, 0.4, 1000), 0, 1)
    assert pick_threshold(y, p) > 0.1


def test_classifier_learns_simple_signal():
    # Synthetic data only to test the pipeline; NOT real measurements.
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"dist_city_km": rng.uniform(0, 80, 2000), "noise": rng.normal(size=2000)})
    y = pd.Series((X["dist_city_km"] + rng.normal(0, 8, 2000) > 65).astype(int))
    groups = np.repeat(np.arange(40), 50)
    p = oof_probabilities(X, y, groups, {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 15}, 4)
    m = classification_metrics(y, p, pick_threshold(y, p))
    assert m["roc_auc"] > 0.9 and m["pr_auc"] > y.mean()


def test_sparse_mask_needs_few_people_and_an_empty_neighbourhood():
    from gapmap.classify import sparse_mask
    pop = [10, 10, 10, 40, 0.5, 10]
    k1 = [50, 500, 50, 50, 1, 50]
    measured = [False, False, True, False, False, False]
    m = sparse_mask(pop, k1, measured, 15, 100)
    # village edge (k1 500), measured hex, 40 people and uninhabited (< 1) are not sparse
    assert m.tolist() == [True, False, False, False, False, True]
    assert not sparse_mask(pop, k1, measured, None, 100).any()          # rule disabled
    assert sparse_mask(pop, k1, measured, 15, None).tolist() == [True, True, False, False, False, True]


def test_platt_recovers_a_known_line_and_keeps_ranks():
    # synthetic: true P = sigmoid(-1 + 0.5 * logit(score)); NOT real data
    import numpy as np
    from scipy.stats import spearmanr

    from gapmap.classify import apply_platt, expected_calibration_error, fit_platt
    rng = np.random.default_rng(0)
    s = rng.uniform(0.01, 0.99, 20000)
    true = 1 / (1 + np.exp(-(-1 + 0.5 * np.log(s / (1 - s)))))
    y = rng.random(20000) < true
    cal = fit_platt(s, y)
    assert abs(cal["a"] + 1) < 0.1 and abs(cal["b"] - 0.5) < 0.05
    q = apply_platt(s, cal)
    assert spearmanr(s, q).statistic > 0.9999                  # monotone: bands do not change
    assert expected_calibration_error(y, q) < expected_calibration_error(y, s)
    assert (apply_platt(s, None) == s).all()
