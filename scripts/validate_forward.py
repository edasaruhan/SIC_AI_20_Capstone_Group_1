"""Forward validation: did the 2025 risk score anticipate what 2026 measurements show?

Usage:  python scripts/validate_forward.py [--year 2026] [--res 8]
Needs:  data/processed/predictions.parquet (model trained on the config year, e.g. 2025),
        data/interim/ookla_fixed_{year}_r{res}.parquet (later quarters, combine_ookla.py)
Writes: data/processed/validation_forward_{year}.csv  (classifier metrics),
        data/processed/validation_forward_{year}_bands.csv (slow share per risk band) and
        data/processed/validation_forward_{year}_regression.csv (speed regression metrics)

Test set = inhabited hexes that were UNMEASURED in the training year (< min_tests tests) but
have >= min_tests fixed tests in the later year. None of them were in the training data, so
this is the model's real use case: predicting blind spots. Label = later-year test-weighted
mean download < 10 Mb/s. The regression model's predicted speed (pred_download_kbps,
calibrated for blind spots, see src/gapmap/forward.py; the raw output is scored too) is
scored on the same hexes against log1p(later-year speed), next to two baselines: the training
median, and the hex's own prior-year speed (prior_log_kbps, training median where missing).
Caveats: speeds may rise between years (fibre roll-out), and hexes that gain tests are not a
random sample of blind spots (e.g. places that just got a new connection).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from gapmap.classify import expected_calibration_error
from gapmap.config import load_config, resolution_args
from gapmap.model import bootstrap_r2, spatial_groups, speed_metrics, training_label

MODEL, MODEL_RAW = "model (regression, calibrated)", "model (regression, raw)"
BASE_MEDIAN, BASE_PRIOR = "baseline: training median", "baseline: prior-year speed"


def evaluate(y: np.ndarray, score: np.ndarray) -> dict:
    return {"roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score)}


def regression_report(test: pd.DataFrame, train_median_log: float, thr: float,
                      n_boot: int = 1000, seed: int = 42, groups=None) -> pd.DataFrame:
    """Forward metrics of the speed regression on `test` (needs kbps_later, pred_download_kbps,
    prior_log_kbps, own_tests, prior_tests), for all hexes and split by whether the hex had
    own (training year, < min_tests) or prior-year tests. R² CIs: paired bootstrap (over whole spatial
    blocks with `groups`); the gain columns are each predictor minus the prior-year baseline (paired)."""
    y = np.log1p(test["kbps_later"].to_numpy(float))
    preds = {
        MODEL: np.log1p(test["pred_download_kbps"].to_numpy(float)),
        **({MODEL_RAW: np.log1p(test["pred_download_kbps_raw"].to_numpy(float))}
           if "pred_download_kbps_raw" in test else {}),
        BASE_MEDIAN: np.full(len(test), train_median_log),
        BASE_PRIOR: test["prior_log_kbps"].fillna(train_median_log).to_numpy(float),
    }
    has = ((test["own_tests"].fillna(0) > 0) | (test["prior_tests"].fillna(0) > 0)).to_numpy()
    rows = []
    for subset, mask in [("all", np.ones(len(test), bool)), ("with own/prior tests", has),
                         ("without own/prior tests", ~has)]:
        if mask.sum() < 2:
            continue
        sub = {k: v[mask] for k, v in preds.items()}
        ci = bootstrap_r2(y[mask], sub, n_boot=n_boot, seed=seed, reference=BASE_PRIOR,
                          groups=None if groups is None else np.asarray(groups)[mask])
        for name, p in sub.items():
            m = speed_metrics(y[mask], p, thr)
            rows.append({"subset": subset, "predictor": name, "n": m["n"],
                         "slow_share": m["slow_actual"] / m["n"], "r2_log": m["r2_log"],
                         **ci[name], "mae_log": m["mae_log"],
                         "median_abs_err_mbps": m["median_abs_err_mbps"],
                         "median_ratio_err": m["median_ratio_err"]})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--year",), {"type": int, "default": 2026})])
    proc, inter = cfg["paths"]["processed"], cfg["paths"]["interim"]
    m, thr = cfg["labels"]["min_tests"], cfg["labels"]["underserved_kbps"]

    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet")
    feats = pd.read_parquet(proc / f"features_r{res}.parquet")
    later = pd.read_parquet(inter / f"ookla_fixed_{a.year}_r{res}.parquet", columns=["h3", "tests", "download_kbps"])
    later = later.rename(columns={"tests": "tests_later", "download_kbps": "kbps_later"})

    feat_cols = ["h3", "province", "dist_city_km", "own_tests", "prior_log_kbps", "prior_tests"]
    # blind spots = unmeasured + sparse (sparse hexes are not ranked, but the model still scores them)
    blind = pred["status"].isin(["unmeasured", "sparse"])
    d = (pred[blind].merge(later, on="h3", how="inner")
         .merge(feats[feat_cols], on="h3", how="left"))
    test = d[d["tests_later"] >= m].copy()
    test["slow_later"] = (test["kbps_later"] < thr).astype(int)
    n, pos = len(test), int(test["slow_later"].sum())
    print(f"Unmeasured in the training year: {int(blind.sum()):,} hexes "
          f"({int((pred.status == 'sparse').sum()):,} of them sparse)")
    print(f"... of which >= {m} fixed tests in {a.year}: {n:,} hexes, {test.population.sum():,.0f} people; "
          f"{pos:,} slow (< {thr / 1000:g} Mb/s) = {100 * pos / max(n, 1):.1f}%")
    if n == 0 or pos == 0 or pos == n:
        raise SystemExit("Not enough positives and negatives to evaluate")

    y = test["slow_later"].to_numpy()
    rows = {
        "model risk score P(slow)": evaluate(y, test["p_underserved"].to_numpy()),
        "baseline: distance to city": evaluate(y, test["dist_city_km"].to_numpy()),
        "baseline: fewer people (−population)": evaluate(y, -test["population"].to_numpy()),
        "random (expected)": {"roc_auc": 0.5, "pr_auc": pos / n},
    }
    rural = (test["population"] < test["population"].quantile(0.5)).to_numpy()
    if 0 < y[rural].sum() < rural.sum():
        rows["model, less populated half"] = evaluate(y[rural], test["p_underserved"].to_numpy()[rural])
    ranked = (test["status"] == "unmeasured").to_numpy()
    if ranked.sum() < n and 0 < y[ranked].sum() < ranked.sum():
        rows["model, ranked hexes only (no sparse)"] = evaluate(y[ranked], test["p_underserved"].to_numpy()[ranked])
    report = pd.DataFrame(rows).T
    report.insert(0, "n", n)
    pd.set_option("display.width", 160)
    print("\n", report.round(3).to_string())
    report.to_csv(proc / f"validation_forward_{a.year}{sfx}.csv")

    group = np.where(test["status"] == "sparse", "sparse", test["risk_band"])
    bands = test.assign(group=group).groupby("group").agg(hexes=("h3", "size"), people=("population", "sum"),
                                                          slow_later=("slow_later", "mean"),
                                                          mean_p=("p_underserved", "mean"),
                                                          **({"mean_p_cal": ("p_slow_cal", "mean")}
                                                             if "p_slow_cal" in test else {}))
    bands = bands.reindex(["high", "medium", "low", "sparse"]).dropna(how="all").rename_axis("risk_band")
    bands["lift_vs_low"] = bands["slow_later"] / bands.loc["low", "slow_later"] if "low" in bands.index else np.nan
    print(f"\nShare slow in {a.year}, by the risk band the {cfg['ookla']['year']} model gave:")
    print(bands.round({"people": 0, "slow_later": 3, "mean_p": 3, "mean_p_cal": 3, "lift_vs_low": 2}).to_string())
    bands.to_csv(proc / f"validation_forward_{a.year}_bands{sfx}.csv")

    # probability calibration (train_classifier.py: Platt line learned on the year-earlier backtest)
    if "p_slow_cal" in test and test["p_slow_cal"].notna().all():
        q, p = test["p_slow_cal"].to_numpy(), test["p_underserved"].to_numpy()
        print(f"\nCalibration in {a.year}: Brier raw {brier_score_loss(y, p):.4f} -> calibrated {brier_score_loss(y, q):.4f}; "
              f"ECE {expected_calibration_error(y, p):.3f} -> {expected_calibration_error(y, q):.3f}; "
              f"mean calibrated {q.mean():.3f} vs really slow {y.mean():.3f}")
        dec = test.assign(decile=pd.qcut(q, 10, labels=False, duplicates="drop"))
        rel = dec.groupby("decile").agg(hexes=("h3", "size"), mean_p_cal=("p_slow_cal", "mean"),
                                        slow_later=("slow_later", "mean"))
        print(rel.round(3).to_string())
        rel.to_csv(proc / f"validation_forward_{a.year}_calibration{sfx}.csv")

    top = test.groupby("province").agg(hexes=("h3", "size"), slow=("slow_later", "sum")).sort_values("hexes", ascending=False)
    print("\nProvinces with most newly measured hexes:", top.head(6).to_dict("index"))

    # speed regression on the same hexes; training median = the median baseline of train_model.py
    kind, mc = cfg["model"]["target"], cfg["model"]
    train = feats[feats[f"{kind}_tests"] >= mc["min_tests_train"]]
    train_median_log = float(np.log1p(training_label(train, kind)[0]).median())
    reg = regression_report(test, train_median_log, thr, n_boot=1000, seed=mc["random_state"],
                            groups=spatial_groups(test["h3"], cfg["grid"]["cv_block_resolution"]))
    print(f"\nSpeed regression, log1p(kbps) in {a.year} (training median {np.expm1(train_median_log) / 1000:.1f} Mb/s; "
          "R² 95% CI = paired bootstrap over spatial blocks, 1,000 resamples; gain = minus prior-year baseline):")
    pd.set_option("display.max_columns", 20)
    print(reg.round(3).to_string(index=False))
    reg.to_csv(proc / f"validation_forward_{a.year}_regression{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
