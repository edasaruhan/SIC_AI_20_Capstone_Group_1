"""Train the first speed model with spatial block cross-validation.

Usage:  python scripts/train_model.py [--res N]   (a resolution other than the config one writes *_rN outputs)
Needs:  data/processed/features_r{res}.parquet (scripts/build_features.py)
Writes: models/lgbm_{target}.txt (+ xgb_{target}.json, cat_{target}.cbm, regression_stack.json for
        the stack), data/processed/predictions.parquet, data/processed/cv_report.csv,
        models/regression_calibration.json (if signals.calibration_backtest_year is set)

The regression is a stack (model.regression_stack, methods.SpeedStack): LightGBM + XGBoost +
CatBoost, simplex weights learned on the spatial-CV out-of-fold predictions. The spatial-CV row
of cv_report uses those same OOF predictions (weights fitted on them: 3 numbers, small optimism).

pred_download_kbps is the calibrated prediction (src/gapmap/forward.py): the speed a blind spot is
expected to show once it is measured in the following year, learned on a one-year-earlier backtest.
pred_download_kbps_raw is the plain model output (training-year scale).
Note: the spatial-CV numbers are optimistic with the measurement signals (prior ≈ label for dense
training hexes; neighbour speeds of held-out blocks are not removed) – quote validate_forward.py.
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.forward import add_year_signals, apply_calibration, fit_calibration, national_level, with_year
from gapmap.methods import SpeedStack
from gapmap.model import spatial_groups, speed_metrics, training_label


def make_stack(cfg: dict, params: dict) -> SpeedStack:
    mc = cfg["model"]
    return SpeedStack(params, mc.get("xgboost_params", {}), mc.get("catboost_params", {}), mc["random_state"],
                      families=mc.get("regression_stack", ["lgb"]))


def spatial_folds(h3, cfg: dict) -> list:
    groups = spatial_groups(h3, cfg["grid"]["cv_block_resolution"])
    return list(GroupKFold(n_splits=cfg["model"]["n_splits"]).split(np.zeros(len(groups)), groups=groups))


def calibrate(t: pd.DataFrame, cfg: dict, res: int, feats: list[str], params: dict) -> dict | None:
    """Backtest: same model trained on signals.calibration_backtest_year, scored on the config
    year's measurements of that year's blind spots -> calibration line (forward.py)."""
    year = cfg.get("signals", {}).get("calibration_backtest_year")
    inter, mc, m = cfg["paths"]["interim"], cfg["model"], cfg["labels"]["min_tests"]
    annual = inter / f"ookla_fixed_{year}_r{res}.parquet"
    if not year or not annual.exists():
        print(f"\nNo calibration (signals.calibration_backtest_year = {year}, file exists: {annual.exists() if year else '-'})")
        return None
    later_kbps, later_tests = t["fixed_download_kbps"].to_numpy(), t["fixed_tests"].to_numpy()
    b = add_year_signals(with_year(t, pd.read_parquet(annual)), inter, res, year, cfg)
    is_train = (b["fixed_tests"] >= mc["min_tests_train"]).to_numpy()
    train = b[is_train]
    kbps, tests = training_label(train, "fixed")
    model = make_stack(cfg, params).fit(train[feats], np.log1p(kbps), np.log1p(tests),
                                        spatial_folds(train["h3"], cfg))
    blind = ~is_train & (b["population"] >= 1).to_numpy() & (np.nan_to_num(later_tests) >= m)
    raw = model.predict(b.loc[blind, feats])
    y = np.log1p(later_kbps[blind])
    level = national_level(b["fixed_download_kbps"], b["fixed_tests"], m)
    cal = fit_calibration(raw, y, level)
    cal_pred = apply_calibration(raw, level, cal)
    r2 = lambda p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    cal |= {"backtest_train_year": int(year), "backtest_test_year": int(cfg["ookla"]["year"]),
            "n_blind_spots": int(blind.sum()), "level_backtest_log": level,
            "backtest_r2_raw": float(r2(raw)), "backtest_r2_calibrated_in_sample": float(r2(cal_pred))}
    print(f"\nCalibration backtest {year} -> {cfg['ookla']['year']}: {blind.sum():,} blind spots measured later; "
          f"y - level = {cal['a']:.3f} + {cal['b']:.3f} * (pred - level); "
          f"R² raw {cal['backtest_r2_raw']:.3f}, calibrated (in-sample) {cal['backtest_r2_calibrated_in_sample']:.3f}")
    return cal


def main() -> None:
    cfg = load_config()
    _, res, sfx = resolution_args(cfg)
    mc = cfg["model"]
    thr = cfg["labels"]["underserved_kbps"]
    t = pd.read_parquet(cfg["paths"]["processed"] / f"features_r{res}.parquet")
    feats, kind = mc["features"], mc["target"]

    train = t[t[f"{kind}_tests"] >= mc["min_tests_train"]].reset_index(drop=True)
    kbps, tests = training_label(train, kind)                 # leave-one-quarter-out label (signals.py)
    X, y = train[feats], np.log1p(kbps)
    w = np.log1p(tests)                                       # more tests -> more trust, but damped
    groups = spatial_groups(train["h3"], cfg["grid"]["cv_block_resolution"])
    params = {**mc["lgbm_params"], "random_state": mc["random_state"]}
    print(f"Training rows: {len(train):,} hexes with >= {mc['min_tests_train']} {kind} tests; "
          f"{len(feats)} features; {len(set(groups)):,} spatial blocks")

    # 1) spatial CV (honest) vs random CV (optimistic, for comparison only)
    #    (the stack's final members are fitted on all rows in the same call)
    model = make_stack(cfg, params).fit(X, y, w, spatial_folds(train["h3"], cfg))
    oof = model.oof_prediction()
    print("Stack weights (spatial OOF):", {k: round(float(v), 3) for k, v in model.weights.items()}, flush=True)
    rnd = np.full(len(y), np.nan)
    for tr, te in KFold(mc["n_splits"], shuffle=True, random_state=mc["random_state"]).split(X):
        m = make_stack(cfg, params)
        m.weights = model.weights
        rnd[te] = m.fit(X.iloc[tr], y.iloc[tr], w.iloc[tr]).predict(X.iloc[te])
    base = np.full(len(y), y.median())                        # baseline: predict the national median

    rows = {"spatial CV": speed_metrics(y, oof, thr), "random CV": speed_metrics(y, rnd, thr),
            "baseline (median)": speed_metrics(y, base, thr)}
    # how well do we do in sparsely populated hexes (where the blind spots are)?
    rural = (train["pop_density_km2"] < train["pop_density_km2"].quantile(0.25)).to_numpy()
    rows["spatial CV, lowest-density 25%"] = speed_metrics(y[rural], oof[rural], thr)
    report = pd.DataFrame(rows).T
    pd.set_option("display.width", 160)
    print("\n", report.round(3).to_string())
    report.to_csv(cfg["paths"]["processed"] / f"cv_report{sfx}.csv")

    # 2) final model (fitted above on all training rows) -> predictions for every hex
    mdir = REPO_ROOT / "models"
    mdir.mkdir(exist_ok=True)
    # model_to_string + Python write: LightGBM's own writer fails on non-ASCII paths on Windows
    (mdir / f"lgbm_{kind}{sfx}.txt").write_text(model.models["lgb"].booster_.model_to_string(), encoding="utf-8")
    if "xgb" in model.models:
        (mdir / f"xgb_{kind}{sfx}.json").write_bytes(model.models["xgb"].get_booster().save_raw("json"))
    if "cat" in model.models:
        model.models["cat"].save_model(str(mdir / f"cat_{kind}{sfx}.cbm"))
    (mdir / f"regression_stack{sfx}.json").write_text(
        json.dumps({k: float(v) for k, v in model.weights.items()}, indent=2), encoding="utf-8")
    imp = pd.Series(model.models["lgb"].booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("\nFeature importance of the LightGBM member (gain, %):\n", (100 * imp / imp.sum()).round(1).to_string())

    raw = model.predict(t[feats])
    cal = calibrate(t, cfg, res, feats, params) if kind == "fixed" else None
    level = national_level(t[f"{kind}_download_kbps"], t[f"{kind}_tests"], cfg["labels"]["min_tests"])
    t["pred_download_kbps_raw"] = np.expm1(raw)
    t["pred_download_kbps"] = np.expm1(apply_calibration(raw, level, cal))
    if cal:
        cal["level_train_log"] = level
        (REPO_ROOT / "models" / f"regression_calibration{sfx}.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    measured = t[f"{kind}_tests"] >= cfg["labels"]["min_tests"]
    speed = np.where(measured, t[f"{kind}_download_kbps"], t["pred_download_kbps"])
    t["measured"] = measured
    t["status"] = np.where(t["population"] < 1, "uninhabited", np.where(speed < thr, "underserved", "served"))
    gap = np.clip(1 - speed / thr, 0, 1)                      # 0 = at/above 10 Mb/s, 1 = no speed at all
    t["priority"] = (gap * np.log1p(t["population_k1"]))
    t["priority"] = (t["priority"] / t["priority"].max()).round(3)
    out = cfg["paths"]["processed"] / f"predictions{sfx}.parquet"
    t[["h3", "population", "measured", f"{kind}_tests", f"{kind}_download_kbps", "pred_download_kbps",
       "pred_download_kbps_raw", "status", "priority"]].to_parquet(out, index=False)

    inh = t[t.population >= 1]
    blind = inh[~inh.measured]
    print(f"\nPredicted for {len(blind):,} inhabited unmeasured hexes: "
          f"{(blind.status == 'underserved').sum():,} below 10 Mb/s "
          f"({blind.population[blind.status == 'underserved'].sum():,.0f} people)")
    print("->", out)


if __name__ == "__main__":
    main()