"""Training methods of the team's second prototype, tested like features: DECIDE on the backtest,
CONFIRM on the forward split (src/gapmap/backtest.py; same test hexes as validate_forward.py).

Usage:  python scripts/backtest_methods.py [--res 8] [--n-boot 1000] [--only NAME ...]
Writes: data/processed/backtest_methods{sfx}.csv, backtest_methods_ci{sfx}.csv

Variants (src/gapmap/methods.py; everything else as in production):
  ipw                      weights = stabilised inverse propensity of being measured (prototype: IPW only)
  ipw × tests              IPW times our log1p(tests) weight
  eb min 3                 + training rows with 3–4 tests (own_* masked: for them it equals the label),
                           weight log1p(tests) · n / (n + kappa); classifier weight n / (n + max(kappa, 3))
  eb min 3 + ipw           the prototype's setting: IPW · n / (n + kappa), clipped, mean 1
  xgboost / catboost       the prototype's parameters, same features and weights
  stack lgb+xgb+cat        simplex weights on spatial-OOF predictions (regression and classifier)
  kriging (oof residuals)  + Matérn-3/2 simple kriging of the spatial-OOF residuals of the training hexes
  kriging (fit residuals)  the prototype's version: residuals of the fitted model on its own rows
  panel 8q                 + hexes with < 5 tests in the training year but >= 5 over 8 quarters (that
                           year + the year before, recency weights 1.0 … 0.27, the older year scaled to
                           the newer level; the prototype's panel). Their own_* / prior_* are masked
                           (they are in the label); weight log1p(sum of tests · recency weight)
The regression is scored raw on the backtest and calibrated on the forward split with the line
learned on the SAME variant's backtest predictions (as train_model.py does).
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from gapmap.backtest import calibration_from, fit_lgbm_params, make_split, metrics, paired_bootstrap
from gapmap.config import load_config, resolution_args
from gapmap.forward import apply_calibration
from gapmap.methods import (RECENCY_WEIGHTS, LocalMaternKriging, inverse_propensity_weights, precision_weights,
                            recency_panel, sampling_kappa, simplex_weights)
from gapmap.model import spatial_groups, training_label

OWN = ["own_log_kbps", "own_tests", "own_log_upload", "own_latency_ms"]
XGB = dict(n_estimators=420, learning_rate=0.03, max_depth=6, min_child_weight=35.0, subsample=0.8,
           colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=6.0, tree_method="hist")
CAT = dict(iterations=750, learning_rate=0.04, depth=7, l2_leaf_reg=8.0, verbose=0, thread_count=-1,
           allow_writing_files=False)
VARIANTS = ["current", "ipw", "ipw × tests", "eb min 3", "eb min 3 + ipw", "xgboost", "catboost",
            "stack lgb+xgb+cat", "kriging (oof residuals)", "kriging (fit residuals)", "panel 8q"]


def reg_model(family: str, params: dict, seed: int):
    if family == "lgb":
        return lgb.LGBMRegressor(**params, verbose=-1)
    if family == "xgb":
        import xgboost as xgb
        return xgb.XGBRegressor(**XGB, random_state=seed)
    from catboost import CatBoostRegressor
    return CatBoostRegressor(**CAT, random_seed=seed)


def clf_model(family: str, params: dict, seed: int, pos_weight: float):
    if family == "lgb":
        return lgb.LGBMClassifier(**params, is_unbalance=True, verbose=-1)
    if family == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(**XGB, random_state=seed, scale_pos_weight=pos_weight)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(**CAT, random_seed=seed, auto_class_weights="Balanced")


def propensity(static: pd.DataFrame, measured_h3: set, feats: list[str], seed: int) -> pd.Series:
    """IPW per measured hex: static features only (no speed, signal or province-rate columns)."""
    cols = [f for f in feats if not f.startswith(("own_", "prior_", "nb", "prov_"))]
    is_m = static["h3"].isin(measured_h3).to_numpy()
    pool = (static["population"].to_numpy() >= 1) | is_m
    w, diag = inverse_propensity_weights(static.loc[pool, cols], is_m[pool], seed=seed)
    print(f"    IPW: {is_m[pool].sum():,} measured of {pool.sum():,}; ESS ratio {diag['ess_ratio']:.2f}, "
          f"max {diag['w_max']:.1f}", flush=True)
    return pd.Series(w, index=static.loc[pool & is_m, "h3"].to_numpy())


def train_rows(split, variant: str, static: pd.DataFrame, feats: list[str], cfg: dict):
    """(rows, y_log, slow, reg_weight, clf_weight)."""
    seed, thr = cfg["model"]["random_state"], cfg["labels"]["underserved_kbps"]
    rows = split.train
    if variant == "panel 8q":
        extra = split.kept.merge(split.panel[["h3", "download_kbps", "tests_eff"]], on="h3")
        extra[OWN + ["prior_log_kbps", "prior_tests"]] = np.nan     # both are part of the pooled label
        extra["label_kbps"], extra["label_tests"] = extra["download_kbps"], extra["tests_eff"]
        print(f"    panel: +{len(extra):,} rows ({(extra['fixed_tests'] == 0).sum():,} without tests in "
              f"{split.train_year}), {100 * (extra['label_kbps'] < thr).mean():.1f}% slow", flush=True)
        rows = pd.concat([rows, extra.drop(columns=["download_kbps", "tests_eff"])], ignore_index=True)
    if variant.startswith("eb"):
        extra = split.sparse[split.sparse["fixed_tests"] >= 3].copy()
        extra[OWN] = np.nan                      # own_* = the label for these rows
        extra["label_kbps"], extra["label_tests"] = extra["fixed_download_kbps"], extra["fixed_tests"]
        rows = pd.concat([rows, extra], ignore_index=True)
    kbps, tests = training_label(rows, "fixed")
    y, n = np.log1p(kbps.to_numpy(float)), tests.to_numpy(float)
    slow = (kbps.to_numpy(float) < thr).astype(int)
    w_reg, w_clf = np.log1p(n), None
    if "ipw" in variant:
        ipw = propensity(static, set(rows["h3"]), feats, seed).reindex(rows["h3"]).to_numpy()
        w_reg = ipw * np.log1p(n) if variant == "ipw × tests" else ipw
    if variant.startswith("eb"):
        kappa = sampling_kappa(y, n)
        print(f"    EB: +{len(rows) - len(split.train):,} rows with 3–4 tests, kappa {kappa:.2f}", flush=True)
        prec = precision_weights(n, kappa)
        if "ipw" in variant:
            w_reg = np.clip(w_reg * prec, 0.2, 10.0)
            w_reg = w_reg / w_reg.mean()
        else:
            w_reg = np.log1p(n) * prec
        w_clf = precision_weights(n, max(kappa, 3.0))
    return rows, y, slow, w_reg, w_clf


def fit_predict(family, rows, y, slow, w_reg, w_clf, feats, X_test, params, seed):
    X = rows[feats]
    pos_w = (1 - slow.mean()) / max(slow.mean(), 1e-6)
    r = reg_model(family, params, seed).fit(X, y, sample_weight=w_reg)
    c = clf_model(family, params, seed, pos_w).fit(X, slow, sample_weight=w_clf)
    return r.predict(X_test), c.predict_proba(X_test)[:, 1], r


def oof(family, rows, y, slow, w_reg, w_clf, feats, folds, params, seed):
    reg, prob = np.empty(len(y)), np.empty(len(y))
    for tr, te in folds:
        sl = lambda a: None if a is None else a[tr]
        reg[te], prob[te], _ = fit_predict(family, rows.iloc[tr], y[tr], slow[tr], sl(w_reg), sl(w_clf),
                                           feats, rows.iloc[te][feats], params, seed)
    return reg, prob


def predict_variant(split, variant: str, static, feats, cfg, params) -> dict:
    seed = cfg["model"]["random_state"]
    rows, y, slow, w_reg, w_clf = train_rows(split, variant, static, feats, cfg)
    Xt = split.test[feats]
    if variant in ("xgboost", "catboost"):
        reg, p, _ = fit_predict(variant[:3], rows, y, slow, w_reg, w_clf, feats, Xt, params, seed)
        return {"reg_raw": reg, "p_slow": p}
    if variant == "stack lgb+xgb+cat":
        groups = spatial_groups(rows["h3"], cfg["grid"]["cv_block_resolution"])
        folds = list(GroupKFold(n_splits=cfg["model"]["n_splits"]).split(rows, groups=groups))
        o_reg, o_p, t_reg, t_p = {}, {}, {}, {}
        for fam in ("lgb", "xgb", "cat"):
            o_reg[fam], o_p[fam] = oof(fam, rows, y, slow, w_reg, w_clf, feats, folds, params, seed)
            t_reg[fam], t_p[fam], _ = fit_predict(fam, rows, y, slow, w_reg, w_clf, feats, Xt, params, seed)
        wr, wp = simplex_weights(o_reg, y), simplex_weights(o_p, slow)
        print(f"    stack weights: regression {', '.join(f'{k} {v:.2f}' for k, v in wr.items())}; "
              f"classifier {', '.join(f'{k} {v:.2f}' for k, v in wp.items())}", flush=True)
        return {"reg_raw": sum(wr[k] * t_reg[k] for k in wr), "p_slow": sum(wp[k] * t_p[k] for k in wp)}
    reg, p, model = fit_predict("lgb", rows, y, slow, w_reg, w_clf, feats, Xt, params, seed)
    if variant.startswith("kriging"):
        if "oof" in variant:
            groups = spatial_groups(rows["h3"], cfg["grid"]["cv_block_resolution"])
            folds = list(GroupKFold(n_splits=cfg["model"]["n_splits"]).split(rows, groups=groups))
            res = y - oof("lgb", rows, y, slow, w_reg, w_clf, feats, folds, params, seed)[0]
        else:
            res = y - model.predict(rows[feats])
        kr = LocalMaternKriging(16).fit(rows["lat"], rows["lon"], res)
        adj = kr.predict(split.test["lat"], split.test["lon"])
        print(f"    kriging: nugget {kr.nugget:.3f}, sill {kr.sill:.3f}, range {kr.range_km:.1f} km; "
              f"mean |adjustment| {np.abs(adj).mean():.3f}", flush=True)
        reg = reg + adj
    return {"reg_raw": reg, "p_slow": p}


def panel(inter, res: int, year: int, cfg: dict) -> pd.DataFrame:
    """8-quarter panel of `year` and `year` − 1; only hexes that it turns into training rows
    (>= min_tests pooled, < min_tests_train in `year`)."""
    quarters = []
    for back in (0, 1):
        for q in (1, 2, 3, 4):
            p = inter / f"ookla_fixed_{year - back}q{q}_r{res}.parquet"
            if p.exists():
                quarters.append((pd.read_parquet(p), RECENCY_WEIGHTS[(back, q)]))
    recent = pd.read_parquet(inter / f"ookla_fixed_{year}_r{res}.parquet")
    pan = recency_panel(quarters, recent, cfg["labels"]["min_tests"])
    new = pan[(pan["tests"] >= cfg["labels"]["min_tests"]) & (pan["tests_recent"] < cfg["model"]["min_tests_train"])]
    print(f"panel {year - 1}–{year}: {len(quarters)} quarters, older quarters scaled "
          f"{', '.join(f'x{f:.2f}' for f in pan.attrs['drift_factors'] if f != 1)}; "
          f"{len(new):,} new training hexes ({(new['tests_recent'] == 0).sum():,} without tests in {year})", flush=True)
    return new.reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--n-boot",), {"type": int, "default": 1000}),
                                              (("--only",), {"nargs": "*", "default": None})])
    inter, proc = cfg["paths"]["interim"], cfg["paths"]["processed"]
    thr, year = cfg["labels"]["underserved_kbps"], cfg["ookla"]["year"]
    bt_year = cfg.get("signals", {}).get("calibration_backtest_year") or year - 1
    feats = list(cfg["model"]["features"])
    params = fit_lgbm_params(cfg)
    variants = [v for v in VARIANTS if v == "current" or not a.only or v in a.only]

    static = pd.read_parquet(proc / f"features_r{res}.parquet")
    ann = lambda y: pd.read_parquet(inter / f"ookla_fixed_{y}_r{res}.parquet", columns=["h3", "download_kbps", "tests"])
    panels = {y: panel(inter, res, y, cfg) if "panel 8q" in variants else None for y in (bt_year, year)}
    keep = lambda y: [] if panels[y] is None else panels[y]["h3"]
    splits = {"backtest": make_split(static, inter, res, bt_year, ann(bt_year + 1), cfg, keep=keep(bt_year),
                                     name=f"backtest {bt_year}->{bt_year + 1}"),
              "forward": make_split(static, inter, res, year, ann(year + 1), cfg, keep=keep(year),
                                    name=f"forward {year}->{year + 1}")}
    for (k, s), y in zip(splits.items(), (bt_year, year)):
        s.panel = panels[y]
    for s in splits.values():
        print(f"{s.name}: {len(s.train):,} training rows, {len(s.test):,} test hexes "
              f"({100 * (s.test.later_kbps < thr).mean():.1f}% slow)", flush=True)

    rows, preds = [], {k: {} for k in splits}
    for v in variants:
        print(f"  {v}", flush=True)
        p_bt = predict_variant(splits["backtest"], v, static, feats, cfg, params)
        cal = calibration_from(splits["backtest"], p_bt)
        p_fw = predict_variant(splits["forward"], v, static, feats, cfg, params)
        p_fw["reg_cal"] = apply_calibration(p_fw["reg_raw"], splits["forward"].level, cal)
        preds["backtest"][v], preds["forward"][v] = p_bt, p_fw
        rows.append({"variant": v, "split": "backtest", **metrics(splits["backtest"], p_bt, thr)})
        rows.append({"variant": v, "split": "forward", **metrics(splits["forward"], p_fw, thr, cal),
                     "cal_a": cal["a"], "cal_b": cal["b"]})
    report = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n", report.round(3).to_string(index=False))
    report.to_csv(proc / f"backtest_methods{sfx}.csv", index=False)

    cis = []
    for split, s in splits.items():
        y = np.log1p(s.test["later_kbps"].to_numpy(float))
        slow = (s.test["later_kbps"].to_numpy(float) < thr).astype(int)
        key = "reg_cal" if split == "forward" else "reg_raw"
        for metric, yy, k, fn in [("r2", y, key, r2_score), ("roc_auc", slow, "p_slow", roc_auc_score)]:
            ci = paired_bootstrap(yy, {n: p[k] for n, p in preds[split].items()}, fn, "current", a.n_boot,
                                  cfg["model"]["random_state"],
                                  groups=spatial_groups(s.test["h3"], cfg["grid"]["cv_block_resolution"]))
            cis.append(ci.assign(split=split, metric=f"{metric} ({k})" if metric == "r2" else metric))
    ci = pd.concat(cis).rename_axis("variant").reset_index()
    # labelling by predicted speed (compare_labelling.py) with each variant's regression
    s = splits["forward"]
    slow = (s.test["later_kbps"].to_numpy(float) < thr)
    lab = []
    for v, p in preds["forward"].items():
        for key in ("reg_raw", "reg_cal"):
            fl = np.expm1(p[key]) < thr
            lab.append({"variant": v, "rule": f"{key} < 10 Mb/s", "flagged": int(fl.sum()),
                        "precision": (fl & slow).sum() / max(fl.sum(), 1), "recall": (fl & slow).sum() / slow.sum()})
    lab = pd.DataFrame(lab)
    print("\nForward split: labelling by predicted speed < 10 Mb/s with each variant's regression:")
    print(lab.round(3).to_string(index=False))
    lab.to_csv(proc / f"backtest_methods_labelling{sfx}.csv", index=False)
    print("\nDifference vs current (paired bootstrap over spatial blocks, 95% CI):")
    print(ci.round(3).to_string(index=False))
    ci.to_csv(proc / f"backtest_methods_ci{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
