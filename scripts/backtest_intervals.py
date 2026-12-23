"""P10–P90 speed intervals for blind spots: do they hold their 80% once the hex gets measured?

Same splits as backtest_methods.py (src/gapmap/backtest.py): train on year Y, test on the blind
spots of Y measured in Y + 1. LightGBM quantile models (alpha 0.1 / 0.9, production features,
weights log1p(tests)) give a raw interval; conformal margins (CQR, methods.conformal_margin)
widen it to 80% coverage. Learned on:
  raw                      no margin
  cqr training oof         the prototype's setting: margin from spatial-OOF quantiles of the
                           training hexes (measured hexes of the same year, res-4 blocks)
  cqr blind spots          margin from the BACKTEST blind spots (2024 -> 2025), applied to the
                           forward split (2025 -> 2026); symmetric and asymmetric
  point ± residuals        constant-width interval around the raw regression from the backtest
                           blind spots' residual quantiles (no quantile model)
The blind-spot variants can only be scored on the forward split (the backtest is their training set).

Usage:  python scripts/backtest_intervals.py [--res 8]
Writes: data/processed/backtest_intervals{sfx}.csv (+ _groups: coverage by group, forward split)
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from gapmap.backtest import fit_lgbm_params, make_split, predict
from gapmap.config import load_config, resolution_args
from gapmap.methods import conformal_margin
from gapmap.model import spatial_groups, training_label

COVERAGE = 0.8
ALPHAS = (0.1, 0.9)


def quantile_models(X, y, w, params):
    return [lgb.LGBMRegressor(**{**params, "objective": "quantile", "alpha": a}, verbose=-1).fit(X, y, sample_weight=w)
            for a in ALPHAS]


def quantiles(split, feats, params, cfg):
    """(test lo, test hi, training-OOF lo, hi, y) in log1p(kbps)."""
    kbps, tests = training_label(split.train, "fixed")
    X, y, w = split.train[feats], np.log1p(kbps.to_numpy(float)), np.log1p(tests.to_numpy(float))
    lo, hi = (m.predict(split.test[feats]) for m in quantile_models(X, y, w, params))
    groups = spatial_groups(split.train["h3"], cfg["grid"]["cv_block_resolution"])
    o_lo, o_hi = np.empty(len(y)), np.empty(len(y))
    for tr, te in GroupKFold(n_splits=cfg["model"]["n_splits"]).split(X, groups=groups):
        m_lo, m_hi = quantile_models(X.iloc[tr], y[tr], w[tr], params)
        o_lo[te], o_hi[te] = m_lo.predict(X.iloc[te]), m_hi.predict(X.iloc[te])
    return lo, hi, o_lo, o_hi, y


def score(y, lo, hi, slow_kbps: float) -> dict:
    """Coverage, misses, width and the interval (Winkler) score for an 80% interval."""
    a = 1 - COVERAGE
    below, above = y < lo, y > hi
    width = hi - lo
    ws = width + (2 / a) * np.maximum(lo - y, 0) + (2 / a) * np.maximum(y - hi, 0)
    cov = 1 - (below | above).mean()
    return {"n": len(y), "coverage": cov, "cov_se": np.sqrt(cov * (1 - cov) / len(y)),
            "below_lo": below.mean(), "above_hi": above.mean(), "width_log": width.mean(),
            "median_hi_over_lo": float(np.median(np.expm1(hi) / np.maximum(np.expm1(lo), 1.0))),
            "interval_score": ws.mean(),
            "lo_below_10": (np.expm1(lo) < slow_kbps).mean(), "hi_below_10": (np.expm1(hi) < slow_kbps).mean()}


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg)
    inter, proc = cfg["paths"]["interim"], cfg["paths"]["processed"]
    thr, year = cfg["labels"]["underserved_kbps"], cfg["ookla"]["year"]
    bt_year = cfg.get("signals", {}).get("calibration_backtest_year") or year - 1
    feats, params = list(cfg["model"]["features"]), fit_lgbm_params(cfg)
    static = pd.read_parquet(proc / f"features_r{res}.parquet")
    ann = lambda y: pd.read_parquet(inter / f"ookla_fixed_{y}_r{res}.parquet", columns=["h3", "download_kbps", "tests"])
    splits = {"backtest": make_split(static, inter, res, bt_year, ann(bt_year + 1), cfg),
              "forward": make_split(static, inter, res, year, ann(year + 1), cfg)}

    q, ivals = {}, {k: {} for k in splits}
    for k, s in splits.items():
        print(f"{k}: quantile models + spatial OOF ...", flush=True)
        lo, hi, o_lo, o_hi, y_tr = quantiles(s, feats, params, cfg)
        point = predict(s, feats, params, thr)["reg_raw"]
        m_oof = conformal_margin(y_tr, o_lo, o_hi, COVERAGE)
        oof_cov = np.mean((y_tr >= o_lo) & (y_tr <= o_hi))
        print(f"  training-hex OOF coverage of the raw interval {oof_cov:.3f}; CQR margin {m_oof:.3f} log", flush=True)
        q[k] = dict(lo=lo, hi=hi, point=point, y=np.log1p(s.test["later_kbps"].to_numpy(float)))
        ivals[k]["raw"] = (lo, hi)
        ivals[k]["cqr training oof"] = (lo - m_oof, hi + m_oof)

    b, f = q["backtest"], q["forward"]
    m = conformal_margin(b["y"], b["lo"], b["hi"], COVERAGE)
    m_lo, m_hi = conformal_margin(b["y"], b["lo"], b["hi"], COVERAGE, asymmetric=True)
    r = b["y"] - b["point"]
    n = len(r)
    r_lo = np.quantile(r, np.floor((1 - COVERAGE) / 2 * (n + 1)) / n, method="lower")
    r_hi = np.quantile(r, min(1.0, np.ceil((1 + COVERAGE) / 2 * (n + 1)) / n), method="higher")
    print(f"backtest blind spots: symmetric margin {m:.3f}; asymmetric lower {m_lo:.3f}, upper {m_hi:.3f}; "
          f"residual quantiles [{r_lo:.3f}, {r_hi:.3f}] log", flush=True)
    ivals["forward"]["cqr blind spots"] = (f["lo"] - m, f["hi"] + m)
    ivals["forward"]["cqr blind spots asym"] = (f["lo"] - m_lo, f["hi"] + m_hi)
    ivals["forward"]["point ± residuals"] = (f["point"] + r_lo, f["point"] + r_hi)

    rows = [{"split": k, "method": name, **score(q[k]["y"], lo, hi, thr)}
            for k in ivals for name, (lo, hi) in ivals[k].items()]
    report = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n", report.round(3).to_string(index=False))
    report.to_csv(proc / f"backtest_intervals{sfx}.csv", index=False)

    # forward coverage by group: own / prior tests, slow in 2026, population
    t = splits["forward"].test
    has = (t["own_tests"].fillna(0) > 0) | (t["prior_tests"].fillna(0) > 0)
    slow = t["later_kbps"].to_numpy(float) < thr
    groups = {"all": np.ones(len(t), bool), "own or prior tests": has.to_numpy(), "neither": ~has.to_numpy(),
              "slow in later year": slow, "not slow": ~slow}
    g = []
    for name, (lo, hi) in ivals["forward"].items():
        for gn, mask in groups.items():
            y = f["y"][mask]
            g.append({"method": name, "group": gn, "n": int(mask.sum()),
                      "coverage": np.mean((y >= lo[mask]) & (y <= hi[mask])),
                      "below_lo": np.mean(y < lo[mask]), "above_hi": np.mean(y > hi[mask]),
                      "width_log": np.mean(hi[mask] - lo[mask])})
    g = pd.DataFrame(g)
    print("\nForward split, coverage by group:")
    print(g.round(3).to_string(index=False))
    g.to_csv(proc / f"backtest_intervals_groups{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
