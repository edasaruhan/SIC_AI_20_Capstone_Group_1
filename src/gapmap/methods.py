"""Training methods from the team's second prototype (github.com/brkevrn/GapMap-Turkiye, MIT),
adapted to this pipeline so they can be tested on the backtest / forward splits
(scripts/backtest_methods.py). None of them is used in production until it passes that test.

- inverse_propensity_weights: stabilised IPW, (P(measured) / p(x))^power, clipped, mean 1
  (calibration.inverse_propensity_weights there).
- sampling_kappa / precision_weights: Empirical-Bayes (Fay-Herriot) variance ratio
  kappa = sigma²_within / sigma²_between from the test-count buckets, weight n / (n + kappa)
  (calibration.estimate_sampling_variance_kappa / combined_ipw_precision_weights there).
- LocalMaternKriging: local simple kriging of residuals with a Matérn-3/2 covariance
  (kriging.py there).
- simplex_weights: non-negative weights summing to 1 for stacking OOF predictions
  (ensemble.fit_simplex_meta_weights there).
- recency_panel: recency-weighted pooling of 8 quarters with the older year scaled to the newer
  year's speed level (ookla.combine_periods_recency + QUARTER_WEIGHTS there).
- conformal_margin: split-conformal margin of a P10–P90 quantile interval (CQR, Romano,
  Patterson & Candès 2019; calibration.conformal_quantile_margin there), plus an asymmetric
  variant (separate lower / upper margins).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
from scipy.spatial import cKDTree

EARTH_R_KM = 6371.0088


def inverse_propensity_weights(X_all, is_measured, power: float = 0.65, min_weight: float = 0.25,
                               max_weight: float = 10.0, seed: int = 42) -> tuple[np.ndarray, dict]:
    """Weights for the measured rows of X_all (static features only, no speed columns)."""
    meas = np.asarray(is_measured, bool)
    clf = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=15, max_depth=4,
                             min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             reg_alpha=2.0, reg_lambda=10.0, random_state=seed, verbose=-1)
    clf.fit(X_all, meas.astype(int))
    p = np.clip(clf.predict_proba(X_all)[:, 1], 0.005, 0.995)
    w = np.clip((meas.mean() / p[meas]) ** power, min_weight, max_weight)
    w = w / w.mean()
    return w, {"ess_ratio": float(w.sum() ** 2 / np.sum(w ** 2) / len(w)), "w_max": float(w.max())}


def sampling_kappa(y_log, n_tests, min_kappa: float = 1.5, max_kappa: float = 12.0) -> float:
    """Var(y | test-count bucket) = sigma²_between + sigma²_within · E[1/n]  ->  kappa = within / between."""
    y, n = np.asarray(y_log, float), np.asarray(n_tests, float)
    ok = np.isfinite(y) & (n >= 1)
    y, n = y[ok], n[ok]
    edges = [1, 2, 5, 10, 25, 60, 150, 1e9]
    x, v, w = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (n >= lo) & (n < hi)
        if m.sum() >= 30:
            x.append(np.mean(1 / n[m]))
            v.append(np.var(y[m]))
            w.append(np.sqrt(m.sum()))
    if len(x) < 3:
        return 4.0
    x, v, w = map(np.asarray, (x, v, w))
    xb, vb = np.average(x, weights=w), np.average(v, weights=w)
    slope = max(np.sum(w * (x - xb) * (v - vb)) / max(np.sum(w * (x - xb) ** 2), 1e-12), 0.0)
    between = max(vb - slope * xb, v.min() * 0.5, 1e-4)
    return float(np.clip(slope / between, min_kappa, max_kappa))


def precision_weights(n_tests, kappa: float) -> np.ndarray:
    n = np.maximum(np.asarray(n_tests, float), 1.0)
    return n / (n + kappa)


def project_km(lat, lon, ref_lat: float | None = None) -> tuple[np.ndarray, float]:
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    ref = float(np.mean(lat)) if ref_lat is None else ref_lat
    return np.column_stack([np.radians(lon) * np.cos(np.radians(ref)) * EARTH_R_KM,
                            np.radians(lat) * EARTH_R_KM]), ref


def matern32(d, sill: float, range_km: float):
    s = np.sqrt(3.0) * np.maximum(d, 0.0) / max(range_km, 1e-3)
    return sill * (1.0 + s) * np.exp(-s)


def fit_variogram(xy: np.ndarray, res: np.ndarray, max_dist_km: float = 35.0, n_bins: int = 14,
                  max_samples: int = 6000, seed: int = 42) -> tuple[float, float, float]:
    """(nugget, sill, range_km) of a Matérn-3/2 semivariogram fitted to residual pairs
    (16 nearest neighbours of up to max_samples points)."""
    tot = float(np.var(res))
    rng = np.random.default_rng(seed)
    if len(xy) > max_samples:
        i = rng.choice(len(xy), max_samples, replace=False)
        xy, res = xy[i], res[i]
    d, nb = cKDTree(xy).query(xy, k=17)
    d, gi = d[:, 1:].ravel(), 0.5 * (np.repeat(res, 16) - res[nb[:, 1:].ravel()]) ** 2
    keep = (d > 0.05) & (d <= max_dist_km)
    d, gi = d[keep], gi[keep]
    edges = np.linspace(0, max_dist_km, n_bins + 1)
    h, g, w = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() >= 15:
            h.append(d[m].mean()); g.append(gi[m].mean()); w.append(np.sqrt(m.sum()))
    if len(h) < 4:
        return 0.7 * tot, 0.3 * tot, 8.0
    f = lambda hh, nug, sill, r: nug + sill - matern32(hh, sill, r)
    try:
        (nug, sill, r), _ = curve_fit(f, np.array(h), np.array(g), p0=[0.5 * tot, 0.5 * tot, 8.0],
                                      sigma=1 / np.maximum(w, 1), maxfev=3000,
                                      bounds=([0.05 * tot, 0, 1.5], [1.5 * tot, 1.5 * tot, max(1.2 * max_dist_km, 25)]))
    except (RuntimeError, ValueError):
        nug, sill, r = 0.7 * tot, 0.3 * tot, 8.0
    return float(nug), float(sill), float(r)


class LocalMaternKriging:
    """Simple kriging (mean-centred residuals) from the k nearest measured points."""

    def __init__(self, k: int = 16):
        self.k = k

    def fit(self, lat, lon, residuals):
        r = np.asarray(residuals, float)
        self.xy, self.ref = project_km(lat, lon)
        self.mean = float(r.mean())
        self.res = r - self.mean
        self.tree = cKDTree(self.xy)
        self.nugget, self.sill, self.range_km = fit_variogram(self.xy, self.res)
        return self

    def predict(self, lat, lon, batch: int = 4096) -> np.ndarray:
        q, _ = project_km(lat, lon, self.ref)
        out = np.zeros(len(q))
        if self.sill <= 1e-6:
            return out
        cutoff = max(3.5 * self.range_km, 20.0)
        eye = np.eye(self.k)[None]
        for s in range(0, len(q), batch):
            d, idx = self.tree.query(q[s:s + batch], k=self.k)
            act = d[:, 0] <= cutoff
            if not act.any():
                continue
            nb = self.xy[idx[act]]
            pd_ = np.sqrt(((nb[:, :, None, :] - nb[:, None, :, :]) ** 2).sum(-1))
            K = matern32(pd_, self.sill, self.range_km) + max(self.nugget, 1e-5) * eye
            c = np.where(d[act] <= cutoff, matern32(d[act], self.sill, self.range_km), 0.0)
            w = np.linalg.solve(K, c[:, :, None])[:, :, 0]
            block = out[s:s + batch]
            block[act] = (w * self.res[idx[act]]).sum(1)
        return out


def simplex_weights(preds: dict[str, np.ndarray], y, l2: float = 1e-3) -> dict[str, float]:
    """w >= 0, sum(w) = 1, minimising mean squared error of sum_k w_k · pred_k (+ small ridge to 1/k)."""
    names = list(preds)
    M, y = np.column_stack([preds[k] for k in names]), np.asarray(y, float)
    k = len(names)
    loss = lambda w: float(np.mean((y - M @ w) ** 2) + l2 * np.sum((w - 1 / k) ** 2))
    r = minimize(loss, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    w = np.clip(r.x if r.success else np.full(k, 1 / k), 0, 1)
    return dict(zip(names, w / w.sum()))


class SpeedStack:
    """Regression stack: LightGBM + XGBoost + CatBoost on log1p(kbps), combined with simplex
    weights learned on spatial out-of-fold predictions (adopted Dec 2026: forward 2026 R²
    0.283 -> 0.291, +0.008 [0.002, 0.014], scripts/backtest_methods.py)."""

    def __init__(self, lgb_params: dict, xgb_params: dict, cat_params: dict, seed: int = 42,
                 families=("lgb", "xgb", "cat")):
        self.params = {"lgb": lgb_params, "xgb": xgb_params, "cat": cat_params}
        self.seed, self.families = seed, tuple(families)
        self.models, self.weights, self.oof = {}, {}, {}

    def _new(self, fam: str):
        p = self.params[fam]
        if fam == "lgb":
            return lgb.LGBMRegressor(**{**p, "random_state": self.seed}, verbose=-1)
        if fam == "xgb":
            import xgboost as xgb
            return xgb.XGBRegressor(**p, random_state=self.seed)
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**p, random_seed=self.seed, verbose=0, allow_writing_files=False)

    def fit(self, X, y, sample_weight=None, folds=None):
        """folds: list of (train_idx, test_idx), e.g. spatial GroupKFold. Without folds the weights
        must be set beforehand (self.weights)."""
        y = np.asarray(y, float)
        w = None if sample_weight is None else np.asarray(sample_weight, float)
        if folds is not None:
            for fam in self.families:
                o = np.empty(len(y))
                for tr, te in folds:
                    o[te] = self._new(fam).fit(X.iloc[tr], y[tr], sample_weight=None if w is None else w[tr]).predict(X.iloc[te])
                self.oof[fam] = o
            self.weights = simplex_weights(self.oof, y)
        for fam in self.families:
            self.models[fam] = self._new(fam).fit(X, y, sample_weight=w)
        return self

    def oof_prediction(self) -> np.ndarray:
        return sum(self.weights[f] * self.oof[f] for f in self.families)

    def predict(self, X) -> np.ndarray:
        return sum(self.weights[f] * self.models[f].predict(X) for f in self.families)


# the prototype's quarter weights: newest quarter 1.0, the older year about half
RECENCY_WEIGHTS = {(0, 4): 1.00, (0, 3): 0.90, (0, 2): 0.80, (0, 1): 0.72,
                   (1, 4): 0.45, (1, 3): 0.38, (1, 2): 0.32, (1, 1): 0.27}


def recency_panel(quarters: list[tuple[pd.DataFrame, float]], recent: pd.DataFrame, min_tests: int = 5,
                  drift_max_weight: float = 0.65, min_overlap: int = 20) -> pd.DataFrame:
    """Pool quarterly per-hex tables (h3, download_kbps, tests) with weight tests · recency.

    Quarters with recency <= drift_max_weight (the older year) are scaled to the recent year's
    level: factor = median(recent / quarter) over hexes with >= min_tests tests in both, clipped
    to [0.5, 3]. Returns h3, download_kbps, tests (raw count over all quarters), tests_eff
    (sum of tests · recency), tests_recent, drift (applied factor, 1 for recent quarters);
    attrs["drift_factors"] = the factor of each quarter.
    Hexes with >= min_tests recent tests keep the recent value exactly.
    """
    ref = recent.loc[recent["tests"] >= min_tests, ["h3", "download_kbps"]].rename(columns={"download_kbps": "ref"})
    parts, factors = [], []
    for q, rw in quarters:
        q = q.loc[q["tests"] > 0, ["h3", "download_kbps", "tests"]]
        factor = 1.0
        if rw <= drift_max_weight:
            ov = q[q["tests"] >= min_tests].merge(ref, on="h3")
            ov = ov[(ov["download_kbps"] > 0) & (ov["ref"] > 0)]
            if len(ov) >= min_overlap:
                factor = float(np.clip(np.median(ov["ref"] / ov["download_kbps"]), 0.5, 3.0))
        factors.append(factor)
        w = q["tests"].to_numpy(float) * rw
        parts.append(pd.DataFrame({"h3": q["h3"].to_numpy(), "w": w,
                                   "wd": w * q["download_kbps"].to_numpy(float) * factor,
                                   "tests": q["tests"].to_numpy(float), "drift_w": w * factor}))
    agg = pd.concat(parts, ignore_index=True).groupby("h3", as_index=False).sum()
    out = pd.DataFrame({"h3": agg["h3"], "download_kbps": agg["wd"] / agg["w"], "tests": agg["tests"],
                        "tests_eff": agg["w"], "drift": agg["drift_w"] / agg["w"]})
    rec = recent[["h3", "download_kbps", "tests"]].rename(columns={"download_kbps": "rec_kbps", "tests": "tests_recent"})
    out = out.merge(rec, on="h3", how="left")
    out["tests_recent"] = out["tests_recent"].fillna(0)
    keep = out["tests_recent"] >= min_tests
    out.loc[keep, "download_kbps"] = out.loc[keep, "rec_kbps"]
    out = out.drop(columns="rec_kbps")
    out.attrs["drift_factors"] = factors
    return out


def conformal_margin(y, q_lo, q_hi, coverage: float = 0.8, asymmetric: bool = False):
    """Split-conformal (CQR) margin for the interval [q_lo, q_hi] at the given coverage.

    Symmetric: one margin m, the finite-sample ceil(coverage (n + 1)) / n quantile of
    max(q_lo − y, y − q_hi); the interval [q_lo − m, q_hi + m]. Asymmetric: (m_lo, m_hi), each
    the same quantile at 1 − (1 − coverage) / 2 of q_lo − y and y − q_hi separately (each side
    misses at most half of the allowed share)."""
    y, lo, hi = (np.asarray(a, float) for a in (y, q_lo, q_hi))
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    y, lo, hi = y[ok], lo[ok], hi[ok]
    n = len(y)

    def q(scores, level):
        return float(np.quantile(scores, min(1.0, np.ceil(level * (n + 1)) / n), method="higher"))

    if not asymmetric:
        return q(np.maximum(lo - y, y - hi), coverage)
    side = 1 - (1 - coverage) / 2
    return q(lo - y, side), q(y - hi, side)
