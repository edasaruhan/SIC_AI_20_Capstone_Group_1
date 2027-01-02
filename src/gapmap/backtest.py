"""Choosing features without peeking at the newest year.

Two splits, both "train on year Y, predict the blind spots of Y that get measured in Y + 1":
  backtest – Y = config year − 1 (e.g. 2024 -> 2025). Feature decisions are made HERE.
  forward  – Y = config year (2025 -> 2026). Only to confirm a decision, never to make one:
             choosing on it would fit the variant to the 5,666 test hexes.
The training rows, labels, signals and calibration are built exactly as in the pipeline
(forward.add_year_signals, model.training_label, forward.fit_calibration). The forward split's
regression is calibrated with a line learned on the backtest split, as train_model.py does; the
backtest split's regression can only be scored raw (no earlier backtest to learn a line from).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

from .classify import fit_classifier
from .forward import add_year_signals, apply_calibration, fit_calibration, national_level, with_year
from .model import fit, resampler, training_label

# extra per-year columns for candidate features: f(table, inter, res, year, cfg) -> table
Builder = Callable[[pd.DataFrame, Path, int, int, dict], pd.DataFrame]


@dataclass
class Split:
    name: str
    train_year: int
    train: pd.DataFrame      # rows with >= min_tests_train tests in train_year, label_kbps / label_tests
    test: pd.DataFrame       # blind spots of train_year with >= min_tests tests in the next year: later_kbps
    level: float             # national median log1p speed of train_year (calibration reference)
    sparse: pd.DataFrame | None = None   # rows with 1..min_tests-1 tests in train_year (method tests)
    kept: pd.DataFrame | None = None     # rows of make_split(keep=...) with < min_tests_train tests


def make_split(static: pd.DataFrame, inter: Path, res: int, train_year: int, later: pd.DataFrame,
               cfg: dict, builders: list[Builder] = (), name: str | None = None, keep=()) -> Split:
    """static: the feature table (any year's fixed columns; they are replaced by train_year's).
    later: annual table (h3, download_kbps, tests) of train_year + 1.
    keep: extra h3 ids carried through (with signals) even without tests in train_year (`Split.kept`)."""
    mc, m = cfg["model"], cfg["labels"]["min_tests"]
    annual = pd.read_parquet(inter / f"ookla_fixed_{train_year}_r{res}.parquet")
    t = with_year(static, annual)
    later = later[["h3", "download_kbps", "tests"]].rename(columns={"download_kbps": "later_kbps",
                                                                    "tests": "later_tests"})
    t = t.merge(later, on="h3", how="left")
    is_test = ((t["fixed_tests"] < m) & (t["population"] >= 1) & (t["later_tests"].fillna(0) >= m))
    # only measured hexes (neighbour sources, training rows) and test rows are needed
    keep = set(keep)
    t = t[(t["fixed_tests"] > 0) | is_test | t["h3"].isin(keep)].reset_index(drop=True)
    t = add_year_signals(t, inter, res, train_year, cfg)
    for b in builders:
        t = b(t, inter, res, train_year, cfg)
    is_test = ((t["fixed_tests"] < m) & (t["population"] >= 1) & (t["later_tests"].fillna(0) >= m)).to_numpy()
    train = t[(t["fixed_tests"] >= mc["min_tests_train"]).to_numpy()].reset_index(drop=True)
    level = national_level(annual["download_kbps"], annual["tests"], m)
    sparse = t[((t["fixed_tests"] > 0) & (t["fixed_tests"] < mc["min_tests_train"])).to_numpy()]
    kept = t[(t["h3"].isin(keep) & (t["fixed_tests"] < mc["min_tests_train"])).to_numpy()]
    return Split(name or f"{train_year}->{train_year + 1}", train_year, train,
                 t[is_test].reset_index(drop=True), level, sparse.reset_index(drop=True),
                 kept.reset_index(drop=True))


def predict(split: Split, feats: list[str], params: dict, thr: float) -> dict:
    """Raw regression (log1p kbps) and classifier P(slow) for the split's test hexes."""
    kbps, tests = training_label(split.train, "fixed")
    reg = fit(split.train[feats], np.log1p(kbps), params, np.log1p(tests))
    clf = fit_classifier(split.train[feats], (kbps < thr).astype(int), params)
    return {"reg_raw": reg.predict(split.test[feats]), "p_slow": clf.predict_proba(split.test[feats])[:, 1]}


def metrics(split: Split, pred: dict, thr: float, cal: dict | None = None) -> dict:
    y = np.log1p(split.test["later_kbps"].to_numpy(float))
    slow = (split.test["later_kbps"].to_numpy(float) < thr).astype(int)
    raw = pred["reg_raw"]
    out = {"n": len(y), "r2_raw": r2_score(y, raw), "corr2": float(np.corrcoef(y, raw)[0, 1] ** 2),
           "bias_raw": float(np.mean(raw - y)),
           "roc_auc": roc_auc_score(slow, pred["p_slow"]), "pr_auc": average_precision_score(slow, pred["p_slow"])}
    if cal is not None:
        out["r2_calibrated"] = r2_score(y, apply_calibration(raw, split.level, cal))
    return out


def calibration_from(split: Split, pred: dict) -> dict:
    """Calibration line learned on a (backtest) split's predictions."""
    y = np.log1p(split.test["later_kbps"].to_numpy(float))
    return fit_calibration(pred["reg_raw"], y, split.level)


def paired_bootstrap(y, preds: dict[str, np.ndarray], metric, reference: str, n_boot: int = 1000,
                     seed: int = 42, level: float = 0.95, groups=None) -> pd.DataFrame:
    """95% CI of metric(name) − metric(reference) over the same resamples of the test hexes (rows, or
    whole spatial blocks with `groups`, see model.resampler).
    metric(y, p) -> float, e.g. sklearn's r2_score or roc_auc_score."""
    y = np.asarray(y)
    draw = resampler(len(y), groups, seed)
    diffs = {k: [] for k in preds if k != reference}
    for _ in range(n_boot):
        idx = draw()
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        ref = metric(yb, preds[reference][idx])
        for k in diffs:
            diffs[k].append(metric(yb, preds[k][idx]) - ref)
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return pd.DataFrame({k: {"diff": metric(y, preds[k]) - metric(y, preds[reference]),
                             "ci_low": float(np.percentile(v, lo)), "ci_high": float(np.percentile(v, hi))}
                         for k, v in diffs.items()}).T


def fit_lgbm_params(cfg: dict, **override) -> dict:
    return {**cfg["model"]["lgbm_params"], "random_state": cfg["model"]["random_state"], **override}

