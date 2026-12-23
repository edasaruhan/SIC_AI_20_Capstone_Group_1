"""Direct 'below 10 Mb/s?' classifier with spatial CV.

Regression models predict towards the average and almost never predict the rare slow
hexes. A classifier with class weighting is trained on the yes/no question instead, and
its decision threshold is chosen on out-of-fold predictions.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold


def oof_probabilities(X: pd.DataFrame, y: pd.Series, groups, params: dict, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold P(slow) under spatial block CV. Class imbalance handled with is_unbalance."""
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = lgb.LGBMClassifier(**params, is_unbalance=True, verbose=-1)
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def pick_threshold(y, p, beta: float = 1.0) -> float:
    """Threshold that maximises the F-beta score on out-of-fold predictions.

    beta = 1 balances precision and recall; beta > 1 favours finding more slow hexes
    (recall), beta < 1 favours fewer false alarms (precision).
    """
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]                     # last point has no threshold
    b2 = beta ** 2
    f = (1 + b2) * prec * rec / np.clip(b2 * prec + rec, 1e-12, None)
    return float(thr[np.argmax(f)])


def classification_metrics(y, p, threshold: float) -> dict:
    y, p = np.asarray(y).astype(bool), np.asarray(p)
    pred = p >= threshold
    tp = int((y & pred).sum())
    return {
        "n": len(y), "positives": int(y.sum()),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),          # baseline = share of positives
        "threshold": threshold,
        "recall": tp / y.sum() if y.sum() else float("nan"),
        "precision": tp / pred.sum() if pred.sum() else float("nan"),
        "flagged": int(pred.sum()),
    }


def fit_classifier(X: pd.DataFrame, y: pd.Series, params: dict) -> lgb.LGBMClassifier:
    m = lgb.LGBMClassifier(**params, is_unbalance=True, verbose=-1)
    m.fit(X, y)
    return m


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(p, y) -> dict:
    """Platt scaling: P(slow | score) = sigmoid(a + b * logit(score)), fitted by maximum likelihood.
    Monotone, so ranks and bands do not change; only the 0–1 values become probabilities."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6).fit(_logit(p)[:, None], np.asarray(y, int))
    return {"a": float(m.intercept_[0]), "b": float(m.coef_[0, 0])}


def apply_platt(p, cal: dict | None) -> np.ndarray:
    if not cal:
        return np.asarray(p, float)
    return 1.0 / (1.0 + np.exp(-(cal["a"] + cal["b"] * _logit(p))))


def expected_calibration_error(y, q, bins: int = 10) -> float:
    """Mean |observed share − mean predicted| over equal-count bins, weighted by bin size."""
    y, q = np.asarray(y, float), np.asarray(q, float)
    edges = np.quantile(q, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - q[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def sparse_mask(population, population_k1, measured, max_people: float | None = 15,
                max_people_k1: float | None = 100) -> np.ndarray:
    """Unmeasured inhabited hexes with very few people and an almost empty neighbourhood
    ("sparse"): population in [1, max_people] and population_k1 (hex + 6 neighbours) < max_people_k1.
    They stay in population totals but are left out of risk bands, zones and KPIs: 56% of inhabited
    hexes have <= 15 people (1.2% of people) yet they filled 75% of the high band. The neighbour
    condition keeps hexes where a hex border cuts through a village. None disables the rule."""
    pop = np.asarray(population, float)
    out = np.zeros(len(pop), dtype=bool)
    if max_people is None:
        return out
    k1 = np.asarray(population_k1, float)
    out = ~np.asarray(measured, bool) & (pop >= 1) & (pop <= max_people)
    if max_people_k1 is not None:
        out &= k1 < max_people_k1
    return out


def risk_bands(p: pd.Series, mask, high: float = 0.10, medium: float = 0.20) -> pd.Series:
    """Relative risk bands among the rows in `mask`: top `high` share -> 'high', next `medium` -> 'medium',
    rest -> 'low'. Rows outside the mask get ''. Bands are relative ranks, not calibrated probabilities."""
    p = pd.Series(p).reset_index(drop=True)
    mask = np.asarray(mask)
    out = pd.Series("", index=p.index, dtype=object)
    if mask.sum() == 0:
        return out
    r = p[mask].rank(pct=True, method="first")
    out[mask] = np.where(r > 1 - high, "high", np.where(r > 1 - high - medium, "medium", "low"))
    return out
