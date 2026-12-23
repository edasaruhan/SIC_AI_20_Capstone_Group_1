"""SHAP explanations turned into plain-language reasons."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from .features import FEATURE_LABELS


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    return shap.TreeExplainer(model).shap_values(X)


def top_reasons(X_row: pd.Series, shap_row: np.ndarray, k: int = 3) -> list[dict]:
    """The k features that pushed predicted speed DOWN the most (most negative SHAP)."""
    order = np.argsort(shap_row)[:k]
    out = []
    for i in order:
        name = X_row.index[i]
        out.append({
            "feature": name,
            "label": FEATURE_LABELS.get(name, name),
            "value": float(X_row.iloc[i]),
            "shap": float(shap_row[i]),
        })
    return out
