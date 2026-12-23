"""Target labels: underserved / served / unmeasured."""
from __future__ import annotations

import pandas as pd


def label_hexes(speed: pd.DataFrame, threshold_kbps: float = 10_000, min_tests: int = 5) -> pd.DataFrame:
    """Add `status` ∈ {underserved, served, unmeasured} and a binary `underserved` column.

    Hexes with fewer than `min_tests` tests are 'unmeasured' – the model fills these in.
    """
    out = speed.copy()
    measured = out["tests"] >= min_tests
    out["status"] = "unmeasured"
    out.loc[measured & (out["download_kbps"] < threshold_kbps), "status"] = "underserved"
    out.loc[measured & (out["download_kbps"] >= threshold_kbps), "status"] = "served"
    out["underserved"] = (out["status"] == "underserved").astype("Int8")
    out.loc[~measured, "underserved"] = pd.NA
    return out
