"""Forward use of the speed regression: measurement signals for any year, and a calibration that
turns "speed like the training year's measured hexes" into "speed a blind spot shows once measured
in the following year".

Why a calibration: the national level rises fast (median of hexes with >= 5 fixed tests: 2023
29 Mb/s, 2024 35, 2025 48, 2026 75) and the blind spots that get measured a year later are not a
random sample. The raw model was 0.22–0.29 log too low on the next year (forward test 2026).
The fix is learned from history only: train the same model one year earlier (backtest, e.g.
2024 -> 2025), regress the next year's speed on its predictions, both relative to the training
year's national level, and apply that line to the current model:
    pred = level + a + b * (raw - level)
Forward test 2026 (Dec 2026): R² 0.226 -> 0.283 with this calibration (2024 -> 2025 backtest);
with the regression stack (methods.SpeedStack) 0.241 -> 0.291.
It assumes next year's rise is like last year's; it raises the median absolute error in Mb/s
(predictions move up) while lowering the squared log error.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .signals import add_signal_features


def national_level(kbps, tests, min_tests: int = 5) -> float:
    """Median log1p(kbps) of hexes with >= min_tests tests (the year's national speed level)."""
    kbps, tests = np.asarray(kbps, float), np.nan_to_num(np.asarray(tests, float))
    return float(np.median(np.log1p(kbps[tests >= min_tests])))


def fit_calibration(pred_log, y_log, level: float) -> dict:
    """Least-squares line y - level = a + b * (pred - level)."""
    x, y = np.asarray(pred_log, float) - level, np.asarray(y_log, float) - level
    b, a = np.polyfit(x, y, 1)
    return {"a": float(a), "b": float(b)}


def apply_calibration(pred_log, level: float, cal: dict | None) -> np.ndarray:
    pred_log = np.asarray(pred_log, float)
    if not cal:
        return pred_log
    return level + cal["a"] + cal["b"] * (pred_log - level)


def year_files(inter: Path, year: int, res: int) -> list[pd.DataFrame]:
    """Quarterly fixed tables of one year that exist (ookla_fixed_{year}q{1..4}_r{res})."""
    return [pd.read_parquet(p) for q in (1, 2, 3, 4)
            if (p := inter / f"ookla_fixed_{year}q{q}_r{res}.parquet").exists()]


def add_year_signals(table: pd.DataFrame, inter: Path, res: int, year: int, cfg: dict) -> pd.DataFrame:
    """Measurement signals of `year` (own sparse tests, prior years before `year`, neighbours) as
    configured in config.yaml `signals`. `table` must hold that year's fixed_download_kbps /
    fixed_tests (the neighbour sources and the training mask)."""
    sig = cfg.get("signals", {})
    prior_years = [y for y in sig.get("prior_years", []) if y < year]
    priors = [pd.read_parquet(p) for y in prior_years
              if (p := inter / f"ookla_fixed_{y}_r{res}.parquet").exists()]
    prior_q = [q for y in prior_years for q in year_files(inter, y, res)] if sig.get("sparse_prior_training") else None
    return add_signal_features(table, year_files(inter, year, res), priors, cfg["labels"]["min_tests"],
                               cfg["model"]["random_state"], prior_quarters=prior_q,
                               neighbour_rings=sig.get("neighbour_rings", ()),
                               slow_kbps=cfg["labels"]["underserved_kbps"])


def with_year(table: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    """Replace the fixed_* speed columns by another year's annual table (h3, download_kbps, tests
    and, if present, upload_kbps / latency_ms)."""
    cols = [c for c in ("download_kbps", "upload_kbps", "latency_ms", "tests") if c in annual]
    t = table.drop(columns=[f"fixed_{c}" for c in cols if f"fixed_{c}" in table])
    a = annual[["h3", *cols]].rename(columns={c: f"fixed_{c}" for c in cols})
    t = t.merge(a, on="h3", how="left")
    t["fixed_tests"] = t["fixed_tests"].fillna(0)
    return t
