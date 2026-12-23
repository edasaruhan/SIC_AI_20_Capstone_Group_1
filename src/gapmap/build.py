"""Assemble the model table: one row per H3 cell with features and speed targets."""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd

from .features import cell_site_features


def neighbour_sum(df: pd.DataFrame, col: str, k: int = 1) -> pd.Series:
    """Sum of `col` over each cell and its k-ring neighbours (cells missing from df count as 0)."""
    values = dict(zip(df["h3"], df[col]))
    return pd.Series([sum(values.get(n, 0.0) for n in h3.grid_disk(c, k)) for c in df["h3"]],
                     index=df.index, name=f"{col}_k{k}")


def add_speed(table: pd.DataFrame, speed: pd.DataFrame | None, prefix: str) -> pd.DataFrame:
    """Join one Ookla table (fixed or mobile) with prefixed column names; no tests -> tests = 0."""
    if speed is None:
        return table
    cols = {"download_kbps": f"{prefix}_download_kbps", "upload_kbps": f"{prefix}_upload_kbps",
            "latency_ms": f"{prefix}_latency_ms", "tests": f"{prefix}_tests"}
    out = table.merge(speed[["h3", *cols]].rename(columns=cols), on="h3", how="left")
    out[f"{prefix}_tests"] = out[f"{prefix}_tests"].fillna(0).astype(int)
    return out


def build_feature_table(grid: pd.DataFrame, population: pd.DataFrame, cells: pd.DataFrame,
                        fixed: pd.DataFrame | None = None, mobile: pd.DataFrame | None = None,
                        site_radius_km: float = 5) -> pd.DataFrame:
    """grid: h3, lat, lon, area_km2 · population: h3, population · cells: OpenCelliD rows."""
    t = grid[["h3", "lat", "lon", "area_km2"]].merge(population[["h3", "population"]], on="h3", how="left")
    t["population"] = t["population"].fillna(0.0)
    t["pop_density_km2"] = t["population"] / t["area_km2"]
    t["log_population"] = np.log1p(t["population"])
    t["population_k1"] = neighbour_sum(t, "population", 1)
    t = t.merge(cell_site_features(t, cells, site_radius_km), on="h3", how="left")
    t = add_speed(t, fixed, "fixed")
    t = add_speed(t, mobile, "mobile")
    return t
