"""Feature engineering on the H3 grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_R_KM = 6371.0088


def _tree(lat, lon) -> BallTree:
    return BallTree(np.radians(np.c_[lat, lon]), metric="haversine")


def nearest_site_km(grid: pd.DataFrame, sites: pd.DataFrame) -> np.ndarray:
    """Great-circle distance (km) from each hex centre to the nearest site."""
    if sites.empty:
        return np.full(len(grid), np.nan)
    dist, _ = _tree(sites["lat"], sites["lon"]).query(np.radians(grid[["lat", "lon"]].to_numpy()), k=1)
    return dist[:, 0] * EARTH_R_KM


def sites_within_km(grid: pd.DataFrame, sites: pd.DataFrame, radius_km: float) -> np.ndarray:
    if sites.empty:
        return np.zeros(len(grid), dtype=int)
    return _tree(sites["lat"], sites["lon"]).query_radius(
        np.radians(grid[["lat", "lon"]].to_numpy()), r=radius_km / EARTH_R_KM, count_only=True)


def cell_site_features(grid: pd.DataFrame, cells: pd.DataFrame, radius_km: float = 5) -> pd.DataFrame:
    """Distance-to-site and site-count features, overall, per radio and per operator."""
    out = pd.DataFrame({"h3": grid["h3"]})
    out["dist_any_km"] = nearest_site_km(grid, cells)
    out[f"sites_{radius_km:g}km"] = sites_within_km(grid, cells, radius_km)
    for radio in ["LTE", "NR"]:
        out[f"dist_{radio.lower()}_km"] = nearest_site_km(grid, cells[cells["radio"] == radio])
    if "operator" in cells:
        for op, sub in cells.groupby("operator"):
            key = op.lower().replace(" ", "_").replace("ü", "u")
            out[f"dist_{key}_km"] = nearest_site_km(grid, sub)
    return out


# Human-readable names used in SHAP explanations and the PDF report
FEATURE_LABELS = {
    "dist_any_km": "Distance to nearest cell site (km)",
    "dist_lte_km": "Distance to nearest 4G/LTE site (km)",
    "dist_nr_km": "Distance to nearest 5G site (km)",
    "sites_5km": "Cell sites within 5 km",
    "population": "Population in hex",
    "elevation_m": "Mean elevation (m)",
    "slope_deg": "Mean slope (°)",
    "dist_road_km": "Distance to main road (km)",
}
