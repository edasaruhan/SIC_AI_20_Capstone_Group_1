"""Context features: distance to towns/cities and province-level BTK statistics."""
from __future__ import annotations

import json
import unicodedata

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

from .features import EARTH_R_KM, _tree

# ---------- distance to settlements (from the WorldPop population per hex) ----------


def distance_to_places(grid: pd.DataFrame, min_population: float) -> np.ndarray:
    """Distance (km) from each hex centre to the nearest hex with >= min_population people."""
    places = grid[grid["population"] >= min_population]
    if places.empty:
        return np.full(len(grid), np.nan)
    dist, _ = _tree(places["lat"], places["lon"]).query(np.radians(grid[["lat", "lon"]].to_numpy()), k=1)
    return dist[:, 0] * EARTH_R_KM


# ---------- provinces ----------

_TR = str.maketrans({"İ": "i", "I": "i", "ı": "i", "Ş": "s", "ş": "s", "Ğ": "g", "ğ": "g",
                     "Ü": "u", "ü": "u", "Ö": "o", "ö": "o", "Ç": "c", "ç": "c", "Â": "a", "â": "a"})
ALIASES = {"icel": "mersin", "afyon": "afyonkarahisar", "kmaras": "kahramanmaras"}


def norm_name(name: str) -> str:
    """'AFYONKARAHİSAR', 'Afyonkarahisar', 'İçel' -> 'afyonkarahisar', 'mersin'."""
    s = str(name).translate(_TR).lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if ch.isalnum())
    return ALIASES.get(s, s)


def load_provinces(geojson_path, name_field: str = "shapeName") -> tuple[list[str], list]:
    with open(geojson_path, encoding="utf-8") as f:
        gj = json.load(f)
    names = [ft["properties"][name_field] for ft in gj["features"]]
    geoms = [shape(ft["geometry"]) for ft in gj["features"]]
    return names, geoms


def assign_province(grid: pd.DataFrame, names: list[str], geoms: list) -> pd.Series:
    """Province name for every hex centre (nearest province for centres just outside, e.g. on the coast)."""
    pts = shapely.points(grid["lon"].to_numpy(), grid["lat"].to_numpy())
    tree = shapely.STRtree(geoms)
    out = np.full(len(grid), -1)
    pi, gi = tree.query(pts, predicate="within")
    out[pi] = gi
    miss = np.where(out < 0)[0]
    if miss.size:
        out[miss] = tree.nearest(pts[miss])
    return pd.Series(np.asarray(names, dtype=object)[out], index=grid.index, name="province")


def province_features(grid: pd.DataFrame, btk: pd.DataFrame) -> pd.DataFrame:
    """Join BTK province statistics to hexes and turn them into per-capita / share features.

    grid needs columns h3, province, population. Per-capita values use the WorldPop population
    summed over the province, so numerator and denominator come from consistent areas.
    """
    b = btk.copy()
    b["key"] = b["province"].map(norm_name)
    g = grid[["h3", "province", "population"]].copy()
    g["key"] = g["province"].map(norm_name)
    missing = sorted(set(g["key"]) - set(b["key"]))
    if missing:
        raise ValueError(f"Provinces not found in the BTK table: {missing}")
    prov_pop = g.groupby("key")["population"].sum().rename("province_population")
    b = b.merge(prov_pop, left_on="key", right_index=True, how="left")
    b["prov_fixed_bb_per100"] = 100 * b["fixed_broadband"] / b["province_population"]
    b["prov_fiber_share"] = b["fiber"] / b["fixed_broadband"]
    b["prov_mobile_bb_per100"] = 100 * b["mobile_broadband"] / b["province_population"]
    cols = ["prov_fixed_bb_per100", "prov_fiber_share", "prov_mobile_bb_per100"]
    return g[["h3", "key"]].merge(b[["key", *cols]], on="key", how="left").drop(columns="key")
