"""Infrastructure features from OpenStreetMap: roads, buildings, telecom exchanges.

Roads are sampled as points every `step_km` along each way. Distances use the nearest sample
point (error ≤ step/2); road length per hex = number of sample points × step.
OSM data © OpenStreetMap contributors, ODbL. OSM completeness varies by region (buildings
especially), so every feature here must earn its place in spatial cross-validation.
"""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd

from .features import nearest_site_km

MAJOR = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"}
MINOR = {"secondary", "secondary_link", "tertiary", "tertiary_link"}
LOCAL = {"unclassified", "residential", "living_street"}
ROAD_CLASS = {**{h: "major" for h in MAJOR}, **{h: "minor" for h in MINOR}, **{h: "local" for h in LOCAL}}
TELECOM = {"exchange", "central_office", "data_center"}
KM_PER_DEG = 111.32


def densify(lon: np.ndarray, lat: np.ndarray, step_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every `step_km` along a polyline (start point always included)."""
    if len(lon) < 2:
        return lon[:1], lat[:1]
    kx = KM_PER_DEG * np.cos(np.radians(lat.mean()))
    seg = np.hypot(np.diff(lon) * kx, np.diff(lat) * KM_PER_DEG)
    cum = np.r_[0.0, np.cumsum(seg)]
    at = np.arange(0.0, cum[-1] + 1e-9, step_km)
    return np.interp(at, cum, lon), np.interp(at, cum, lat)


def read_osm_infra(pbf_path, step_km: float = 0.1) -> dict[str, pd.DataFrame]:
    """One pass over the OSM file. Returns point tables (lat, lon) for 'major', 'minor', 'local'
    road samples, 'building' (first node of each building way) and 'telecom' (exchanges)."""
    import osmium

    roads = {k: ([], []) for k in ("major", "minor", "local")}      # lists of arrays
    single = {k: ([], []) for k in ("building", "telecom")}         # lists of floats

    def add_point(key, loc):
        single[key][0].append(loc.lat)
        single[key][1].append(loc.lon)

    class Handler(osmium.SimpleHandler):
        def node(self, n):
            if n.tags.get("telecom") in TELECOM:
                add_point("telecom", n.location)

        def way(self, w):
            tags = w.tags
            try:
                if tags.get("telecom") in TELECOM or tags.get("building") == "telecom":
                    add_point("telecom", w.nodes[0].location)
                    return
                if "building" in tags:
                    add_point("building", w.nodes[0].location)
                    return
                cls = ROAD_CLASS.get(tags.get("highway"))
                if cls is None:
                    return
                lon = np.fromiter((n.location.lon for n in w.nodes), float)
                lat = np.fromiter((n.location.lat for n in w.nodes), float)
            except osmium.InvalidLocationError:
                return
            x, y = densify(lon, lat, step_km)
            roads[cls][0].append(y)
            roads[cls][1].append(x)

    Handler().apply_file(str(pbf_path), locations=True,
                         filters=[osmium.filter.KeyFilter("highway", "building", "telecom")])
    out = {k: pd.DataFrame({"lat": np.concatenate(a) if a else np.empty(0),
                            "lon": np.concatenate(b) if b else np.empty(0)}) for k, (a, b) in roads.items()}
    out.update({k: pd.DataFrame({"lat": np.asarray(a, float), "lon": np.asarray(b, float)})
                for k, (a, b) in single.items()})
    return out


def count_per_hex(points: pd.DataFrame, resolution: int) -> pd.Series:
    cells = [h3.latlng_to_cell(a, b, resolution) for a, b in zip(points["lat"], points["lon"])]
    return pd.Series(cells).value_counts()


def ring_sum(values: pd.Series, cells: pd.Series, k: int = 1) -> np.ndarray:
    """Sum of `values` (indexed by cell) over each cell and its k-ring neighbours."""
    v = values.to_dict()
    return np.array([sum(v.get(n, 0) for n in h3.grid_disk(c, k)) for c in cells], dtype=float)


def infra_features(grid: pd.DataFrame, infra: dict[str, pd.DataFrame], resolution: int,
                   step_km: float = 0.1) -> pd.DataFrame:
    """Per-hex OSM features for a grid with columns h3, lat, lon."""
    out = pd.DataFrame({"h3": grid["h3"].to_numpy()})
    major = infra["major"]
    out["dist_major_road_km"] = nearest_site_km(grid, major)
    out["dist_minor_road_km"] = nearest_site_km(grid, pd.concat([major, infra["minor"]], ignore_index=True))
    roads = pd.concat([infra["major"], infra["minor"], infra["local"]], ignore_index=True)
    out["road_km_k1"] = ring_sum(count_per_hex(roads, resolution) * step_km, grid["h3"])
    out["buildings_k1"] = ring_sum(count_per_hex(infra["building"], resolution), grid["h3"])
    out["dist_telecom_km"] = nearest_site_km(grid, infra["telecom"])
    return out
