""""What is around" a hex or a zone: named places, schools / health care / pharmacies, peaks,
rivers, lakes, bridges (OpenStreetMap, scripts/build_osm_context.py) and terrain (Copernicus DEM,
scripts/build_terrain.py). Used by the map panel (webdata.hex_detail) and the zone report.

OSM completeness varies (Dec 2026 check): pharmacies and hospitals are close to complete, schools
only about a third of the real number, clinics / family health centres very uneven. Texts say
"mapped in OSM" and never claim that something does not exist.
"""
from __future__ import annotations

from pathlib import Path

import h3
import numpy as np
import pandas as pd

SERVICES = [("school", "School"), ("hospital", "Hospital"), ("clinic", "Health centre / clinic"),
            ("pharmacy", "Pharmacy")]
NUMERIC = [c for cat, _ in SERVICES for c in (f"n_{cat}", f"dist_{cat}_km")]
NAMES = [f"{c}_name" for c, _ in SERVICES]
COLUMNS = ["h3", *NUMERIC, *NAMES, "dist_place_km", "place_name", "place_type", "dist_village_km",
           "village_name", "village_type", "dist_peak_km", "peak_name", "peak_ele_m", "dist_bridge_km",
           "n_bridge_k1", "dist_river_km", "river_name", "dist_stream_km", "dist_lake_shore_km", "lake_shore_name"]
TERRAIN = ["elev_mean_m", "slope_mean_deg", "elev_std_m"]
# show a natural feature only when it is this close (km)
NEAR = {"peak": 15.0, "river": 10.0, "lake": 10.0, "stream": 2.0, "service": 50.0}
PLACE_TYPES = {"city": "city", "town": "town", "village": "village", "hamlet": "hamlet"}


def load_around(inter: Path, res: int, keep: pd.Index, terrain: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Per-hex context for the hexes in `keep` (h3 ids), indexed by h3; None if not built."""
    path = inter / f"osm_context_r{res}.parquet"
    if not path.exists():
        return None
    import pyarrow.parquet as pq
    have = set(pq.read_schema(path).names)
    a = pd.read_parquet(path, columns=[c for c in COLUMNS if c in have])
    from .h3int import isin
    a = a[isin(a["h3"], keep)]                # pandas' Arrow-string isin took ~4 s here
    if terrain is not None:
        a = a.merge(terrain[["h3", *[c for c in TERRAIN if c in terrain]]], on="h3", how="left")
    return a.set_index("h3")


def _num(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else v


def _name(v) -> str:
    return v if isinstance(v, str) else ""


def hex_around(row: pd.Series) -> dict:
    """Panel block for one hex: nearest place, services, nature, terrain (numbers rounded)."""
    out: dict = {"place": None, "services": [], "nature": [], "terrain": None}
    km = _num(row.get("dist_place_km"))
    if km is not None and _name(row.get("place_name")):
        out["place"] = {"name": row["place_name"], "type": PLACE_TYPES.get(row.get("place_type"), ""),
                        "km": round(km, 1)}
    for cat, label in SERVICES:
        d, n = _num(row.get(f"dist_{cat}_km")), _num(row.get(f"n_{cat}")) or 0
        if d is None:
            continue
        out["services"].append({"cat": cat, "label": label, "in_hex": int(n), "name": _name(row.get(f"{cat}_name")),
                                "km": round(d, 1), "near": d <= NEAR["service"]})
    d = _num(row.get("dist_peak_km"))
    if d is not None and d <= NEAR["peak"] and _name(row.get("peak_name")):
        out["nature"].append({"kind": "peak", "name": row["peak_name"], "km": round(d, 1),
                              "ele": _num(row.get("peak_ele_m"))})
    d = _num(row.get("dist_river_km"))
    if d is not None and d <= NEAR["river"]:
        out["nature"].append({"kind": "river", "name": _name(row.get("river_name")), "km": round(d, 1)})
    d = _num(row.get("dist_lake_shore_km"))
    if d is not None and d <= NEAR["lake"]:
        out["nature"].append({"kind": "lake", "name": _name(row.get("lake_shore_name")), "km": round(d, 1)})
    d = _num(row.get("dist_stream_km"))
    if d is not None and d <= NEAR["stream"]:
        out["nature"].append({"kind": "stream", "name": "", "km": round(d, 1)})
    d, n = _num(row.get("dist_bridge_km")), _num(row.get("n_bridge_k1")) or 0
    if d is not None:
        out["nature"].append({"kind": "bridge", "name": "", "km": round(d, 1), "n_k1": int(n)})
    e, s, r = (_num(row.get(c)) for c in TERRAIN)
    if e is not None:
        out["terrain"] = {"elev_m": round(e), "slope_deg": None if s is None else round(s, 1),
                          "ruggedness_m": None if r is None else round(r)}
    return out


# ---------- zones --------------------------------------------------------------------------------
def load_osm_points(inter: Path, parent_res: int = 6) -> dict[str, pd.DataFrame] | None:
    """OSM context points and named river / lake samples with their res-`parent_res` parent cell."""
    pts_path = inter / "osm_context_points.parquet"
    if not pts_path.exists():
        return None

    def with_parent(d: pd.DataFrame) -> pd.DataFrame:
        return d.assign(r6=[h3.latlng_to_cell(a, b, parent_res) for a, b in zip(d["lat"], d["lon"])])

    from .osm_context import refine_health
    out = {"points": with_parent(refine_health(pd.read_parquet(pts_path)))}
    for key, fname in (("river", "osm_context_river.parquet"), ("lake", "osm_context_lake_shore.parquet")):
        p = inter / fname
        if p.exists():
            d = pd.read_parquet(p)
            d = with_parent(d[d["name"].fillna("") != ""])
            out[key] = d.groupby(["r6", "name"]).size().rename("samples").reset_index()
    return out


def zone_around(osm: dict[str, pd.DataFrame] | None, cells_r6: set[str], fine_inside: pd.DataFrame,
                around_inside: pd.DataFrame | None, res: int = 8, max_names: int = 8) -> dict | None:
    """Report block for a zone: counts of mapped services, named villages (largest first by the
    people in their hex), rivers / lakes crossing the zone, highest named peak, elevation range."""
    if osm is None:
        return None
    p = osm["points"]
    inside = p[p["r6"].isin(cells_r6)]
    counts = {cat: int((inside["cat"] == cat).sum()) for cat, _ in SERVICES}
    counts["bridge"] = int((inside["cat"] == "bridge").sum())
    places = inside[inside["cat"].isin(["town", "village", "hamlet"]) & (inside["name"] != "")].copy()
    pop = fine_inside.set_index("h3")["population"]
    places["people"] = [float(pop.get(h3.latlng_to_cell(a, b, res), 0.0)) for a, b in zip(places["lat"], places["lon"])]
    places = places.sort_values("people", ascending=False).drop_duplicates("name")
    out = {"counts": counts, "n_places": int(len(places)),
           "places": [{"name": r.name, "type": r.cat} for r in places.head(max_names).itertuples(index=False)]}
    for key in ("river", "lake"):
        d = osm.get(key)
        names = [] if d is None else (d[d["r6"].isin(cells_r6)].groupby("name")["samples"].sum()
                                      .sort_values(ascending=False).head(3).index.tolist())
        out[f"{key}s"] = names
    peaks = inside[(inside["cat"] == "peak") & (inside["name"] != "")].dropna(subset=["ele"])
    out["peak"] = None if peaks.empty else {"name": peaks.loc[peaks["ele"].idxmax(), "name"],
                                            "ele": float(peaks["ele"].max())}
    out["elev"] = None
    if around_inside is not None and "elev_mean_m" in around_inside and around_inside["elev_mean_m"].notna().any():
        e = around_inside["elev_mean_m"].dropna()
        out["elev"] = {"min": round(float(e.min())), "max": round(float(e.max()))}
    return out
