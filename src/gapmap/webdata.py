"""Data for the web map: inhabited res-8 hexes, coarse aggregates, reasons and expansion zones.

The full grid has ~1 M hexes, ~370 k of them inhabited – too many to send to a browser at once.
The map therefore asks for coarse parents (res 6 / 7) when zoomed out and for res-8 hexes only
inside the visible bounding box when zoomed in. Uninhabited hexes are never sent.

Risk of a hex (same definition as the expansion-zone demand in scripts/select_sites.py):
1 for measured underserved, 0 for measured served, P(slow) for unmeasured hexes.
"risk_share" of a coarse cell = risk-weighted people / people – a ranking score, not the share of
people below 10 Mb/s.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import h3int
from .config import REPO_ROOT
from .around import TERRAIN, hex_around, load_around, load_osm_points
from .districts import norm_province

FINE_COLUMNS = ["h3", "lat", "lon", "population", "status", "risk_band", "p_underserved", "p_slow_cal",
                "fixed_tests", "fixed_download_kbps", "pred_download_kbps", "province", "district", "district_key",
                "risk", "share_special", "landuse_class", "speed_agrees"]

# Context shown in the click panel: feature -> (label, unit). Each also gets its percentile among
# inhabited hexes, so the panel can say "farther than 85% of inhabited hexes".
CONTEXT = {
    "dist_city_km": ("Nearest city", "km"),
    "dist_town_km": ("Nearest town", "km"),
    "dist_major_road_km": ("Nearest main road", "km"),
    "dist_any_km": ("Nearest mobile cell (any operator)", "km"),
    "dist_turk_telekom_km": ("Nearest Türk Telekom cell", "km"),
    "dist_turkcell_km": ("Nearest Turkcell cell", "km"),
    "dist_vodafone_km": ("Nearest Vodafone cell", "km"),
    "sites_5km": ("Mobile cells within 5 km", "count"),
    "prov_fiber_share": ("Fibre share of fixed broadband (province)", "share"),
    "prov_fixed_bb_per100": ("Fixed broadband per 100 people (province)", "per100"),
}
# the hex's own speed in earlier years (signals.prior_years), shown as a callout in the panel
PRIOR_COLUMNS = ["prior_log_kbps", "prior_tests"]
# map category of a hex: status for measured hexes, risk band for unmeasured ones, "sparse" for
# unmeasured hexes with <= 15 people and an almost empty neighbourhood (not ranked, risk 0)
CATEGORIES = ["served", "underserved", "high", "medium", "low", "sparse"]
# point layers of the map (GET /api/points): OpenCelliD cells and OSM services
CELL_COLUMNS = ["lon", "lat", "operator", "radio", "samples"]
SERVICE_CATS = ["school", "hospital", "clinic", "pharmacy"]          # same as around.SERVICES
# telecom layer: OSM communication masts and telephone exchanges (scripts/build_osm_infra.py)
TELECOM_CATS = ["comm_mast", "telecom"]
# LTE sites (scripts/build_towers.py): eNodeB groups of MLS + OpenCelliD cells. Sites whose cells
# lie farther than this from the site centre are left out (mixed-up eNodeB ids, 5% of sites).
LTE_MAX_SPREAD_KM = 10.0
# 2G / 3G / 5G of the "Base stations" layer: cells grouped per operator in ~400 m squares
# (towers.cell_groups -> cell_groups.parquet); point layer name -> radio
GROUP_LAYERS = {"gsm": "GSM", "umts": "UMTS", "nr": "NR"}
POINT_LAYERS = ("cells", "services", "telecom", "lte", *GROUP_LAYERS)
EAST_LON = 36.0                 # "east of 36° E" in the cell-layer note (OpenCelliD coverage check)


@dataclass
class MapData:
    fine: pd.DataFrame                                   # inhabited analysis-resolution hexes
    coarse: dict[int, pd.DataFrame] = field(default_factory=dict)
    reasons: pd.DataFrame | None = None                  # indexed by h3 (explain_zones.py; zone reports)
    # on-demand reasons for any clicked hex (reasons.BlindSpotExplainer): model features of the hexes
    # that get reasons (unmeasured, sparse, underserved), indexed by h3, and (model file, background file)
    model_X: pd.DataFrame | None = None
    explain_files: tuple[Path, Path] | None = None
    sites: pd.DataFrame | None = None
    resolution: int = 8
    coverage_k: int = 1
    # forward validation (scripts/validate_forward.py): {"year": 2026, "bands": {"high": 0.26, …}}
    validation: dict | None = None
    # later measurements (e.g. Ookla 2026), indexed by h3: columns tests, download_kbps; and their year
    later: pd.DataFrame | None = None
    later_year: int | None = None
    prior_label: str | None = None                       # e.g. "2023–24" (years of prior_* columns)
    around: pd.DataFrame | None = None                   # OSM + terrain context per hex, indexed by h3 (around.py)
    osm: dict | None = None                              # OSM points / river / lake samples for zone reports
    cells: pd.DataFrame | None = None                    # OpenCelliD cells (estimated positions), CELL_COLUMNS
    telecom: pd.DataFrame | None = None                  # OSM masts / exchanges (lon, lat, cat, name)
    lte: pd.DataFrame | None = None                      # LTE sites (lon, lat, operator, spread_km, n_cells, year)
    lte_dropped: int = 0                                 # LTE sites left out (spread > LTE_MAX_SPREAD_KM)
    cell_groups: pd.DataFrame | None = None              # GSM / UMTS / NR groups (radio, lon, lat, operator, n_cells, year)
    districts: list | None = None                        # district summaries (district_summaries)
    # forward check of "high band AND predicted speed < 10 Mb/s" (scripts/compare_labelling.py)
    agree_check: dict | None = None
    search_index: pd.DataFrame | None = None             # search.build_index
    # every grid hex (inhabited or not) with its district / province, for area outlines:
    # h3 as uint64, district_key and province as categoricals
    area_cells: pd.DataFrame | None = None
    _index: dict = field(default_factory=dict, repr=False)   # h3 -> row number in fine
    cache: dict = field(default_factory=dict, repr=False)    # responses that never change (API)

    def __post_init__(self):
        self._index = dict(zip(self.fine["h3"].tolist(), range(len(self.fine))))
        self._explainer = None
        self._explainer_lock = threading.Lock()

    @property
    def explainer(self):
        """reasons.BlindSpotExplainer, built on first use (~3 s for the shap import; the server's
        start-up warm-up does it in the background)."""
        if self._explainer is None and self.explain_files is not None:
            with self._explainer_lock:
                if self._explainer is None:
                    import lightgbm as lgb

                    from .reasons import BlindSpotExplainer
                    model, bg = self.explain_files
                    booster = lgb.Booster(model_str=model.read_text(encoding="utf-8"))
                    self._explainer = BlindSpotExplainer.load(booster, bg)
        return self._explainer


def hex_risk(status: pd.Series, p: pd.Series) -> np.ndarray:
    """1 underserved, 0 served, P(slow) unmeasured (NaN P -> 0), 0 for anything else."""
    return np.select([status == "underserved", status == "unmeasured"],
                     [1.0, p.fillna(0.0).to_numpy()], default=0.0)


def build_fine(pred: pd.DataFrame, feats: pd.DataFrame, landuse: pd.DataFrame | None = None,
               districts: pd.DataFrame | None = None, slow_kbps: float = 10_000) -> pd.DataFrame:
    """Join predictions with coordinates/province, panel context features (when present), OSM
    special land use and districts; keep inhabited hexes only; add category, context percentiles,
    risk_pct and speed_agrees (high gap band AND the raw speed prediction below slow_kbps)."""
    ctx = [c for c in CONTEXT if c in feats.columns]
    extra = [c for c in PRIOR_COLUMNS if c in feats.columns]
    df = pred[pred["status"] != "uninhabited"].merge(feats[["h3", "lat", "lon", "province", *ctx, *extra]],
                                                     on="h3", how="left")
    if landuse is not None:
        df = df.merge(landuse[["h3", "share_special", "landuse_class"]], on="h3", how="left")
    if districts is not None:
        df = df.merge(districts[["h3", "district", "district_key"]], on="h3", how="left")
    raw = df["pred_download_kbps_raw"] if "pred_download_kbps_raw" in df else pd.Series(np.nan, index=df.index)
    df["speed_agrees"] = (df["status"] == "unmeasured") & (df["risk_band"] == "high") & (raw < slow_kbps)
    df["share_special"] = df.get("share_special", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["landuse_class"] = df.get("landuse_class", pd.Series("", index=df.index)).fillna("")
    df.loc[df["share_special"] <= 0, "landuse_class"] = ""
    df["risk"] = hex_risk(df["status"], df["p_underserved"])
    for c in FINE_COLUMNS:
        if c not in df:
            df[c] = np.nan
    df = df[FINE_COLUMNS + ctx + extra].reset_index(drop=True)
    df["category"] = np.where(df["status"] == "unmeasured", df["risk_band"].replace("", "low"), df["status"])
    for c in ctx:
        df[f"pct_{c}"] = df[c].rank(pct=True)
    unm = df["status"] == "unmeasured"
    df["risk_pct"] = np.nan
    df.loc[unm, "risk_pct"] = df.loc[unm, "p_underserved"].rank(pct=True)
    return df


def aggregate(fine: pd.DataFrame, res: int) -> pd.DataFrame:
    """Sum fine hexes into parent cells at resolution `res` (parents by bit operations, h3int)."""
    d = fine.assign(
        parent=h3int.parent(h3int.to_int(fine["h3"]), res),
        risk_people=fine["population"] * fine["risk"],
        underserved=(fine["status"] == "underserved").astype(int),
        unmeasured_people=fine["population"].where(fine["status"] == "unmeasured", 0.0),
        high_risk_people=fine["population"].where(fine["risk_band"] == "high", 0.0),
    )
    g = d.groupby("parent").agg(people=("population", "sum"), risk_people=("risk_people", "sum"),
                                underserved_hexes=("underserved", "sum"),
                                unmeasured_people=("unmeasured_people", "sum"),
                                high_risk_people=("high_risk_people", "sum"),
                                hexes=("h3", "size")).reset_index()
    g.insert(0, "h3", pd.Series(h3int.to_str(g.pop("parent")), dtype=fine["h3"].dtype))
    g["risk_share"] = (g["risk_people"] / g["people"].where(g["people"] > 0)).fillna(0.0)
    for c in ("people", "risk_people", "unmeasured_people", "high_risk_people"):
        g[c] = g[c].round(0)
    centres = [h3.cell_to_latlng(c) for c in g["h3"]]
    g["lat"] = [c[0] for c in centres]
    g["lon"] = [c[1] for c in centres]
    return g


def in_bbox(df: pd.DataFrame, bbox: tuple[float, float, float, float], pad: float = 0.0) -> pd.DataFrame:
    """Rows whose centre lies in (min_lon, min_lat, max_lon, max_lat), optionally padded by `pad` degrees."""
    x0, y0, x1, y1 = bbox
    m = df["lon"].between(x0 - pad, x1 + pad) & df["lat"].between(y0 - pad, y1 + pad)
    return df[m]


def site_geojson(sites: pd.DataFrame, k: int) -> dict:
    """Outline of every expansion zone (its res-6 cell + k rings) as a GeoJSON FeatureCollection."""
    feats = []
    for s in sites.sort_values("rank").itertuples(index=False):
        cells = h3.grid_disk(s.h3_r6, k)
        geom = h3.cells_to_geo(cells)
        props = {"rank": int(s.rank), "h3_r6": s.h3_r6, "province": s.province,
                 "lat": float(s.lat), "lon": float(s.lon),
                 "people_in_zone": round(float(s.people_in_zone)),
                 "unmeasured_people_in_zone": round(float(s.unmeasured_people_in_zone)),
                 "underserved_hexes_in_zone": int(s.underserved_hexes_in_zone),
                 "special_landuse_hexes_in_zone": int(getattr(s, "special_landuse_hexes_in_zone", 0)),
                 "risk_weighted_people": round(float(s.risk_weighted_people))}
        feats.append({"type": "Feature", "geometry": geom, "properties": props})
    return {"type": "FeatureCollection", "features": feats}


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def neighbourhood(data: MapData, h3_id: str, k: int = 2) -> dict:
    """Category counts of the hexes within k rings (the hex itself excluded); 'uninhabited' = not in fine."""
    counts = {c: 0 for c in CATEGORIES} | {"uninhabited": 0}
    cats = data.fine["category"].to_numpy()
    for n in h3.grid_disk(h3_id, k):
        if n == h3_id:
            continue
        i = data._index.get(n)
        counts["uninhabited" if i is None else cats[i]] += 1
    return {"k": k, "counts": counts}


REASON_STATUSES = ("unmeasured", "sparse", "underserved")     # hexes whose gap score is explained
REASON_MIN_SHAP = 0.05        # smaller contributions (log-odds) are not shown as reasons: noise next to 0.5–3


def _reason_items(r, prefix: str, n: int) -> list[dict]:
    return [{"text": r[f"{prefix}{j}"], "feature": r.get(f"{prefix}{j}_feature"), "shap": _clean(r.get(f"{prefix}{j}_shap")),
             "ref": r.get(f"{prefix}{j}_ref") if isinstance(r.get(f"{prefix}{j}_ref"), str) else None}
            for j in range(1, n + 1) if isinstance(r.get(f"{prefix}{j}"), str)
            and abs(r.get(f"{prefix}{j}_shap") or 0) >= REASON_MIN_SHAP]


def hex_reasons(data: MapData, h3_id: str, k: int = 3, k_down: int = 2) -> tuple[list[dict], list[dict], float | None]:
    """Why the gap score is higher than a typical unmeasured hex's (top k SHAP reasons), what lowers it
    (top k_down), each with the typical value, and the total shift (log-odds; < 0 = score below the
    typical one). Computed on demand (~0.1 s, cached) when the explainer files exist, else read from
    reasons.parquet (top-priority hexes only, no shift)."""
    key = ("reasons", h3_id)
    if key in data.cache:
        return data.cache[key]
    out: tuple[list[dict], list[dict], float | None] = ([], [], None)
    if data.model_X is not None and data.explain_files is not None and h3_id in data.model_X.index:
        from .reasons import top_reasons
        ex = data.explainer
        X = data.model_X.loc[[h3_id], ex.features]
        c = ex.contributions(X)
        r = top_reasons(X, c, k, typical=ex.typical, k_down=k_down).iloc[0]
        out = (_reason_items(r, "reason", k), _reason_items(r, "down", k_down),
               float(c[ex.features].to_numpy().sum()))
    elif data.reasons is not None and h3_id in data.reasons.index:
        r = data.reasons.loc[h3_id]
        out = (_reason_items(r, "reason", k), _reason_items(r, "down", k_down), None)
    if len(data.cache) < 20_000:
        data.cache[key] = out
    return out


def hex_detail(data: MapData, h3_id: str) -> dict | None:
    """Everything the click panel shows for one analysis-resolution hex."""
    i = data._index.get(h3_id)
    if i is None:
        return None
    row = data.fine.iloc[i]
    out = {k: _clean(row[k]) for k in FINE_COLUMNS + ["category", "risk_pct"]}
    # The regression model pulls predictions towards the mean (it finds ~1% of slow hexes in CV),
    # so a predicted speed would contradict the risk score. Only measured speeds are shown.
    out.pop("pred_download_kbps", None)
    out["context"] = [{"feature": c, "label": lab, "unit": unit, "value": _clean(row[c]),
                       "pct": _clean(row[f"pct_{c}"])}
                      for c, (lab, unit) in CONTEXT.items() if c in data.fine.columns]
    out["reasons"], out["reasons_down"], out["reasons_shift"] = hex_reasons(data, h3_id)
    out["neighbourhood"] = neighbourhood(data, h3_id)
    out["later"] = None
    if data.later is not None and h3_id in data.later.index:
        lr = data.later.loc[h3_id]
        out["later"] = {"year": data.later_year, "tests": int(lr["tests"]), "kbps": _clean(lr["download_kbps"])}
    out["prior"] = None
    if "prior_tests" in data.fine.columns and row["prior_tests"] > 0:
        out["prior"] = {"years": data.prior_label, "tests": int(row["prior_tests"]),
                        "kbps": _clean(float(np.expm1(row["prior_log_kbps"])))}
    out["band_check"] = None
    v = data.validation
    key = "sparse" if out.get("status") == "sparse" else out.get("risk_band")
    if v and out.get("status") in ("unmeasured", "sparse") and key in v["bands"]:
        out["band_check"] = {"year": v["year"], "slow_share": v["bands"][key]}
    out["speed_agrees"] = bool(row["speed_agrees"])
    out["agree_check"] = data.agree_check if out["speed_agrees"] else None
    out["around"] = hex_around(data.around.loc[h3_id]) if data.around is not None and h3_id in data.around.index else None
    out["zone_rank"] = None
    if data.sites is not None and len(data.sites):
        parent = h3.cell_to_parent(h3_id, 6)
        for s in data.sites.sort_values("rank").itertuples(index=False):
            if h3.grid_distance(parent, s.h3_r6) <= data.coverage_k:
                out["zone_rank"] = int(s.rank)
                break
    return out


def point_table(data: MapData, layer: str) -> pd.DataFrame | None:
    """Rows of a map point layer: 'cells' (OpenCelliD) or 'services' (OSM schools / health / pharmacies)."""
    if layer == "cells":
        return data.cells
    if layer == "services" and data.osm is not None:
        p = data.osm["points"]
        return p.loc[p["cat"].isin(SERVICE_CATS), ["lon", "lat", "cat", "name"]]
    if layer == "telecom":
        return data.telecom
    if layer == "lte":
        return data.lte
    if layer in GROUP_LAYERS and data.cell_groups is not None:
        g = data.cell_groups
        return g.loc[g["radio"] == GROUP_LAYERS[layer], ["lon", "lat", "operator", "n_cells", "year"]]
    return None


def load_telecom(inter) -> pd.DataFrame | None:
    """OSM communication masts and telephone exchanges for the map layer."""
    path = inter / "osm_infra_points.parquet"
    if not path.exists():
        return None
    d = pd.read_parquet(path)
    return d.loc[d["cat"].isin(TELECOM_CATS), ["lon", "lat", "cat", "name"]].reset_index(drop=True)


def load_lte(inter) -> tuple[pd.DataFrame | None, int]:
    """LTE sites with a believable position (spread <= LTE_MAX_SPREAD_KM) and the number left out."""
    path = inter / "lte_sites.parquet"
    if not path.exists():
        return None, 0
    d = pd.read_parquet(path)
    keep = d["spread_km"] <= LTE_MAX_SPREAD_KM
    out = d.loc[keep, ["lon", "lat", "operator", "spread_km", "n_cells"]].copy()
    out["year"] = pd.to_datetime(d.loc[keep, "updated"], unit="s").dt.year
    return out.reset_index(drop=True), int((~keep).sum())


def load_cell_groups(inter) -> pd.DataFrame | None:
    """2G / 3G / 5G cell groups for the base-station layer (scripts/build_towers.py)."""
    path = inter / "cell_groups.parquet"
    if not path.exists():
        return None
    d = pd.read_parquet(path)
    out = d[["radio", "lon", "lat", "operator", "n_cells"]].copy()
    out["year"] = pd.to_datetime(d["updated"], unit="s").dt.year
    return out.reset_index(drop=True)


def district_summaries(fine: pd.DataFrame) -> list[dict]:
    """Per district (district_key): people, gap-weighted share, unmeasured / high-gap people,
    measured slow hexes and a bounding box - the same numbers as the province view."""
    if "district_key" not in fine or fine["district_key"].isna().all():
        return []
    g = fine.dropna(subset=["district_key"])
    g = g.assign(rp=g["population"] * g["risk"],
                 unm=g["population"].where(g["status"] == "unmeasured", 0.0),
                 high=g["population"].where(g["category"] == "high", 0.0),
                 und=(g["status"] == "underserved").astype(int))
    t = g.groupby("district_key").agg(name=("district", "first"), province=("province", "first"),
                                      people=("population", "sum"), risk_people=("rp", "sum"),
                                      unmeasured_people=("unm", "sum"), high_risk_people=("high", "sum"),
                                      underserved_hexes=("und", "sum"), min_lat=("lat", "min"),
                                      max_lat=("lat", "max"), min_lon=("lon", "min"), max_lon=("lon", "max"))
    t["risk_share"] = (t["risk_people"] / t["people"].where(t["people"] > 0)).fillna(0.0)
    return [{"key": k, "name": r["name"], "province": r["province"], "people": round(r["people"]),
             "unmeasured_people": round(r["unmeasured_people"]), "high_risk_people": round(r["high_risk_people"]),
             "underserved_hexes": int(r["underserved_hexes"]), "risk_share": round(float(r["risk_share"]), 4),
             "bbox": [round(r["min_lon"], 3), round(r["min_lat"], 3), round(r["max_lon"], 3), round(r["max_lat"], 3)]}
            for k, r in t.iterrows()]


def load_area_cells(path) -> pd.DataFrame | None:
    """All grid hexes with district_key and province (districts_r{res}.parquet), compact."""
    if not path.exists():
        return None
    d = pd.read_parquet(path, columns=["h3", "district_key", "district_province"])
    prov = d["district_province"].astype("category")
    # normalised name: "Hakkâri" (BTK / summary) = "Hakkari" (ADM1)
    prov = prov.cat.rename_categories([norm_province(x) for x in prov.cat.categories])
    return pd.DataFrame({"cell": h3int.to_int(d["h3"]),
                         "district_key": d["district_key"].astype("category"), "province": prov})


def area_outline(data: MapData, kind: str, key: str) -> dict | None:
    """GeoJSON geometry of a district (kind 'district', key = district_key) or a province (kind
    'province', key = name): the outline of its res-8 hexes (ADM2 / ADM1 boundaries as hexes)."""
    a = data.area_cells
    if a is None:
        return None
    col, key = ("district_key", key) if kind == "district" else ("province", norm_province(key))
    cells = a.loc[a[col] == key, "cell"].to_numpy()
    if not len(cells):
        return None
    geo = h3.cells_to_geo([h3.int_to_str(int(x)) for x in cells])
    rnd = lambda ring: [[round(x, 5), round(y, 5)] for x, y in ring]
    if geo["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": [rnd(r) for r in geo["coordinates"]]}
    return {"type": "MultiPolygon", "coordinates": [[rnd(r) for r in poly] for poly in geo["coordinates"]]}


def load_agree_check(proc) -> dict | None:
    """Forward-check precision of 'high band AND raw speed < 10 Mb/s' vs the high band alone
    (labelling_<year>.csv of scripts/compare_labelling.py, ranked hexes only)."""
    files = sorted(proc.glob("labelling_[0-9][0-9][0-9][0-9].csv"))
    if not files:
        return None
    t = pd.read_csv(files[-1])
    t = t[t["subset"].str.startswith("ranked")].set_index("rule")
    both, band = "combined: high AND speed < 10", "bands: high"
    if both not in t.index or band not in t.index:
        return None
    return {"year": int(files[-1].stem.split("_")[1]), "both": float(t.loc[both, "precision"]),
            "n_both": int(t.loc[both, "flagged"]), "band": float(t.loc[band, "precision"])}


def load_cells(inter) -> pd.DataFrame | None:
    """OpenCelliD cells for the map layer (scripts/download_opencellid.py); None if not downloaded."""
    path = inter / "opencellid_tur.parquet"
    if not path.exists():
        return None
    have = set(pq.read_schema(path).names)
    return pd.read_parquet(path, columns=[c for c in CELL_COLUMNS if c in have])


def summary(data: MapData) -> dict:
    """Country totals, per-province summaries (with a bounding box for fly-to) and zone list."""
    f = data.fine
    people = float(f["population"].sum())
    by_cat = f.groupby("category")["population"].agg(["sum", "size"])
    cats = {c: {"people": float(by_cat.loc[c, "sum"]) if c in by_cat.index else 0.0,
                "hexes": int(by_cat.loc[c, "size"]) if c in by_cat.index else 0} for c in CATEGORIES}
    g = f.assign(rp=f["population"] * f["risk"],
                 unm=f["population"].where(f["status"] == "unmeasured", 0.0),
                 high=f["population"].where(f["category"] == "high", 0.0),
                 und=(f["status"] == "underserved").astype(int))
    prov = g.groupby("province").agg(people=("population", "sum"), risk_people=("rp", "sum"),
                                     unmeasured_people=("unm", "sum"), high_risk_people=("high", "sum"),
                                     underserved_hexes=("und", "sum"), min_lat=("lat", "min"),
                                     max_lat=("lat", "max"), min_lon=("lon", "min"), max_lon=("lon", "max"))
    prov["risk_share"] = prov["risk_people"] / prov["people"]
    zones_per_prov = data.sites["province"].value_counts() if data.sites is not None else pd.Series(dtype=int)
    provinces = [{"name": name, "people": round(r.people), "unmeasured_people": round(r.unmeasured_people),
                  "high_risk_people": round(r.high_risk_people), "underserved_hexes": int(r.underserved_hexes),
                  "risk_share": round(float(r.risk_share), 4), "zones": int(zones_per_prov.get(name, 0)),
                  "bbox": [round(r.min_lon, 3), round(r.min_lat, 3), round(r.max_lon, 3), round(r.max_lat, 3)]}
                 for name, r in prov.sort_values("risk_share", ascending=False).iterrows()]
    zones = []
    if data.sites is not None:
        zones = [{"rank": int(s.rank), "province": s.province, "lat": float(s.lat), "lon": float(s.lon),
                  "risk_weighted_people": round(float(s.risk_weighted_people)),
                  "people_in_zone": round(float(s.people_in_zone))}
                 for s in data.sites.sort_values("rank").itertuples(index=False)]
    cells = None
    if data.cells is not None and len(data.cells):
        # OpenCelliD is crowd-sourced and very uneven across Türkiye (panel note of the cell layer)
        cells = {"n": len(data.cells), "east_lon": EAST_LON,
                 "share_east": round(float((data.cells["lon"] > EAST_LON).mean()), 4),
                 "people_share_east": round(float(f.loc[f["lon"] > EAST_LON, "population"].sum() / people), 4) if people else None}
    lte = None
    if data.lte is not None:
        lte = {"n": len(data.lte), "dropped": data.lte_dropped, "max_spread_km": LTE_MAX_SPREAD_KM,
               "share_before_2021": round(float((data.lte["year"] < 2021).mean()), 4)}
    groups = None
    if data.cell_groups is not None:
        # per layer: points, cells behind them, share last seen before 2021 (MLS is 2014-24)
        g = data.cell_groups
        groups = {k: {"n": int((g["radio"] == r).sum()), "cells": int(g.loc[g["radio"] == r, "n_cells"].sum()),
                      "share_before_2021": round(float((g.loc[g["radio"] == r, "year"] < 2021).mean()), 4)
                      if (g["radio"] == r).any() else None}
                  for k, r in GROUP_LAYERS.items()}
    return {"people": round(people), "hexes": len(f), "categories": cats, "provinces": provinces,
            "zones": zones, "validation": data.validation, "cells": cells, "lte": lte, "cell_groups": groups,
            "speed_agrees_hexes": int(f["speed_agrees"].sum()), "agree_check": data.agree_check,
            "measured_share": (cats["served"]["people"] + cats["underserved"]["people"]) / people if people else 0.0}


def records(df: pd.DataFrame, columns: list[str], decimals: int = 3) -> list[dict]:
    """Compact JSON records (rounded floats, NaN -> None)."""
    sub = df[[c for c in columns if c in df]].copy()
    for c in sub.select_dtypes("number"):
        sub[c] = sub[c].round(decimals)
    sub = sub.astype(object).where(sub.notna(), None)
    return sub.to_dict(orient="records")


def load_validation(proc) -> dict | None:
    """Latest forward-validation band table: share of hexes per risk band that were really slow."""
    files = sorted(proc.glob("validation_forward_[0-9][0-9][0-9][0-9]_bands.csv"))
    if not files:
        return None
    f = files[-1]
    table = pd.read_csv(f, index_col=0)
    out = {"year": int(f.name.split("_")[2]), "bands": {k: float(v) for k, v in table["slow_later"].items()}}
    if "mean_p_cal" in table:            # mean calibrated chance per band (train_classifier.py)
        out["bands_cal"] = {k: float(v) for k, v in table["mean_p_cal"].items()}
    return out


def load_later(inter, res: int, train_year: int) -> tuple[pd.DataFrame | None, int | None]:
    """Newest combined Ookla fixed table after the training year (e.g. 2026), indexed by h3."""
    years = sorted(int(p.name.split("_")[2]) for p in inter.glob(f"ookla_fixed_[0-9][0-9][0-9][0-9]_r{res}.parquet"))
    years = [y for y in years if y > train_year]
    if not years:
        return None, None
    y = years[-1]
    df = pd.read_parquet(inter / f"ookla_fixed_{y}_r{res}.parquet", columns=["h3", "tests", "download_kbps"])
    return df.set_index("h3"), y


def load(cfg: dict) -> MapData:
    """Read the pipeline outputs (paths from config.yaml)."""
    proc = cfg["paths"]["processed"]
    res = cfg["grid"]["analysis_resolution"]
    pred = pd.read_parquet(proc / "predictions.parquet")
    feat_path = proc / f"features_r{res}.parquet"
    have = set(pq.read_schema(feat_path).names)
    feats = pd.read_parquet(feat_path, columns=["h3", "lat", "lon", "province",
                                                *[c for c in [*CONTEXT, *PRIOR_COLUMNS] if c in have]])
    inter = cfg["paths"]["interim"]
    lu_path = inter / f"landuse_r{res}.parquet"
    landuse = pd.read_parquet(lu_path) if lu_path.exists() else None
    d_path = inter / f"districts_r{res}.parquet"           # scripts/build_districts.py
    districts = pd.read_parquet(d_path, columns=["h3", "district", "district_key"]) if d_path.exists() else None
    fine = build_fine(pred, feats, landuse, districts, cfg["labels"]["underserved_kbps"])
    later, later_year = load_later(cfg["paths"]["interim"], res, cfg["ookla"]["year"])
    prior = cfg.get("signals", {}).get("prior_years", [])
    prior_label = (str(prior[0]) if len(prior) == 1 else f"{min(prior)}–{str(max(prior))[-2:]}") if prior else None
    data = MapData(fine=fine, resolution=res, coverage_k=cfg["siting"]["coverage_k"],
                   validation=load_validation(proc), later=later, later_year=later_year,
                   prior_label=prior_label)
    for r in (5, 6, 7):
        if r < res:
            data.coarse[r] = aggregate(fine, r)
    # "what is around": OSM context (scripts/build_osm_context.py) + terrain (build_terrain.py)
    terrain = pd.read_parquet(feat_path, columns=["h3", *[c for c in TERRAIN if c in have]]) \
        if any(c in have for c in TERRAIN) else None
    data.around = load_around(cfg["paths"]["interim"], res, pd.Index(fine["h3"]), terrain)
    data.osm = load_osm_points(cfg["paths"]["interim"], cfg["grid"]["siting_resolution"])
    data.cells = load_cells(inter)
    data.telecom = load_telecom(inter)
    data.lte, data.lte_dropped = load_lte(inter)
    data.cell_groups = load_cell_groups(inter)
    data.districts = district_summaries(fine)
    data.area_cells = load_area_cells(d_path)
    data.agree_check = load_agree_check(proc)
    if (proc / "reasons.parquet").exists():
        data.reasons = pd.read_parquet(proc / "reasons.parquet").set_index("h3")
    model = REPO_ROOT / "models" / f"lgbm_{cfg['model']['target']}_slow.txt"
    bg = REPO_ROOT / "models" / "reasons_background.json"         # scripts/explain_zones.py
    if model.exists() and bg.exists():
        from .reasons import set_years
        set_years(cfg)
        model_feats = [f for f in json.loads(bg.read_text(encoding="utf-8"))["features"] if f in have]
        keep = pd.Index(fine.loc[fine["status"].isin(REASON_STATUSES), "h3"])
        mx = pd.read_parquet(feat_path, columns=["h3", *model_feats]).set_index("h3")
        data.model_X = mx[h3int.isin(mx.index, keep)].astype(float)      # float64 as in explain_zones.py (same splits)
        data.explain_files = (model, bg)
    if (proc / "sites.parquet").exists():
        data.sites = pd.read_parquet(proc / "sites.parquet")
    from .search import build_index
    data.search_index = build_index(fine, summary(data)["provinces"], data.districts,
                                    data.osm["points"] if data.osm else None, res)
    return data
