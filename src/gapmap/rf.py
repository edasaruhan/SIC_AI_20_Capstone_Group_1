"""Illustrative mobile coverage scenario: one new or upgraded 4G / 4.5G / 5G site and the hexes around it.

What it computes (per inhabited res-8 hex within `rf.radius_km`): outdoor signal strength (RSRP, dBm)
from a single site, and the people / gap-weighted people in rule-of-thumb signal bands. It does
NOT compute speeds or costs (user decision, Dec 2026): speed depends on load, spectrum and backhaul
that are not known here.

Model (standard, simple planning-tool level):
- Path loss: Okumura-Hata (150-1500 MHz) / COST-231 Hata (1500-2000 MHz), "medium city" a(hm),
  with the Hata suburban or open-area correction by the hex's population (town / city thresholds
  of `context.places`, scaled to the hex area). Effective base-station height = mast height +
  site ground - mean ground along the path (beyond the first 20 %), clipped to 20-200 m.
- Terrain: one knife edge (the highest obstacle relative to the radio line, 4/3 earth, ITU-R
  P.526 approximation J(v) = 6.9 + 20 log10(sqrt((v-0.1)^2 + 1) + v - 0.1) for v > -0.78) from
  the Copernicus DEM (GLO-90 tiles in data/raw/dem). Hata already contains average terrain
  effects, so this double-counts a little in hilly land (conservative).
- 5G at 3.5 GHz (n78): Hata is only defined up to 2 GHz, so the 3GPP TR 38.901 (V17.0.0, Table
  7.4.1-1) models are used: RMa for "open" hexes, UMa for town / city hexes. LOS and NLOS are
  weighted in dB by TR 38.901's LOS probability (Table 7.4.2-1; it stands for buildings and trees)
  when the terrain path is clear (expected power was dominated by the rare strong LOS path: at
  1 km in a town 1.8% LOS lowered the loss by ~8 dB); when the DEM blocks the path the NLOS formula applies (plus
  the knife edge, as with Hata). Defaults: building height 5 m, street width 20 m (RMa). Beyond the
  validity ranges (UMa and RMa NLOS 5 km, RMa LOS 10 km) the formulas are extrapolated.
- 4.5G (LTE-Advanced) = carrier aggregation of 800 + 1800 MHz: coverage is that of the 800 MHz
  carrier; hexes where the 1800 MHz carrier is usable too are counted ("aggregation possible").
  Aggregation adds capacity, which is not computed.
- RSRP (LTE) / SS-RSRP (5G NR) = EIRP - 10 log10(12 x resource blocks) - path loss - diffraction -
  margin. One antenna for all directions (no sectors, no antenna pattern, no beam sweeping), no
  interference, no buildings.

Backhaul check and the upgrade-vs-new rule follow the second prototype (github.com/brkevrn/
GapMap-Turkiye, `placement_ai.evaluate_backhaul_los` / `derive_ground_truth_action`) with the
cost terms removed: "utility" = gap-weighted people with a usable signal.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

import h3
import numpy as np
import pandas as pd

EARTH_R_M = 6_371_000.0
K_FACTOR = 4.0 / 3.0
C_M_S = 299_792_458.0
TIERS = ["good", "fair", "weak", "none"]
TIER_LABELS = {"good": "Good", "fair": "Fair", "weak": "Weak", "none": "No usable signal"}
USABLE = ("good", "fair")


# ---------- terrain ------------------------------------------------------------------------------
class Dem:
    """Nearest-pixel elevation from 1-degree Copernicus DEM GeoTIFFs (tiles loaded on demand)."""

    NAME = re.compile(r"_([NS])(\d{2})_00_([EW])(\d{3})_00_")

    def __init__(self, dem_dir: Path, cache_tiles: int = 16):
        self.tiles: dict[tuple[int, int], Path] = {}
        for p in Path(dem_dir).glob("*.tif"):
            m = self.NAME.search(p.name)
            if m:
                la = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
                lo = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
                self.tiles[(la, lo)] = p
        self._load = lru_cache(maxsize=cache_tiles)(self._read)

    @property
    def available(self) -> bool:
        return bool(self.tiles)

    def _read(self, key):
        import rasterio
        path = self.tiles.get(key)
        if path is None:
            return None
        with rasterio.open(path) as r:
            a = r.read(1).astype(np.float32)
            if r.nodata is not None:
                a[a == r.nodata] = np.nan
            t = r.transform
            return a, t.c, t.a, t.f, t.e

    def sample(self, lat, lon) -> np.ndarray:
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        out = np.full(lat.shape, np.nan)
        keys = np.floor(lat).astype(int) * 1000 + np.floor(lon).astype(int)
        for k in np.unique(keys):
            la, lo = int(math.floor(k / 1000)), int(k - math.floor(k / 1000) * 1000)
            tile = self._load((la, lo))
            if tile is None:
                continue
            a, x0, dx, y0, dy = tile
            m = keys == k
            col = np.clip(((lon[m] - x0) / dx).astype(int), 0, a.shape[1] - 1)
            row = np.clip(((lat[m] - y0) / dy).astype(int), 0, a.shape[0] - 1)
            out[m] = a[row, col]
        return out


# ---------- radio ---------------------------------------------------------------------------------
def haversine_km(lat0, lon0, lat, lon) -> np.ndarray:
    p0, p = np.radians(lat0), np.radians(lat)
    a = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(np.radians(np.asarray(lon) - lon0) / 2) ** 2
    return 2 * EARTH_R_M / 1000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def hata_loss_db(d_km, f_mhz: float, hb_m, hm_m: float, env) -> np.ndarray:
    """Okumura-Hata (<= 1500 MHz) / COST-231 Hata (1500-2000 MHz) path loss in dB.

    env: array of "urban" / "suburban" / "open" (Hata's suburban and open-area corrections)."""
    d = np.maximum(np.asarray(d_km, dtype=float), 0.2)
    hb = np.clip(np.asarray(hb_m, dtype=float), 20.0, 200.0)
    lf = math.log10(f_mhz)
    a_hm = (1.1 * lf - 0.7) * hm_m - (1.56 * lf - 0.8)
    if f_mhz <= 1500:
        urban = 69.55 + 26.16 * lf - 13.82 * np.log10(hb) - a_hm + (44.9 - 6.55 * np.log10(hb)) * np.log10(d)
    else:
        urban = 46.3 + 33.9 * lf - 13.82 * np.log10(hb) - a_hm + (44.9 - 6.55 * np.log10(hb)) * np.log10(d)
    env = np.asarray(env)
    suburban = urban - 2 * math.log10(f_mhz / 28) ** 2 - 5.4
    open_ = urban - 4.78 * lf ** 2 + 18.33 * lf - 40.94
    return np.select([env == "open", env == "suburban"], [open_, suburban], default=urban)


def tr38901_loss_db(d_km, f_mhz: float, hb_m, hm_m: float, env, terrain_clear, h_bld: float = 5.0,
                    street_w: float = 20.0, min_d_m: float = 200.0) -> np.ndarray:
    """3GPP TR 38.901 path loss (dB): RMa for 'open', UMa for 'suburban' / 'urban' hexes.

    LOS and NLOS are weighted in dB by the LOS probability where the terrain path is clear
    (terrain_clear), else the NLOS value. fc in GHz, distances in metres (TR 38.901 note 6).
    Distances below min_d_m count as min_d_m, as in hata_loss_db (0.2 km): the site's own hex gets
    a value for the hex, not for the foot of the mast (TR 38.901 itself starts at 10 m)."""
    d2 = np.maximum(np.asarray(d_km, dtype=float) * 1000, max(min_d_m, 10.0))
    hb = np.clip(np.asarray(hb_m, dtype=float), 10.0, 150.0)
    fc, hm = f_mhz / 1000.0, float(hm_m)
    d3 = np.sqrt(d2 ** 2 + (hb - hm) ** 2)
    lg = np.log10
    # RMa (Table 7.4.1-1; breakpoint note 5: d_BP = 2 pi h_BS h_UT f_c / c, f_c in Hz)
    def rma_pl1(d):
        return (20 * lg(40 * math.pi * d * fc / 3) + min(0.03 * h_bld ** 1.72, 10) * lg(d)
                - min(0.044 * h_bld ** 1.72, 14.77) + 0.002 * lg(h_bld) * d)
    dbp = 2 * math.pi * hb * hm * fc * 1e9 / 3.0e8
    rma_los = np.where(d2 <= dbp, rma_pl1(d3), rma_pl1(np.sqrt(dbp ** 2 + (hb - hm) ** 2)) + 40 * lg(d3 / dbp))
    rma_nlos_p = (161.04 - 7.1 * lg(street_w) + 7.5 * lg(h_bld) - (24.37 - 3.7 * (h_bld / hb) ** 2) * lg(hb)
                  + (43.42 - 3.1 * lg(hb)) * (lg(d3) - 3) + 20 * lg(fc) - (3.2 * lg(11.75 * hm) ** 2 - 4.97))
    rma_nlos = np.maximum(rma_los, rma_nlos_p)
    rma_plos = np.where(d2 <= 10, 1.0, np.exp(-(d2 - 10) / 1000))
    # UMa (note 1: d'_BP = 4 h'_BS h'_UT f_c / c with h_E = 1 m, which holds for h_UT <= 13 m)
    dbp_u = 4 * (hb - 1.0) * (hm - 1.0) * fc * 1e9 / 3.0e8
    uma_los = np.where(d2 <= dbp_u, 28.0 + 22 * lg(d3) + 20 * lg(fc),
                       28.0 + 40 * lg(d3) + 20 * lg(fc) - 9 * lg(dbp_u ** 2 + (hb - hm) ** 2))
    uma_nlos = np.maximum(uma_los, 13.54 + 39.08 * lg(d3) + 20 * lg(fc) - 0.6 * (hm - 1.5))
    uma_plos = np.where(d2 <= 18, 1.0, 18 / d2 + np.exp(-d2 / 63) * (1 - 18 / d2))   # C'(h_UT) = 0 for h_UT <= 13 m

    def mix(los, nlos, plos):
        weighted = plos * los + (1 - plos) * nlos       # in dB: a rare strong LOS path must not dominate
        return np.where(np.asarray(terrain_clear, bool), weighted, nlos)
    env = np.asarray(env)
    return np.where(env == "open", mix(rma_los, rma_nlos, rma_plos), mix(uma_los, uma_nlos, uma_plos))


def knife_edge_db(nu) -> np.ndarray:
    """ITU-R P.526 single knife-edge loss J(v) (0 for v <= -0.78)."""
    v = np.asarray(nu, dtype=float)
    j = 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1)
    return np.where(v > -0.78, np.maximum(j, 0.0), 0.0)


def terrain_paths(dem: Dem, lat0: float, lon0: float, h_tx: float, lats, lons, h_rx, f_mhz: float,
                  step_km: float = 0.09, max_samples: int = 220) -> dict[str, np.ndarray]:
    """Terrain along straight paths from one site to many points.

    Returns per point: dist_km, ground_tx, ground_rx, nu (largest Fresnel-Kirchhoff v along the
    path), obstruction_m (highest terrain above the radio line, <= 0 = clear) and the mean ground
    beyond the first 20 % of the path (for the effective antenna height)."""
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    d_km = haversine_km(lat0, lon0, lats, lons)
    g_tx = float(np.nan_to_num(dem.sample(np.array([lat0]), np.array([lon0]))[0], nan=0.0))
    g_rx = dem.sample(lats, lons)
    g_rx = np.where(np.isfinite(g_rx), g_rx, g_tx)
    k = int(np.clip(math.ceil(float(d_km.max(initial=0)) / step_km), 8, max_samples))
    f = (np.arange(1, k + 1) / (k + 1))[None, :]                      # fractions along the path
    g = dem.sample(lat0 + f * (lats[:, None] - lat0), lon0 + f * (lons[:, None] - lon0))
    z_tx, z_rx = g_tx + h_tx, g_rx + np.asarray(h_rx, float)
    line = z_tx + f * (z_rx - z_tx)[:, None]
    d_m = d_km[:, None] * 1000
    d1, d2 = f * d_m, (1 - f) * d_m
    bulge = d1 * d2 / (2 * K_FACTOR * EARTH_R_M)
    terrain = np.where(np.isfinite(g), g, line - 1e3) + bulge        # missing DEM = no obstacle
    h = terrain - line
    lam = C_M_S / (f_mhz * 1e6)
    nu = h * np.sqrt(2 * np.maximum(d_m, 1.0) / (lam * np.maximum(d1 * d2, 1.0)))
    far = np.where(f >= 0.2, np.where(np.isfinite(g), g, np.nan), np.nan)
    with np.errstate(all="ignore"):
        mean_far = np.nanmean(far, axis=1)
    short = d_km < 0.3                                                  # same / next hex: no obstacle
    return {"dist_km": d_km, "ground_tx": np.full(len(lats), g_tx), "ground_rx": g_rx,
            "nu": np.where(short, -5.0, nu.max(axis=1, initial=-5.0)),
            "obstruction_m": np.where(short, -np.inf, h.max(axis=1, initial=-np.inf)),
            "mean_ground": np.where(np.isfinite(mean_far), mean_far, g_tx)}


def tier_of(rsrp, tiers: dict) -> np.ndarray:
    r = np.asarray(rsrp, float)
    return np.select([r >= tiers["good"], r >= tiers["fair"], r >= tiers["weak"]], ["good", "fair", "weak"], "none")


def environment(population, hex_res: int, places: dict, reference_res: int = 7) -> np.ndarray:
    """'urban' (city), 'suburban' (town) or 'open' by people per hex (thresholds scaled by area)."""
    scale = h3.average_hexagon_area(hex_res, "km^2") / h3.average_hexagon_area(reference_res, "km^2")
    p = np.asarray(population, float)
    return np.select([p >= places["city"] * scale, p >= places["town"] * scale], ["urban", "suburban"], "open")


def resolve_profile(profiles: dict, key: str) -> dict | None:
    """A profile from config rf.profiles; a carrier-aggregation profile ('carriers': [keys]) gets
    its carriers expanded and takes frequency, power and mast from the first (anchor) carrier."""
    p = profiles.get(key)
    if p is None:
        return None
    if "carriers" not in p:
        return {"key": key, **p}
    carriers = [{"key": k, **profiles[k]} for k in p["carriers"]]
    a = carriers[0]
    return {**{k: a[k] for k in ("freq_mhz", "bandwidth_mhz", "resource_blocks", "eirp_dbm", "mast_m", "model")},
            **p, "key": key, "carriers": carriers}


def resource_elements(profile: dict) -> int:
    """Subcarriers that share the power: 12 per resource block (LTE: 5 blocks per MHz)."""
    return 12 * int(profile.get("resource_blocks") or 5 * profile["bandwidth_mhz"])


# ---------- one site -----------------------------------------------------------------------------
def _signal(paths: dict, out: pd.DataFrame, profile: dict, rf: dict, mast: float, env) -> tuple[np.ndarray, np.ndarray]:
    """RSRP (dBm) and the diffraction loss for one carrier over prepared terrain paths."""
    hb = mast + paths["ground_tx"] - paths["mean_ground"]
    if profile.get("model", "hata") == "tr38901":
        loss = tr38901_loss_db(paths["dist_km"], profile["freq_mhz"], hb, rf["rx_height_m"], env,
                               paths["obstruction_m"] <= 0)
    else:
        loss = hata_loss_db(paths["dist_km"], profile["freq_mhz"], hb, rf["rx_height_m"], env)
    diff = knife_edge_db(paths["nu"])
    rs_eirp = profile["eirp_dbm"] - 10 * math.log10(resource_elements(profile))
    return rs_eirp - loss - diff - rf["margin_db"], diff


def coverage(fine: pd.DataFrame, dem: Dem, lat: float, lon: float, profile: dict, rf: dict,
             places: dict, hex_res: int = 8, mast_m: float | None = None) -> pd.DataFrame:
    """Signal at every inhabited hex within rf['radius_km'] of a site (one row per hex)."""
    box = rf["radius_km"] / 111.0
    near = fine[(fine["lat"].between(lat - box, lat + box))
                & (fine["lon"].between(lon - box / max(math.cos(math.radians(lat)), 0.2),
                                       lon + box / max(math.cos(math.radians(lat)), 0.2)))]
    near = near[haversine_km(lat, lon, near["lat"].to_numpy(), near["lon"].to_numpy()) <= rf["radius_km"]]
    cols = ["h3", "lat", "lon", "population", "category", "risk"]
    out = near[cols].copy().reset_index(drop=True)
    if out.empty:
        return out.assign(dist_km=[], rsrp_dbm=[], tier=[], los_clear=[], obstruction_m=[], diffraction_db=[])
    mast = float(mast_m if mast_m is not None else profile["mast_m"])
    env = environment(out["population"], hex_res, places)
    carriers = profile.get("carriers") or [profile]
    p = terrain_paths(dem, lat, lon, mast, out["lat"], out["lon"], rf["rx_height_m"], carriers[0]["freq_mhz"])
    rsrp, diff = _signal(p, out, carriers[0], rf, mast, env)
    if len(carriers) > 1:                       # aggregation: every carrier usable at the hex
        both = np.isin(tier_of(rsrp, rf["tiers_dbm"]), USABLE)
        for c in carriers[1:]:
            pc = terrain_paths(dem, lat, lon, mast, out["lat"], out["lon"], rf["rx_height_m"], c["freq_mhz"])
            both &= np.isin(tier_of(_signal(pc, out, c, rf, mast, env)[0], rf["tiers_dbm"]), USABLE)
        out["ca"] = both
    out["dist_km"] = p["dist_km"]
    out["rsrp_dbm"] = rsrp
    out["tier"] = tier_of(rsrp, rf["tiers_dbm"])
    out["los_clear"] = p["obstruction_m"] <= 0
    out["obstruction_m"] = np.maximum(p["obstruction_m"], 0.0)
    out["diffraction_db"] = diff
    out["environment"] = env
    return out


def summarise(cov: pd.DataFrame) -> dict:
    """People, gap-weighted people and hexes per signal band (+ 'usable' = good or fair)."""
    rows = {}
    for t in TIERS:
        c = cov[cov["tier"] == t]
        rows[t] = {"hexes": int(len(c)), "people": float(c["population"].sum()), "gap_people": float(c["risk"].sum()),
                   "high_gap_hexes": int((c["category"] == "high").sum()),
                   "underserved_hexes": int((c["category"] == "underserved").sum())}
    u = cov[cov["tier"].isin(USABLE)]
    rows["usable"] = {"hexes": int(len(u)), "people": float(u["population"].sum()), "gap_people": float(u["risk"].sum()),
                      "high_gap_hexes": int((u["category"] == "high").sum()),
                      "underserved_hexes": int((u["category"] == "underserved").sum())}
    if "ca" in cov:
        c = cov[cov["ca"]]
        rows["ca"] = {"hexes": int(len(c)), "people": float(c["population"].sum()), "gap_people": float(c["risk"].sum()),
                      "high_gap_hexes": int((c["category"] == "high").sum()),
                      "underserved_hexes": int((c["category"] == "underserved").sum())}
    return rows


# ---------- backhaul and upgrade candidates --------------------------------------------------------
def backhaul(dem: Dem, lat: float, lon: float, mast_m: float, cands: pd.DataFrame, bh: dict) -> dict:
    """Fibre tie-in (telephone exchange within bh['fibre_km']) or a microwave line of sight with
    bh['clearance'] of the first Fresnel zone clear to an existing site / mast within bh['max_km']
    (both ends assumed `mast_m` high). cands: lat, lon, kind, label."""
    if cands is None or cands.empty:
        return {"type": "none", "n_candidates": 0, "n_clear": 0, "best": None}
    d = haversine_km(lat, lon, cands["lat"].to_numpy(), cands["lon"].to_numpy())
    c = cands.assign(dist_km=d)
    c = c[(c["dist_km"] <= bh["max_km"]) & (c["dist_km"] >= 0.05)].sort_values("dist_km")
    if c.empty:
        return {"type": "none", "n_candidates": 0, "n_clear": 0, "best": None}
    fibre = c[(c["kind"] == "exchange") & (c["dist_km"] <= bh["fibre_km"])]
    if len(fibre):
        b = fibre.iloc[0]
        return {"type": "fibre", "n_candidates": int(len(c)), "n_clear": int(len(fibre)), "best": _point(b)}
    p = terrain_paths(dem, lat, lon, mast_m, c["lat"], c["lon"], np.full(len(c), mast_m), bh["freq_ghz"] * 1000)
    clear = p["nu"] <= -bh["clearance"] * math.sqrt(2)               # v = -sqrt(2) * clearance / r1
    c = c.assign(clear=clear, obstruction_m=np.maximum(p["obstruction_m"], 0.0))
    if clear.any():
        b = c[c["clear"]].iloc[0]
        return {"type": "microwave", "n_candidates": int(len(c)), "n_clear": int(clear.sum()), "best": _point(b)}
    b = c.sort_values(["obstruction_m", "dist_km"]).iloc[0]
    return {"type": "blocked", "n_candidates": int(len(c)), "n_clear": 0,
            "best": {**_point(b), "obstruction_m": round(float(b["obstruction_m"]), 0)}}


def _point(r) -> dict:
    return {"kind": r["kind"], "label": r["label"], "lat": round(float(r["lat"]), 5), "lon": round(float(r["lon"]), 5),
            "dist_km": round(float(r["dist_km"]), 2)}


def scenario(fine: pd.DataFrame, dem: Dem, lat: float, lon: float, profile: dict, rf: dict, places: dict,
             lte: pd.DataFrame | None = None, masts: pd.DataFrame | None = None, hex_res: int = 8,
             max_upgrades: int = 5) -> dict:
    """New site at (lat, lon) vs adding the same layer to a nearby existing 4G site.

    Rule (second prototype, costs removed): upgrade an existing site when it reaches the target
    hex (the one at lat, lon) with a usable signal and clear line of sight within
    rf.upgrade.target_max_km, and its gap-weighted people with a usable signal are at least
    rf.upgrade.share_of_new of the new site's. Otherwise a new site."""
    target = h3.latlng_to_cell(lat, lon, hex_res)
    new = coverage(fine, dem, lat, lon, profile, rf, places, hex_res)
    new_sum = summarise(new)
    out = {"target": target, "new": {"lat": lat, "lon": lon, "summary": new_sum, "hexes": new,
                                     "target_row": _target_row(new, target)}}
    up = rf["upgrade"]
    cands = []
    if lte is not None and len(lte):
        d = haversine_km(lat, lon, lte["lat"].to_numpy(), lte["lon"].to_numpy())
        near = lte.assign(dist_km=d)
        near = near[near["dist_km"] <= up["max_km"]].sort_values("dist_km").head(max_upgrades)
        for r in near.itertuples(index=False):
            cov = coverage(fine, dem, r.lat, r.lon, profile, rf, places, hex_res)
            s = summarise(cov)
            t = _target_row(cov, target)
            ok = (t is not None and t["tier"] in USABLE and t["los_clear"] and t["dist_km"] <= up["target_max_km"])
            cands.append({"operator": r.operator, "lat": round(float(r.lat), 5), "lon": round(float(r.lon), 5),
                          "dist_km": round(float(r.dist_km), 2), "spread_km": round(float(r.spread_km), 2),
                          "year": int(r.year) if hasattr(r, "year") and pd.notna(r.year) else None,
                          "summary": s, "target_row": t, "reaches_target": bool(ok),
                          "share_of_new": (s["usable"]["gap_people"] / new_sum["usable"]["gap_people"]
                                           if new_sum["usable"]["gap_people"] > 0 else None)})
    good = [c for c in cands if c["reaches_target"] and c["share_of_new"] is not None
            and c["share_of_new"] >= up["share_of_new"]]
    best = max(good, key=lambda c: c["summary"]["usable"]["gap_people"]) if good else None
    out["upgrades"] = cands
    out["recommendation"] = ({"action": "upgrade", "site": best} if best else {"action": "new"})
    site = best or {"lat": lat, "lon": lon}
    mast = profile["mast_m"]
    out["backhaul"] = backhaul(dem, site["lat"], site["lon"], mast, masts, rf["backhaul"]) if masts is not None else None
    return out


def _target_row(cov: pd.DataFrame, target: str) -> dict | None:
    r = cov[cov["h3"] == target]
    if r.empty:
        return None
    r = r.iloc[0]
    return {"dist_km": round(float(r["dist_km"]), 2), "rsrp_dbm": round(float(r["rsrp_dbm"]), 1), "tier": r["tier"],
            "los_clear": bool(r["los_clear"]), "obstruction_m": round(float(r["obstruction_m"]), 0)}


def backhaul_candidates(lte: pd.DataFrame | None, telecom: pd.DataFrame | None) -> pd.DataFrame:
    """Existing 4G sites (MLS + OpenCelliD) and OSM communication towers / telephone exchanges as link ends."""
    parts = []
    if lte is not None and len(lte):
        parts.append(pd.DataFrame({"lat": lte["lat"], "lon": lte["lon"], "kind": "lte_site",
                                   "label": "4G site (" + lte["operator"].astype(str) + ")"}))
    if telecom is not None and len(telecom):
        kind = np.where(telecom["cat"] == "telecom", "exchange", "tower")
        name = telecom["name"].fillna("").astype(str)
        label = np.where(kind == "exchange", "Telephone exchange", "Communication tower")
        parts.append(pd.DataFrame({"lat": telecom["lat"], "lon": telecom["lon"], "kind": kind,
                                   "label": np.where(name != "", label + " " + name, label)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["lat", "lon", "kind", "label"])


# ---------- API output ---------------------------------------------------------------------------
def hexes_json(cov: pd.DataFrame) -> list[dict]:
    return [{"h3": h, "tier": t, "rsrp": round(float(r), 1), "los": bool(c)}
            for h, t, r, c in zip(cov["h3"], cov["tier"], cov["rsrp_dbm"], cov["los_clear"])]


def summary_json(s: dict) -> dict:
    return {k: {**v, "people": round(v["people"]), "gap_people": round(v["gap_people"], 1)} for k, v in s.items()}


def assumptions(profile: dict, rf: dict) -> dict:
    carriers = [{"label": c["label"], "freq_mhz": c["freq_mhz"], "bandwidth_mhz": c["bandwidth_mhz"],
                 "eirp_dbm": c["eirp_dbm"], "model": c.get("model", "hata")} for c in profile.get("carriers", [])]
    return {"label": profile["label"], "freq_mhz": profile["freq_mhz"], "bandwidth_mhz": profile["bandwidth_mhz"],
            "resource_blocks": profile.get("resource_blocks"), "eirp_dbm": profile["eirp_dbm"],
            "model": profile.get("model", "hata"), "carriers": carriers, "note": profile.get("note"),
            "mast_m": profile["mast_m"], "rx_height_m": rf["rx_height_m"],
            "margin_db": rf["margin_db"], "radius_km": rf["radius_km"], "tiers_dbm": rf["tiers_dbm"],
            "backhaul": rf["backhaul"], "upgrade": rf["upgrade"]}


def scenario_json(s: dict, profile: dict, rf: dict) -> dict:
    ups = [{k: v for k, v in c.items() if k != "summary"} | {"summary": summary_json(c["summary"]),
           "share_of_new": None if c["share_of_new"] is None else round(c["share_of_new"], 3)} for c in s["upgrades"]]
    rec = s["recommendation"]
    rec = {"action": rec["action"], "site": ({k: v for k, v in rec["site"].items() if k != "summary"}
                                             if rec.get("site") else None)}
    return {"target": s["target"], "assumptions": assumptions(profile, rf),
            "new": {"lat": s["new"]["lat"], "lon": s["new"]["lon"], "summary": summary_json(s["new"]["summary"]),
                    "target_row": s["new"]["target_row"], "hexes": hexes_json(s["new"]["hexes"])},
            "upgrades": ups, "recommendation": rec, "backhaul": s["backhaul"]}
