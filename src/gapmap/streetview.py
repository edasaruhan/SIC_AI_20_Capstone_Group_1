"""Nearest Google Street View panorama for the map's "Street View" button.

Two Google keys, both from the environment or .env (never in Git):
- GOOGLE_STREETVIEW_KEY (server only, API restriction: Street View Static API). Used for the
  metadata request, which is free and uses no quota ("Street View Static API metadata requests are
  available at no charge. No quota is consumed when you request metadata", Google docs, read
  3 Dec 2026). It finds the panorama nearest to the point.
- GOOGLE_MAPS_EMBED_KEY (sent to the browser, API restriction: Maps Embed API, referrer
  restriction 127.0.0.1:8000 / localhost:8000). The Maps Embed API is free without query limits;
  the panorama is shown in an iframe inside the app.

Search: radius 50 m first, then wider (RADII_M), source=google (Google's own car / trekker imagery).
Tested 3 Dec 2026: with Google's imagery the radius works and a wider radius returns the same,
nearest panorama (field near Siverek: nothing up to 500 m, the same panorama 515 m away at 1, 2 and
5 km). User-uploaded photo spheres (source=outdoor / default) do NOT keep to the radius: a point in
Lake Van got one 45 km away at radius 2 km and another 20 km away at 10 km. On 40 random high-gap
hexes Google's imagery was found for all 40 (median 0.53 km, 90% within 1.5 km, max 4.0 km); the
outdoor source changed one of them to a user photo. A result farther than the radius + 100 m
(Google: "accurate to 50 meters") is not taken. Google says panorama ids can change, so they are
only kept in a small in-process cache, never written to disk.

Without the server key the browser falls back to the Google Maps link (map_action=pano), which
also opens the nearest panorama but without telling how far away it is.
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from gapmap.imagery import env_value

METADATA_URL = "https://maps.googleapis.com/maps/api/streetview/metadata"
EMBED_URL = "https://www.google.com/maps/embed/v1/streetview"
RADII_M = (50, 500, 2_000, 10_000)
SOURCE = "google"
SLACK_M = 100                # a panorama may lie a little outside the radius (positions ±50 m)
FACE_POINT_M = 25            # a panorama farther than this from the point looks towards it


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres (haversine)."""
    k = math.pi / 180
    a = (math.sin((lat2 - lat1) * k / 2) ** 2
         + math.cos(lat1 * k) * math.cos(lat2 * k) * math.sin((lon2 - lon1) * k / 2) ** 2)
    return 2 * 6_371_000 * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing from point 1 to point 2, 0–360°."""
    k = math.pi / 180
    y = math.sin((lon2 - lon1) * k) * math.cos(lat2 * k)
    x = math.cos(lat1 * k) * math.sin(lat2 * k) - math.sin(lat1 * k) * math.cos(lat2 * k) * math.cos((lon2 - lon1) * k)
    return (math.atan2(y, x) / k) % 360


def _fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.load(r)


def nearest_panorama(lat: float, lon: float, key: str, radii: tuple[int, ...] = RADII_M,
                     fetch: Callable[[str], dict] = _fetch_json) -> dict:
    """Google's panorama nearest to (lat, lon) within the largest radius.

    Returns {"status": "ok", pano_id, lat, lon, date, copyright, distance_m, heading, radius_m},
    {"status": "none", "radius_m": max radius} or {"status": "error", "message": ...}."""
    for radius in radii:
        q = urllib.parse.urlencode({"location": f"{lat:.6f},{lon:.6f}", "radius": radius, "source": SOURCE,
                                    "key": key})
        try:
            m = fetch(f"{METADATA_URL}?{q}")
        except Exception as e:                         # network error, timeout – the caller falls back
            return {"status": "error", "message": type(e).__name__}
        status = m.get("status")
        if status == "OK":
            plat, plon = m["location"]["lat"], m["location"]["lng"]
            d = distance_m(plat, plon, lat, lon)
            if d > radius + SLACK_M:                    # not within the radius asked for
                continue
            return {"status": "ok", "pano_id": m["pano_id"], "lat": plat, "lon": plon, "date": m.get("date"),
                    "copyright": m.get("copyright"), "distance_m": round(d),
                    "heading": round(bearing_deg(plat, plon, lat, lon)) if d > FACE_POINT_M else None,
                    "radius_m": radius}
        if status != "ZERO_RESULTS":                   # REQUEST_DENIED, OVER_QUERY_LIMIT, …: do not retry
            return {"status": "error", "message": status or "no status"}
    return {"status": "none", "radius_m": radii[-1]}


def embed_url(pano: dict, key: str) -> str:
    """Maps Embed API Street View URL for a panorama found by nearest_panorama."""
    q = {"key": key, "pano": pano["pano_id"], "location": f"{pano['lat']:.6f},{pano['lon']:.6f}", "fov": 90}
    if pano.get("heading") is not None:
        q["heading"] = pano["heading"]
        q["pitch"] = 0
    return f"{EMBED_URL}?{urllib.parse.urlencode(q)}"


def maps_url(lat: float, lon: float, pano_id: str | None = None) -> str:
    """Google Maps link that opens Street View (the panorama, else the nearest one to the point)."""
    q = {"api": 1, "map_action": "pano", "viewpoint": f"{lat:.6f},{lon:.6f}"}
    if pano_id:
        q["pano"] = pano_id
    return f"https://www.google.com/maps/@?{urllib.parse.urlencode(q)}"


_CACHE: dict[tuple[float, float], dict] = {}
CACHE_SIZE = 2048


def _cached(lat: float, lon: float, key: str) -> dict:
    """nearest_panorama with a small in-process cache; failed lookups are not kept."""
    hit = _CACHE.get((lat, lon))
    if hit is None:
        hit = nearest_panorama(lat, lon, key)
        if hit["status"] != "error":
            if len(_CACHE) >= CACHE_SIZE:
                _CACHE.pop(next(iter(_CACHE)))                     # oldest first
            _CACHE[(lat, lon)] = hit
    return hit


def available(env_file: Path | None = None) -> bool:
    """Both keys set: the app looks the panorama up and shows it in its own viewer."""
    return bool(env_value("GOOGLE_STREETVIEW_KEY", env_file) and env_value("GOOGLE_MAPS_EMBED_KEY", env_file))


def lookup(lat: float, lon: float, env_file: Path | None = None) -> dict:
    """What the browser needs for the Street View button at (lat, lon).

    status "ok" adds the panorama, its distance and date, `embed` (iframe URL, or None without the
    embed key) and `maps` (Google Maps link); "none" = no panorama within the largest radius;
    "no_key" / "error" = the browser opens the plain Google Maps link."""
    key = env_value("GOOGLE_STREETVIEW_KEY", env_file)
    fallback = maps_url(lat, lon)
    if not key:
        return {"status": "no_key", "maps": fallback}
    lat, lon = round(lat, 5), round(lon, 5)                        # ~1 m: repeated clicks share the cache
    p = _cached(lat, lon, key)
    if p["status"] != "ok":
        return {**p, "maps": fallback}
    embed_key = env_value("GOOGLE_MAPS_EMBED_KEY", env_file)
    return {**p, "embed": embed_url(p, embed_key) if embed_key else None, "maps": maps_url(p["lat"], p["lon"], p["pano_id"])}
