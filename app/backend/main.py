"""GapMap Türkiye API (FastAPI).

Run:  uvicorn app.backend.main:app --reload     (from the repo root, after the pipeline in README)
Open: http://127.0.0.1:8000

Endpoints
  GET /api/health                         data / PDF availability
  GET /api/hexes?res=6|7|8&bbox=...       map layer; res 8 (and 7) need bbox=min_lon,min_lat,max_lon,max_lat
  GET /api/hex/{h3}                       click panel: status, speeds, risk, reasons, zone
  GET /api/summary                        country totals, provinces, zone list
  GET /api/imagery                        satellite background source (Esri with ESRI_API_KEY, else EOX)
  GET /api/basemap.js                     base map style URL (CARTO, with CARTO_KEY if set) for the page
  GET /api/streetview?lat=&lon=          nearest Google Street View panorama (+ embed URL) for the point
  GET /api/sites                          expansion zones as GeoJSON outlines
  GET /api/points?layer=cells|services|telecom|lte|gsm|umts|nr   map points (optional bbox)
  GET /api/search?q=...                   places, districts, provinces, coordinates, H3 ids (offline)
  GET /api/district/{key}                 district summary + outline (key e.g. sanliurfa/siverek)
  GET /api/province/{name}                province summary + outline
  GET /api/tiles/nightlights/{z}/{x}/{y}.png   VIIRS night-light tiles (local raster)
  GET /api/tiles/hexes/{z}/{x}/{y}.png?hide=&style=fill|outline   res-8 hex categories as raster tiles (3D view)
  GET /api/simulate?lat=&lon=&profile=       illustrative 4G / 4.5G / 5G coverage scenario (new site vs upgrade, backhaul)
  GET /api/coverage?lat=&lon=&profile=       signal bands around one site
  GET /report/zone/{rank}                 "Why this zone?" A4 report (HTML; print → Save as PDF)
  GET /report/zone/{rank}.pdf             same as a PDF file (needs WeasyPrint + Pango)
  GET /report/hex/{h3}[.pdf]              hexagon fact sheet (one A4 page)
  GET /report/province/{name}[.pdf]       province summary; /report/district/{key}[.pdf] district summary
"""
from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response

from gapmap import search as place_search
from gapmap.streetview import available as streetview_available
from gapmap import stats_report, webdata, zone_report
from gapmap.config import REPO_ROOT, load_config
from gapmap.report import render_html

cfg = load_config()
FRONTEND = REPO_ROOT / "app" / "frontend"
MAX_FEATURES = 60_000          # per request; the frontend asks the user to zoom in beyond this
MAX_POINTS = 50_000            # per point-layer request (all 20 k OpenCelliD cells and 41 k LTE sites fit)
FINE_FIELDS = ["h3", "category", "population"]       # details come from /api/hex/{h3} on click
COARSE_FIELDS = ["h3", "people", "risk_share", "underserved_hexes", "unmeasured_people", "high_risk_people"]

log = logging.getLogger("uvicorn.error")
_data: webdata.MapData | None = None
_data_lock = threading.Lock()


def get_data() -> webdata.MapData:
    """The map data, loaded once (~5 s). Thread-safe: requests that arrive while it loads wait for
    the one load instead of starting their own."""
    global _data
    if _data is None:
        with _data_lock:
            if _data is None:
                pred = cfg["paths"]["processed"] / "predictions.parquet"
                if not pred.exists():
                    raise HTTPException(503, f"No predictions yet: {pred.relative_to(REPO_ROOT)} is missing – run the pipeline")
                t = time.perf_counter()
                _data = webdata.load(cfg)
                log.info("GapMap data loaded in %.1f s", time.perf_counter() - t)
    return _data


def _warm_up():
    """Background start-up work: the data first (every page needs it), then the SHAP explainer of the
    click card, then what the first 3D view
    (hex tile boundaries, ~1.8 s) and the first night-light tile (country mask, ~1.9 s; blurred raster
    for the close zooms, ~0.5 s) would wait for."""
    try:
        get_data()
    except Exception as e:                    # the endpoints report it again on the first request
        log.warning("GapMap data not loaded at start-up: %s", e)
        return
    t = time.perf_counter()
    try:
        data = get_data()
        if data.model_X is not None and len(data.model_X):
            webdata.hex_reasons(data, data.model_X.index[0])   # shap import + explainer (~3 s) before the first click
    except Exception as e:
        log.warning("GapMap reasons warm-up failed: %s", e)
    try:
        _hex_tiles()._prepare()
        nl = _night_lights()
        if nl is not None:
            nl.log_smooth                      # the blurred raster of the close-zoom tiles (~0.5 s)
    except Exception as e:                    # optional layers: a missing file only disables them
        log.warning("GapMap tile warm-up failed: %s", e)
    log.info("GapMap tile layers ready in %.1f s", time.perf_counter() - t)


@asynccontextmanager
async def lifespan(_app):
    # start loading the data as soon as the server runs, not on the first page view (which used to
    # wait for the whole load); the server answers meanwhile and data requests wait for the load
    threading.Thread(target=_warm_up, name="gapmap-data", daemon=True).start()
    yield


app = FastAPI(title="GapMap Türkiye API", version="0.2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
# JSON (hex lists, summary, points) and the page shrink 5–10× compressed; PNG tiles and PDFs are
# already compressed and skipped
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5,
                   exclude_content_types=(*GZipMiddleware.__init__.__kwdefaults__["exclude_content_types"],
                                          "application/pdf"))


@lru_cache(maxsize=1)
def _night_lights():
    from gapmap.tiles import NightLights, find_viirs
    path = find_viirs(cfg["paths"]["interim"])
    # clipped to the country outline: the layer shows Türkiye's shape, not its bounding box
    return NightLights.from_tif(path, clip=cfg["paths"].get("boundary")) if path else None


@lru_cache(maxsize=1)
def _pdf_available() -> bool:
    from gapmap.report import pdf_available
    return pdf_available()


def _parse_bbox(bbox: str | None):
    if bbox is None:
        return None
    try:
        vals = tuple(float(v) for v in bbox.split(","))
    except ValueError:
        raise HTTPException(400, "bbox must be min_lon,min_lat,max_lon,max_lat")
    if len(vals) != 4 or vals[0] >= vals[2] or vals[1] >= vals[3]:
        raise HTTPException(400, "bbox must be min_lon,min_lat,max_lon,max_lat")
    return vals


@app.get("/")
def index():
    # no-cache = ask the server every time: without it browsers kept the old page for days after an update
    return FileResponse(FRONTEND / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/earth")
def earth_config():
    """Settings for the map's 3D view (CesiumJS). ion_token = CESIUM_ION_TOKEN from .env (Cesium World Terrain + Cesium OSM
    Buildings; a client token restricted to the app's URLs, sent to the browser like the Esri key - never
    commit it). Without it the 3D view has flat ground and no buildings."""
    from gapmap.imagery import env_value, satellite
    return {"ion_token": env_value("CESIUM_ION_TOKEN"), "imagery": satellite()}


@app.get("/api/health")
def health():
    pred = cfg["paths"]["processed"] / "predictions.parquet"
    return {"status": "ok", "predictions_available": pred.exists(), "pdf_available": _pdf_available(),
            "analysis_resolution": cfg["grid"]["analysis_resolution"]}


@app.get("/api/hexes")
def hexes(res: int = Query(6), bbox: str | None = None):
    """Map layer. Coarse cells carry people / risk-weighted people; fine hexes carry status and risk band."""
    data = get_data()
    box = _parse_bbox(bbox)
    if res == data.resolution:
        df, fields = data.fine, FINE_FIELDS
    elif res in data.coarse:
        df, fields = data.coarse[res], COARSE_FIELDS
    else:
        raise HTTPException(400, f"res must be one of {sorted([*data.coarse, data.resolution])}")
    if res > min(data.coarse, default=res) and box is None:
        raise HTTPException(400, f"bbox is required for res {res}")
    if box is not None:
        df = webdata.in_bbox(df, box, pad=0.05)
    truncated = len(df) > MAX_FEATURES
    if truncated:
        df = df.nlargest(MAX_FEATURES, "people" if "people" in df else "population")
    decimals = 0 if res == data.resolution else 3            # fine hexes: whole people are enough
    return {"res": res, "count": len(df), "truncated": truncated, "items": webdata.records(df, fields, decimals)}


@app.get("/api/summary")
def summary():
    """Country totals, provinces (with bbox) and the zone list for the overview panel."""
    from gapmap.tiles import find_viirs
    viirs = find_viirs(cfg["paths"]["interim"])
    data = get_data()
    if "summary" not in data.cache:           # the same for every request (~0.3 s to build)
        data.cache["summary"] = {**webdata.summary(data),
                                 "night_year": int(viirs.stem.split("_")[-1]) if viirs else None,
                                 "pdf_available": _pdf_available(),
                                 "streetview_viewer": streetview_available(),
                                 "rf_profiles": {k: v["label"] for k, v in cfg.get("rf", {}).get("profiles", {}).items()}}
    return data.cache["summary"]


@app.get("/api/imagery")
def imagery_source():
    """Satellite background: Esri World Imagery with ESRI_API_KEY in .env, else EOX Sentinel-2 (no key).
    The browser loads the tiles itself – Esri's terms allow no proxy or server-side cache."""
    from gapmap.imagery import satellite
    return satellite()


@app.get("/api/basemap.js")
def basemap_js():
    """Base map style for the page. A small script instead of JSON: the map is created with the style,
    so the page needs the URL before its own script runs."""
    from gapmap.imagery import basemap_style
    return Response(f"window.GAPMAP_STYLE = {json.dumps(basemap_style())};\n", media_type="text/javascript",
                    headers={"Cache-Control": "no-cache"})


@app.get("/api/streetview")
def streetview(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    """Nearest Google Street View panorama (metadata with GOOGLE_STREETVIEW_KEY, free) and the Maps
    Embed URL for the in-app viewer (GOOGLE_MAPS_EMBED_KEY). Without keys: a Google Maps link."""
    from gapmap.streetview import lookup
    return lookup(lat, lon)


@app.get("/api/hex/{h3_id}")
def hex_detail(h3_id: str):
    d = webdata.hex_detail(get_data(), h3_id)
    if d is None:
        raise HTTPException(404, "Unknown or uninhabited hex")
    return d


@app.get("/api/points")
def points(layer: str, bbox: str | None = None):
    """Point layer of the map: 'cells' (OpenCelliD, estimated positions), 'services' (OSM schools /
    health), 'telecom' (OSM masts / exchanges), 'lte' (LTE sites from MLS + OpenCelliD) or
    'gsm' / 'umts' / 'nr' (2G / 3G / 5G cells grouped per operator in ~400 m squares)."""
    if layer not in webdata.POINT_LAYERS:
        raise HTTPException(400, f"layer must be one of {list(webdata.POINT_LAYERS)}")
    box = _parse_bbox(bbox)
    df = webdata.point_table(get_data(), layer)
    if df is None:
        raise HTTPException(503, f"No data for layer '{layer}' – see data/README.md")
    if box is not None:
        df = webdata.in_bbox(df, box, pad=0.02)
    truncated = len(df) > MAX_POINTS
    if truncated:
        df = df.head(MAX_POINTS)
    return {"layer": layer, "count": len(df), "truncated": truncated, "items": webdata.records(df, list(df.columns), 5)}


@app.get("/api/search")
def search(q: str = Query("", max_length=120), limit: int = Query(8, ge=1, le=20)):
    """Offline place search (src/gapmap/search.py); no geocoding service is called."""
    data = get_data()
    if data.search_index is None:
        return {"items": []}
    return {"items": place_search.search(data.search_index, q, limit, data.resolution)}


@app.get("/api/places")
def places(bbox: str, types: str = Query("city,town", max_length=80), limit: int = Query(1500, ge=1, le=3000)):
    """Named places in the box for the 3D view's labels (types: city, town, village, hamlet, neighbourhood)."""
    data = get_data()
    if data.search_index is None:
        return {"items": []}
    return {"items": place_search.place_labels(data.search_index, _parse_bbox(bbox), types.split(","), limit)}


@app.get("/api/district/{key:path}")
def district(key: str):
    """District summary + outline (key = district_key, e.g. sanliurfa/siverek)."""
    data = get_data()
    for d in data.districts or []:
        if d["key"] == key:
            return {**d, "outline": webdata.area_outline(data, "district", key),
                    "look": stats_report.look_point(data, stats_report.area_rows(data, "district", key))}
    raise HTTPException(404, f"Unknown district '{key}'")


@app.get("/api/province/{name}")
def province(name: str):
    """Province summary (as in /api/summary) + outline."""
    data = get_data()
    for p in webdata.summary(data)["provinces"]:
        if p["name"] == name:
            return {**p, "outline": webdata.area_outline(data, "province", name),
                    "look": stats_report.look_point(data, stats_report.area_rows(data, "province", name))}
    raise HTTPException(404, f"Unknown province '{name}'")


@app.get("/api/tiles/nightlights/{z}/{x}/{y}.png")
def night_light_tile(z: int, x: int, y: int, blank: bool = False):
    """VIIRS VNL night lights as map tiles, clipped to Türkiye (transparent outside; 204 = no pixel,
    or with blank=1 a transparent 1 px PNG for the 3D view)."""
    nl = _night_lights()
    if nl is None:
        raise HTTPException(503, "No VIIRS raster - run scripts/build_viirs.py")
    if not (0 <= z <= 14 and 0 <= x < 2 ** z and 0 <= y < 2 ** z):
        raise HTTPException(400, "tile out of range")
    png = nl.png(z, x, y)
    if png is None and blank:
        from gapmap.hextiles import blank_png
        png = blank_png()
    if png is None:
        return Response(status_code=204)
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@lru_cache(maxsize=1)
def _hex_tiles():
    from gapmap.hextiles import HexTiles
    fine = get_data().fine
    return HexTiles(fine["h3"].to_numpy(), fine["category"].to_numpy())


@app.get("/api/tiles/hexes/{z}/{x}/{y}.png")
def hex_tile(z: int, x: int, y: int, hide: str = Query("", max_length=80),
             style: str = Query("fill", pattern="^(fill|outline)$"), emph: bool = False, blank: bool = False):
    """Res-8 hex categories as 512 px raster tiles (204 = no hex in the tile): the 3D terrain view,
    and the 2D country view with a coverage filter (emph=1: bigger opaque dots at small zooms).
    style=outline: coloured outlines over a faint tint, used on the photo-like backgrounds.
    blank=1: an empty tile is a transparent 1 px PNG instead of 204 (CesiumJS reports 204 as a failed tile)."""
    if not (0 <= z <= 16 and 0 <= x < 2 ** z and 0 <= y < 2 ** z):
        raise HTTPException(400, "tile out of range")
    hidden = frozenset(c for c in hide.split(",") if c in webdata.CATEGORIES)
    png = _hex_tiles().png(z, x, y, hidden, style == "outline", emph)
    if png is None and blank:
        from gapmap.hextiles import blank_png
        png = blank_png()
    if png is None:
        return Response(status_code=204)
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


@lru_cache(maxsize=1)
def _rf():
    """DEM sampler and backhaul link ends for the coverage scenario (loaded on first use)."""
    from gapmap import rf
    data = get_data()
    return rf.Dem(cfg["paths"]["raw"] / "dem"), rf.backhaul_candidates(data.lte, data.telecom)


def _rf_profile(profile: str) -> dict:
    from gapmap import rf
    p = rf.resolve_profile(cfg.get("rf", {}).get("profiles", {}), profile)
    if p is None:
        raise HTTPException(400, f"unknown profile {profile!r}; use one of {sorted(cfg['rf']['profiles'])}")
    return p


def _check_point(lat: float, lon: float):
    if not (34.0 <= lat <= 43.0 and 25.0 <= lon <= 46.0):
        raise HTTPException(400, "point outside Türkiye's surroundings")


@app.get("/api/simulate")
def simulate(lat: float, lon: float, profile: str = "lte800"):
    """Illustrative coverage scenario: a new 4G / 4.5G / 5G site at (lat, lon) vs adding the same
    layer to a nearby existing 4G site; signal bands per inhabited hex, backhaul line of sight.
    No speeds, no costs."""
    from gapmap import rf
    _check_point(lat, lon)
    p = _rf_profile(profile)
    dem, masts = _rf()
    if not dem.available:
        raise HTTPException(503, "No DEM tiles - run scripts/download_dem.py")
    data = get_data()
    s = rf.scenario(data.fine, dem, lat, lon, p, cfg["rf"], cfg["context"]["places"], lte=data.lte, masts=masts,
                    hex_res=cfg["grid"]["analysis_resolution"])
    return {**rf.scenario_json(s, p, cfg["rf"]), "profile": profile, "profiles": {k: v["label"] for k, v in cfg["rf"]["profiles"].items()}}


@app.get("/api/coverage")
def coverage(lat: float, lon: float, profile: str = "lte800"):
    """Signal bands around one site (e.g. an existing 4G site shown as an upgrade option)."""
    from gapmap import rf
    _check_point(lat, lon)
    p = _rf_profile(profile)
    dem, _ = _rf()
    cov = rf.coverage(get_data().fine, dem, lat, lon, p, cfg["rf"], cfg["context"]["places"], cfg["grid"]["analysis_resolution"])
    return {"lat": lat, "lon": lon, "summary": rf.summary_json(rf.summarise(cov)), "hexes": rf.hexes_json(cov)}


@app.get("/api/sites")
def sites():
    data = get_data()
    if data.sites is None:
        raise HTTPException(503, "No expansion zones yet – run scripts/select_sites.py")
    if "sites" not in data.cache:
        g = webdata.site_geojson(data.sites, data.coverage_k)
        look = stats_report.zone_look_points(data)        # Street View point: the zone's most populous hex
        for f in g["features"]:
            f["properties"]["look"] = look.get(f["properties"]["rank"])
        data.cache["sites"] = g
    return data.cache["sites"]


def _report_context(rank: int) -> dict:
    z = zone_report.report_data(get_data(), rank)
    if z is None:
        raise HTTPException(404, f"No expansion zone with rank {rank}")
    return {"z": z, "metrics": zone_report.load_metrics(cfg["paths"]["processed"])}


@app.get("/report/zone/{rank:int}", response_class=HTMLResponse)   # :int so "1.pdf" goes to the PDF route
def zone_report_html(rank: int):
    """'Why this zone?' report as an A4 page; the browser's Print → Save as PDF makes the PDF."""
    return HTMLResponse(render_html({**_report_context(rank), "pdf_available": _pdf_available()}))


@app.get("/report/zone/{rank:int}.pdf")
def zone_report_pdf(rank: int):
    """Same report as a PDF file – only when WeasyPrint and Pango are installed."""
    if not _pdf_available():
        raise HTTPException(501, "PDF rendering needs WeasyPrint with the Pango library (not installed) – "
                                 f"open /report/zone/{rank} and use the browser's Save as PDF")
    from gapmap.report import render_pdf

    return Response(render_pdf(_report_context(rank)), media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="gapmap_zone_{rank}.pdf"'})


# Stats reports of the inspector card (src/gapmap/stats_report.py). The .pdf routes come first:
# the HTML routes' path parameters would also match "<key>.pdf".
def _pdf_response(context: dict, template: str, filename: str) -> Response:
    if not _pdf_available():
        raise HTTPException(501, "PDF rendering needs WeasyPrint with the Pango library (not installed) – "
                                 "open the HTML report and use the browser's Save as PDF")
    from gapmap.report import render_pdf

    safe = "".join(c if c.isascii() and (c.isalnum() or c in "-_") else "_" for c in filename)
    return Response(render_pdf(context, template=template), media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{safe}.pdf"'})


def _hex_context(h3_id: str) -> dict:
    r = stats_report.hex_report_data(get_data(), h3_id)
    if r is None:
        raise HTTPException(404, "Unknown or uninhabited hex")
    return {"r": r, "pdf_available": _pdf_available()}


def _area_context(kind: str, key: str) -> dict:
    r = stats_report.area_report_data(get_data(), kind, key)
    if r is None:
        raise HTTPException(404, f"Unknown {kind} '{key}'")
    return {"r": r, "pdf_available": _pdf_available(), "pdf_url": f"/report/{kind}/{quote(key)}.pdf"}


@app.get("/report/hex/{h3_id}.pdf")
def hex_report_pdf(h3_id: str):
    return _pdf_response(_hex_context(h3_id), "hex_report.html", f"gapmap_hex_{h3_id}")


@app.get("/report/hex/{h3_id}", response_class=HTMLResponse)
def hex_report_html(h3_id: str):
    """Hexagon fact sheet (one A4 page)."""
    return HTMLResponse(render_html(_hex_context(h3_id), "hex_report.html"))


@app.get("/report/province/{name}.pdf")
def province_report_pdf(name: str):
    return _pdf_response(_area_context("province", name), "area_report.html", f"gapmap_province_{name}")


@app.get("/report/province/{name}", response_class=HTMLResponse)
def province_report_html(name: str):
    """Province summary (A4)."""
    return HTMLResponse(render_html(_area_context("province", name), "area_report.html"))


@app.get("/report/district/{key:path}.pdf")
def district_report_pdf(key: str):
    return _pdf_response(_area_context("district", key), "area_report.html", f"gapmap_district_{key}")


@app.get("/report/district/{key:path}", response_class=HTMLResponse)
def district_report_html(key: str):
    """District summary (A4); key = district_key, e.g. sanliurfa/siverek."""
    return HTMLResponse(render_html(_area_context("district", key), "area_report.html"))
