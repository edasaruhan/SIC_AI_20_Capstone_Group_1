"""Backgrounds of the web map: satellite imagery and the CARTO base map.

Esri World Imagery (sub-metre in Turkish cities and most villages, zoom 18 everywhere checked) when
an ArcGIS Location Platform API key is set as ESRI_API_KEY (environment or .env), else the keyless
EOxCloudless Sentinel-2 2025 mosaic (10 m).

Esri terms (ArcGIS Location Platform Agreement E204, rev. 21 Nov 2025, art. 3.1 d): tiles are for
visualisation inside our app only, one request serves one user (the browser fetches the tiles
itself; the API must not proxy or cache them), caching only as the HTTP cache headers allow, and
the map must credit Esri and its data sources. Free tier: 2 M basemap tiles a month. The key is
sent to the browser (that is how Esri client keys work) – restrict it to the app's referrer URLs
in the ArcGIS dashboard. The tile URL and the data credit come from Esri's own "arcgis/imagery"
basemap style (Basemap Styles service v2, read 2 Dec 2026).

CARTO Positron (streets and place names): since 25 Sep 2026 CARTO's raster tiles need an API key; its
vector styles, which this map uses, still load without one, but CARTO may extend the rule to them
(docs.carto.com/faqs/carto-basemaps, read 2 Jan 2027). With CARTO_KEY set the style is requested with
the key. Keys are free for non-commercial use and can be restricted to the app's address.
"""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

from gapmap.config import REPO_ROOT

ESRI_TILES = "https://ibasemaps-api.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ESRI_CREDIT = ("Powered by <a href=\"https://www.esri.com\" target=\"_blank\" rel=\"noopener\">Esri</a> · "
               "Source: Esri, Vantor, GeoEye, Earthstar Geographics, CNES/Airbus DS, USDA, USGS, AeroGRID, IGN, "
               "and the GIS User Community")
EOX_TILES = ("https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2025_3857/default/GoogleMapsCompatible/"
             "{z}/{y}/{x}.jpg")
EOX_CREDIT = ("<a href=\"https://cloudless.eox.at\" target=\"_blank\" rel=\"noopener\">EOxCloudless</a> by EOX IT "
              "Services GmbH (Contains modified Copernicus Sentinel data 2025), CC BY-NC-SA 4.0")


CARTO_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"


def env_value(name: str, env_file: Path | None = None) -> str | None:
    """A setting from the environment, else from the repo's .env file (KEY=value lines)."""
    value = os.environ.get(name)
    if value:
        return value.strip()
    path = env_file or REPO_ROOT / ".env"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() == name and v.strip():
            return v.strip().strip('"').strip("'")
    return None


def basemap_style(env_file: Path | None = None) -> str:
    """URL of the base map style, with the CARTO key when CARTO_KEY is set."""
    key = env_value("CARTO_KEY", env_file)
    return f"{CARTO_STYLE}?key={quote(key, safe='')}" if key else CARTO_STYLE


def satellite(env_file: Path | None = None) -> dict:
    """MapLibre raster-source settings plus a short description for the layer panel."""
    key = env_value("ESRI_API_KEY", env_file)
    if key:
        return {"provider": "esri", "tiles": [f"{ESRI_TILES}?token={key}"], "tileSize": 256, "maxzoom": 18,
                "attribution": ESRI_CREDIT,
                "note": "Esri World Imagery: satellite and aerial photos, sharp enough to see single houses and "
                        "trees when zoomed in (image dates differ from place to place). On this background the "
                        "hexes are drawn as coloured outlines."}
    return {"provider": "eox", "tiles": [EOX_TILES], "tileSize": 256, "maxzoom": 14, "attribution": EOX_CREDIT,
            "note": "Sentinel-2 cloudless mosaic 2025 (EOX, modified Copernicus Sentinel data; CC BY-NC-SA 4.0), "
                    "10 m pixels: villages and fields, not single houses (the hex panel's Satellite link opens a "
                    "sharper view). Set ESRI_API_KEY in .env for sharper Esri imagery. On this background "
                    "the hexes are drawn as coloured outlines."}
