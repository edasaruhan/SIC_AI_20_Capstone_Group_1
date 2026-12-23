"""Meta Relative Wealth Index (RWI) -> H3 cells.

RWI (Chi et al., PNAS 2022) is published per ~2.4 km Bing tile (zoom 14) as a CSV with
latitude, longitude, quadkey, rwi, error; tiles exist only where people live. Each hex gets an
inverse-distance-weighted mean of the k nearest tile centres within max_km (w = 1 / (d + 0.5)²),
else the nearest tile within fallback_km (coast, islands), else NaN.
Licence: CC BY-NC 4.0 (non-commercial) – attribute Meta Data for Good / Chi et al.
Adapted from Burak Evren's GapMap-Turkiye (src/gapmap/wealth_ghsl.py, MIT).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

KM_PER_DEG = 111.32


def project_km(lat, lon, lat0: float) -> np.ndarray:
    """Equirectangular x / y in km around lat0 (fine for nearest-neighbour search in Turkey)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    return np.column_stack([lon * KM_PER_DEG * np.cos(np.radians(lat0)), lat * KM_PER_DEG])


def rwi_to_cells(rwi: pd.DataFrame, cells: pd.DataFrame, *, k: int = 4, max_km: float = 6.0,
                 fallback_km: float = 30.0) -> pd.DataFrame:
    """rwi: columns latitude, longitude, rwi (+ error). cells: h3, lat, lon.

    Returns h3, rwi, rwi_error, rwi_dist_km (distance to the nearest RWI tile centre).
    """
    r = rwi.dropna(subset=["latitude", "longitude", "rwi"]).reset_index(drop=True)
    n = len(cells)
    if n == 0 or r.empty:
        return pd.DataFrame({"h3": cells["h3"].to_numpy(), "rwi": np.nan, "rwi_error": np.nan,
                             "rwi_dist_km": np.nan})
    lat0 = float(r["latitude"].mean())
    tree = cKDTree(project_km(r["latitude"], r["longitude"], lat0))
    q = project_km(cells["lat"], cells["lon"], lat0)
    kq = min(int(k), len(r))
    d, i = tree.query(q, k=kq)
    if kq == 1:
        d, i = d[:, None], i[:, None]
    val = r["rwi"].to_numpy(float)[i]
    err = (r["error"].to_numpy(float) if "error" in r else np.full(len(r), np.nan))[i]

    w = np.where(d <= max_km, 1.0 / (d + 0.5) ** 2, 0.0)
    ws = w.sum(axis=1)
    has = ws > 0
    out_v = np.full(n, np.nan)
    out_e = np.full(n, np.nan)
    out_v[has] = (w[has] * val[has]).sum(axis=1) / ws[has]
    we = np.where(np.isfinite(err), w, 0.0)
    wes = we.sum(axis=1)
    ok = has & (wes > 0)
    out_e[ok] = (we[ok] * np.nan_to_num(err[ok])).sum(axis=1) / wes[ok]
    fb = ~has & (d[:, 0] <= fallback_km)
    out_v[fb] = val[fb, 0]
    out_e[fb] = err[fb, 0]
    return pd.DataFrame({"h3": cells["h3"].to_numpy(), "rwi": np.round(out_v, 4),
                         "rwi_error": np.round(out_e, 4), "rwi_dist_km": np.round(d[:, 0], 2)})
