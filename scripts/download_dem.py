"""Download Copernicus DEM GLO-90 tiles covering Turkey (AWS open data, no account needed).

Usage:  python scripts/download_dem.py [--workers 4]
Writes: data/raw/dem/Copernicus_DSM_COG_30_N{lat}_00_E{lon}_00_DEM.tif  (1°×1° tiles, ~5 MB each)
Re-running skips tiles already complete. Tiles that are all sea do not exist (HTTP 404) – skipped.
Licence: Copernicus DEM © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018,
provided under COPERNICUS by the European Union and ESA; all rights reserved (free use with attribution).
"""
import argparse
import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from shapely.geometry import box, shape

from gapmap.config import load_config

BASE = "https://copernicus-dem-90m.s3.amazonaws.com"


def tile_name(lat: int, lon: int) -> str:
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"Copernicus_DSM_COG_30_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def tiles_for(geom) -> list[tuple[int, int]]:
    x0, y0, x1, y1 = geom.bounds
    return [(la, lo) for la in range(math.floor(y0), math.ceil(y1))
            for lo in range(math.floor(x0), math.ceil(x1)) if geom.intersects(box(lo, la, lo + 1, la + 1))]


def fetch(name: str, out_dir, retries: int = 5) -> str:
    path = out_dir / f"{name}.tif"
    url = f"{BASE}/{name}/{name}.tif"
    for attempt in range(1, retries + 1):
        try:
            head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
            size = int(head.headers["Content-Length"])
            if path.exists() and path.stat().st_size == size:
                return "skip"
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(path)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):          # no tile (all sea); S3 answers 403 for missing keys
                return "none"
            err = e
        except Exception as e:                # network reset, timeout, short file
            err = e
        time.sleep(5 * attempt)
    return f"failed: {err}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config()
    gj = json.loads(cfg["paths"]["boundary"].read_text(encoding="utf-8"))
    geom = shape(gj["features"][0]["geometry"] if gj.get("type") == "FeatureCollection" else gj)
    out_dir = cfg["paths"]["raw"] / "dem"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [tile_name(la, lo) for la, lo in tiles_for(geom)]
    print(f"{len(names)} tiles touch Turkey -> {out_dir}", flush=True)
    counts, t0 = {}, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, n, out_dir): n for n in names}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            key = res.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
            if key == "failed":
                print("  ", futs[fut], res, flush=True)
            if i % 20 == 0 or i == len(names):
                print(f"  {i}/{len(names)} {counts} ({time.time() - t0:.0f} s)", flush=True)
    mb = sum(p.stat().st_size for p in out_dir.glob("*.tif")) / 2**20
    print(f"done: {counts}, {mb:,.0f} MB on disk")
    if counts.get("failed"):
        raise SystemExit("Some tiles failed – run the script again to retry them")


if __name__ == "__main__":
    main()
