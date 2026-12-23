"""Download Meta RWI (Turkey CSV) and EU JRC GHSL built-up height / volume tiles.

Usage:  python scripts/download_ghsl_rwi.py          (~4 MB + 12 zips of 10–14 MB, cached)
Writes: data/raw/rwi/turkey_relative_wealth_index.csv
        data/raw/ghsl/GHS_BUILT_H_ANBH_E2018_..._R{r}_C{c}.tif   average net building height (m), 2018
        data/raw/ghsl/GHS_BUILT_V_E2020_..._R{r}_C{c}.tif        built-up volume (m³ per 100 m pixel), 2020
Sources: HDX "Turkey: Relative Wealth Index" (CC BY-NC 4.0); GHSL R2023A, World Mollweide 100 m
(CC BY 4.0, European Commission JRC). Adapted from Burak Evren's GapMap-Turkiye (MIT).
"""
import urllib.request
import zipfile
from pathlib import Path

from gapmap.config import load_config

RWI_URL = ("https://data.humdata.org/dataset/76f2a2ea-ba50-40f5-b79c-db95d668b843/resource/"
           "bcc0e3ee-f03a-409b-9a53-5e68540b1ba8/download/turkey_relative_wealth_index.csv")
GHSL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
PRODUCTS = {
    "height": "GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/"
              "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R{r}_C{c}.zip",
    "volume": "GHS_BUILT_V_GLOBE_R2023A/GHS_BUILT_V_E2020_GLOBE_R2023A_54009_100/V1-0/tiles/"
              "GHS_BUILT_V_E2020_GLOBE_R2023A_54009_100_V1_0_R{r}_C{c}.zip",
}
UA = {"User-Agent": "GapMap-research/1.0"}


def fetch(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as resp, tmp.open("wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dst)


def main() -> None:
    cfg = load_config()
    raw = cfg["paths"]["raw"]
    rwi = raw / "rwi" / "turkey_relative_wealth_index.csv"
    if not rwi.exists():
        fetch(RWI_URL, rwi)
    print(f"RWI: {rwi} ({rwi.stat().st_size / 1e6:.1f} MB)")

    out = raw / "ghsl"
    for kind, pattern in PRODUCTS.items():
        for r, c in cfg["layers"]["ghsl_tiles"]:
            rel = pattern.format(r=r, c=c)
            tif = out / Path(rel).name.replace(".zip", ".tif")
            if tif.exists():
                continue
            zpath = out / Path(rel).name
            fetch(GHSL + rel, zpath)
            with zipfile.ZipFile(zpath) as zf:
                member = next(m for m in zf.namelist() if m.lower().endswith(".tif"))
                tif.write_bytes(zf.read(member))     # by name only: no paths taken from the zip
            zpath.unlink()
            print(f"GHSL {kind}: {tif.name} ({tif.stat().st_size / 1e6:.1f} MB)", flush=True)
    print(f"GHSL tiles in {out}: {len(list(out.glob('*.tif')))}")


if __name__ == "__main__":
    main()
