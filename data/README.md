# Data

Only the small official tables in `reference/` are committed (see `reference/README.md`). Everything
else in `data/` stays out of Git (see `.gitignore`): the files are large and have their own licences. Every team member downloads them with the steps below.

| Folder | Contents |
|---|---|
| `raw/` | Files exactly as downloaded |
| `interim/` | Cleaned / clipped / gridded intermediate files (Parquet) |
| `processed/` | Model-ready tables and `predictions.parquet` used by the app |
| `external/` | Boundaries and other reference files |

## 1. Turkey outline – `external/turkey_adm0.geojson`
Download Turkey ADM0 (country) GeoJSON from geoBoundaries:
<https://www.geoboundaries.org/api/current/gbOpen/TUR/ADM0/> → open the `gjDownloadURL` link,
save as `data/external/turkey_adm0.geojson`. (ADM1 = provinces, useful for validation maps.)

### Province outlines – `external/turkey_adm1.geojson`
Same site, ADM1 level: <https://www.geoboundaries.org/api/current/gbOpen/TUR/ADM1/> → open the
`gjDownloadURL` link, save as `data/external/turkey_adm1.geojson`. Used to attach BTK province
statistics (`data/reference/btk_province_2025.csv`) to every hex.

### District outlines – `external/turkey_adm2.geojson`
Same site, ADM2 level: <https://www.geoboundaries.org/api/current/gbOpen/TUR/ADM2/> → `gjDownloadURL`
(973 districts, from OSM, ODbL). Some OSM names differ from the official ones ("Imbros", "Prince
Islands", "Gediz Merkez"); `gapmap.districts.district_key` maps all 973 to the SEGE / TÜİK list.
SEGE-2022 report PDF (only to re-extract `data/reference/sege_2022_district.csv`):
<https://www.geka.gov.tr/uploads/news_v/sege-2022.pdf> → `raw/sege/sege-2022.pdf`.

## 2. Ookla Speedtest tiles – `scripts/download_ookla.py`
Quarterly Parquet files, fixed and mobile, zoom-16 tiles (~610 m).
Fields: `quadkey, tile, tile_x, tile_y, avg_d_kbps, avg_u_kbps, avg_lat_ms, avg_lat_down_ms,
avg_lat_up_ms, tests, devices`. **Speeds are averages of all tests in a tile.**
URL pattern:
`https://ookla-open-data.s3.amazonaws.com/parquet/performance/type={fixed|mobile}/year={YYYY}/quarter={Q}/{YYYY}-{MM}-01_performance_{type}_tiles.parquet`

## 3. OpenCelliD – `scripts/download_opencellid.py`
Create a free account at <https://opencellid.org>, copy the API token into `.env`
(`OPENCELLID_TOKEN=...`). The script downloads `286.csv.gz` (Turkey).

## 4. WorldPop population
<https://hub.worldpop.org/geodata/listing?id=135> (Population Counts, individual countries
2015–2030, 100 m, constrained, R2025A) → **Turkiye** → 2025 GeoTIFF. Save it in `raw/worldpop/`,
then run `python scripts/build_population.py`. Licence CC BY 4.0.

## 5. OpenStreetMap
<https://download.geofabrik.de/europe/turkey-latest.osm.pbf> → save to `raw/osm/`.

## 6. Copernicus DEM GLO-90 – `scripts/download_dem.py`
AWS open data, no account needed. The script downloads the 118 tiles that cover Turkey (~460 MB)
to `raw/dem/`. Used for the terrain facts in the app and the coverage scenario, not by the model.

## 7. Extra layers (tested as model features, not adopted; some are map layers in the app)
- Overture Maps buildings: read remotely from `s3://overturemaps-us-west-2/release/<release>/theme=buildings/`
  by `scripts/build_buildings.py` (DuckDB; release in `config.yaml` → `layers.overture_release`).
  CDLA-Permissive-2.0, OSM-derived parts ODbL.
- Meta Relative Wealth Index (HDX, Turkey CSV, CC BY-NC 4.0) → `raw/rwi/`, and EU JRC GHSL R2023A
  built-up height (2018) and volume (2020) 100 m tiles (CC BY 4.0) → `raw/ghsl/`:
  `scripts/download_ghsl_rwi.py`.
- VIIRS night lights, EOG annual VNL V2 (CC BY 4.0): free account at
  <https://eogdata.mines.edu/products/register/> (browser downloads only; scripted access is paid),
  then <https://eogdata.mines.edu/products/vnl/> → Annual VNL V2 → newest year →
  `VNL_npp_<year>_global_vcmslcfg_v2_*.average_masked.dat.tif.gz` (~340 MB) → `raw/viirs/`, keep it
  gzipped. `scripts/build_viirs.py` cuts the Turkey window once.
- Mozilla Location Service final cell export (2014–2024, CC0) → `raw/mls/`
  (archive.org `MLS_Full_Cell_Export_Final`, 1.57 GB).

## 8. Validation (official statistics)
- BTK province bulletin (fixed / fibre / mobile broadband per province, 2020–2025)
- BTK quarterly market reports
- TÜİK household ICT usage survey (Internet use by region)

Links are in `docs/deliverables/GapMap_Turkiye_Literature_Data_Technology.docx` (Part 2, references).
