# GapMap Türkiye 🇹🇷📶
**An explainable AI planner for broadband expansion in Turkey**

*SIC 20 AI Capstone · Group 1 · Samsung Innovation Campus*
*Team: Yağız Sedat Metin, Burak Evren*

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![SDG 9](https://img.shields.io/badge/UN%20SDG-9.c-FD6925)
![Status](https://img.shields.io/badge/status-in%20development-orange)

![GapMap Türkiye web app: the whole country, coloured by the share of gap-weighted people](docs/img/app/overview.jpg)

GapMap Türkiye splits Turkey into 979,081 hexagons, estimates for every inhabited hexagon
without enough speed tests how likely its fixed broadband is below **10 Mb/s** (the
**gap score**), explains each estimate in plain language, and recommends **50 expansion
zones** where new infrastructure would reach the most people. Everything is explored in a
web map: click any hexagon, zone, district or province for its facts, the reasons behind the
score, a printable PDF and Street View, or simulate a 4G / 5G site there.

**Contents:** [Why](#why--sdg-9-target-9c) · [The web app](#the-web-app) ·
[Key findings](#key-findings-so-far) · [How it works](#how-it-works) ·
[Quick start](#quick-start) · [Data sources](#data-sources) · [Roadmap](#roadmap)

---

## Why – SDG 9, Target 9.c
SDG Target 9.c calls for universal and affordable Internet access. The ITU / UN Tech Envoy
2030 targets set **10 Mb/s** as the minimum for fixed broadband. We use this as our threshold:
a hexagon whose speed is below 10 Mb/s is **underserved**.

Official Turkish statistics (BTK, TÜİK) are published only per province or region. They cannot
show *where inside a province* the gaps are. GapMap works at H3 resolution 8 (≈ 0.8 km² per
hexagon in Turkey).

## The web app
`uvicorn app.backend.main:app` → http://127.0.0.1:8000 – FastAPI backend, one HTML page with
MapLibre GL + deck.gl (no build step). All screenshots below are from the running app.

### First visit: what the map shows
A short **introduction** opens on the first visit: what the map shows (with live counts), the colour key, how to use it, and the main terms. The **?** button in the panel brings it back. Every term on the screen – gap score, high / medium / low gap, sparse, gap-weighted people, chance below 10 Mb/s – has a small **ⓘ** that explains it in one sentence on hover or tap.

![Introduction dialog](docs/img/app/intro.jpg)

**Colours.** Red = measured below 10 Mb/s (*underserved*), grey = measured at 10 Mb/s or more
(*served*). Purple = hexagons with fewer than 5 tests, by **gap band**: dark = top 10% of the gap
score (*high gap*), mid = next 20%, light = the other 70%. Grey outlines = *sparse* hexagons
(≤ 15 people, not ranked). Black numbered outlines = the 50 expansion zones. The map adapts to
the zoom: country summary cells (res 5) → res 6 → res 7 → single res-8 hexagons (~0.8 km²)
from zoom 9.

### Find the gaps
**Coverage filter** – All / Underserved / High gap / All gaps / Served. Zoomed out, a filter shows every res-8 hexagon of the chosen categories as a dot, e.g. all 20,388 high-gap hexagons in Türkiye. Legend rows switch single categories on and off and show hexagons · people per category. **Province focus** flies to a province and opens its card. **Search** (offline, no geocoding service): 81 provinces, 973 districts, villages, hamlets and neighbourhoods (mahalle) from OpenStreetMap, named schools / hospitals / universities, `lat, lon` and H3 ids – Turkish letters and "Mahallesi" optional; add the district or province to narrow a common name down (`Fırat Siverek`).

![High-gap filter at country zoom](docs/img/app/filter_high.jpg)

### Click a hexagon
The **card** shows the nearest place, district and province, the gap score and its rank, the **calibrated chance** that the hexagon measures below 10 Mb/s once it gets enough tests, people (WorldPop 2025) and speed tests. Below: **why the gap score is higher (or lower) here** – the top SHAP reasons in plain language compared with a typical unmeasured hexagon, e.g. *"Measured hexes within ~4 km: mean 16.6 Mb/s, 24% of 408 tests below 10 Mb/s (typical unmeasured hex: 27.8 Mb/s, 1% below 10 Mb/s)"*, plus what lowers the score; every inhabited hexagon gets them, its 2026 measurement if it got one, **what is around** (schools, hospitals, health centres, pharmacies mapped in OSM, rivers, lakes, peaks, bridges, terrain), the hexagon compared with all inhabited hexagons, and its neighbourhood. Measured hexagons show their measured speed on a scale against 10 Mb/s. **Stats PDF** = one A4 page; **Street View** opens the nearest Google panorama to the clicked point in the app.

![Hexagon card](docs/img/app/hex_card.jpg)

### Expansion zones, districts and provinces
The **Zones** tab lists the 50 expansion zones (greedy maximal coverage of gap-weighted people at res 6). Selecting a zone, district or province draws its outline with a spotlight and opens a card with its numbers (people by status, gap-weighted people, people in high-gap hexagons, measured slow hexagons). Each has a PDF report – the zone report is the two-page **"Why this zone?"**.

![Expansion zone 14](docs/img/app/zone.jpg)

![Zone report (2 pages) and province summary](docs/img/app/reports.jpg)
*Left: "Why this zone?" report for zone 14 (Şanlıurfa, 2 A4 pages: map, people by status, reasons,
the unmeasured hexagons with the largest gap, comparison with Türkiye, what is in and around the
zone, how reliable the gap score is). Right: one-page province summary (also for districts and
single hexagons). PDFs are rendered with WeasyPrint; the same pages print from the browser.*

### Coverage scenario (illustrative)
**"Simulate a site here"** in a hexagon's card estimates the outdoor signal (RSRP bands good / fair / weak / none) at every inhabited hexagon within 15 km of one new site, with the **people and gap-weighted people per band**. Profiles: 4G 800 MHz, 4G 1800 MHz, 4.5G (800 + 1800 MHz carrier aggregation), 5G 700 MHz and 5G 3.5 GHz. Path loss: Okumura-Hata / COST-231 Hata (3GPP TR 38.901 RMa / UMa for 3.5 GHz) plus one knife edge over the Copernicus DEM. The card compares a **new site** with **upgrading a nearby existing 4G site** (shown on the map with "Show") and checks **backhaul** (fibre to a mapped exchange or a microwave line of sight to a mast). No speeds and no costs; tower positions are estimates – an illustration, not a coverage plan.

![Coverage scenario from one site](docs/img/app/scenario.jpg)

### Backgrounds, 3D and layers
The bar above the map switches the background – **Map**, **Physical** (elevation colours + relief), **Satellite** (Esri World Imagery with an `ESRI_API_KEY`, else the 10 m Sentinel-2 cloudless mosaic by EOX) and **Night lights** – turns the hexagons on / off and starts the **3D** view at the same place (CesiumJS): Cesium World
Terrain, the chosen background as imagery and the hexagons draped
on the ground; the panel, filters, zones and the hexagon card keep working. On imagery the hexagons are
drawn as coloured outlines so the ground stays visible. In 3D every background works (Physical with the same
elevation colours) and place names (cities, towns, villages, neighbourhoods from OpenStreetMap) stand on
the ground, more of them as you zoom in.

![3D view with the physical background, Rize](docs/img/app/3d.jpg)

**Night lights** = VIIRS 2025 annual radiance (Earth Observation Group), clipped to Türkiye on a dark basemap. **Layers** (in the panel): expansion zones, base stations by technology (2G / 3G / 4G / 5G and per operator, MLS + OpenCelliD; 4G = eNodeB sites; pointing at a station (within a few pixels) shows its approximate-position circle; 4.5G cannot be told apart in cell data, 5G has only ~35 reported cells so far), communication towers and telephone exchanges, schools / health / pharmacies (OSM), terrain relief, and a hexagon opacity slider. A map key in the corner explains the active background.

![Night lights](docs/img/app/night.jpg)

**Shareable links.** `#zoom/lat/lon` keeps the view; `?hex=<h3>` and `?zone=<rank>` open a
selection; `?bg=physical|satellite|night`, `?view=3d`, `?layers=stations,telecom,services,relief`
(`-zones` hides the zones) set the map. `?intro=0` skips the introduction (for screenshots).
Layer, background and filter choices are kept in the browser between visits.

**Keys (optional, in `.env`, never committed).** `CARTO_KEY` – free key for the
CARTO base map (works without one so far); `ESRI_API_KEY` – sharper satellite imagery;
`GOOGLE_STREETVIEW_KEY` (server only, Street View Static API, used for the free metadata lookup)
and `GOOGLE_MAPS_EMBED_KEY` (browser, Maps Embed API, restricted to the app's address) – the Street
View viewer inside the app; `CESIUM_ION_TOKEN` (browser, a Cesium ion token with only `assets:read` for
Cesium World Terrain, restricted to the app's address) – terrain
in the 3D view. Without them the app falls back to the EOX mosaic, a Google Maps link and flat ground
in 3D. WeasyPrint needs the Pango library for the PDF buttons (see [Quick start](#quick-start));
without it the reports still open as web pages.

### API
| Route | What |
|---|---|
| `/api/summary` | Country, provinces, zones, 2026 check, available features |
| `/api/hexes?res=&bbox=` | Hexagons or summary cells in the view |
| `/api/hex/{h3}` | One hexagon: status, gap score, chance, reasons, context, neighbourhood |
| `/api/province/{name}`, `/api/district/{key}` | Area numbers and outline |
| `/api/sites` | The 50 expansion zones (GeoJSON) |
| `/api/search?q=` | Offline search |
| `/api/points?layer=` | Base stations (`lte`, `gsm`, `umts`, `nr`), OpenCelliD cells, communication towers / exchanges, OSM services |
| `/api/simulate?lat=&lon=&profile=`, `/api/coverage` | Coverage scenario |
| `/api/streetview?lat=&lon=` | Nearest Street View panorama (needs the Google keys) |
| `/api/tiles/hexes/…png`, `/api/tiles/nightlights/…png` | Raster tiles for the 3D view (`blank=1`), the zoomed-out filter view and night lights |
| `/api/basemap.js` | Base map style (with the optional `CARTO_KEY`) |
| `/api/earth` | 3D view settings (Cesium ion token, imagery) |
| `/api/places?bbox=&types=` | Place names for the 3D view's labels |
| `/report/zone/{rank}`, `/report/hex/{h3}`, `/report/province/{name}`, `/report/district/{key}` | Reports; add `.pdf` for the PDF |

## Key findings so far
Fixed broadband, Ookla 2025 (4 quarters), H3 resolution 8:

| | Value |
|---|---|
| Hexagons covering Turkey | 979,081 |
| Hexagons with at least one fixed Ookla test | 54,457 |
| Hexagons with reliable data (≥ 5 tests) | 28,254 (2.9%) |
| Population in hexagons with reliable data | 69.5 M (80.0%) |
| Population in hexagons with **no or few tests** | **≈ 17.4 M (20.0%)** |
| Population in hexagons with **no test at all** (neither fixed nor mobile) | **9.7 M (11.2%)** in 301,540 hexagons |
| Population in reliable hexagons below 10 Mb/s | 424 k (0.6%) |
| Hexagons with ≥ 1,000 people but **zero fixed tests** | **629** (≈ 1.05 M people) |

Speed tests are concentrated in cities. The places where data is missing are mostly rural –
exactly where the model has to predict. Population: WorldPop 2025 (86.9 M on the grid, 100.9% of
the TÜİK 2025 figure of 86.1 M; the raster itself sums to 87.6 M). Speed: Speedtest® by Ookla®
open data (test averages per tile; we use the test-weighted mean per hexagon).

**Forward test on real blind spots – the main result.** The model is trained on 2025 data.
5,666 hexagons (1.9 M people) had fewer than 5 tests in 2025 but at least 5 in 2026 (Q1–Q3) –
they are exactly the kind of place the model has to predict, and none of them was a training row.

| 2026 check | ROC-AUC | PR-AUC |
|---|---|---|
| GapMap gap score (2025 model: own / earlier / neighbour tests) | **0.78** | **0.29** |
| Without neighbour tests and sparse-prior training (previous model) | 0.76 | 0.28 |
| Without own / earlier tests (OSM features only) | 0.69 | 0.21 |
| Distance to the nearest city | 0.59 | 0.13 |
| Fewer people | 0.62 | 0.14 |
| Random | 0.50 | 0.10 |

<img src="docs/img/report/roc_forward_2026.png" width="49%" alt="ROC curve of the 2026 forward test"> <img src="docs/img/report/pr_forward_2026.png" width="49%" alt="Precision-recall curve of the 2026 forward test">

| 2025 gap band | Hexagons in the 2026 test | Really below 10 Mb/s in 2026 |
|---|---|---|
| High (top 10%) | 375 | **37.1%** |
| Medium (next 20%) | 545 | 20.4% |
| Low | 4,464 | 6.2% |
| Sparse (not ranked, see below) | 282 | 17.4% |

The high band is slow **5.95×** as often as the low band. The raw score ranks well but is **not
a probability** (the high band's mean score is 0.88 against 37% really slow). It is therefore
**calibrated** with Platt scaling learned one year earlier (2024 model → its blind spots measured
in 2025) and applied to the 2025 model. In the 2026 check the calibrated chance matches: high
band 39% predicted vs 37% measured, medium 24% vs 20%, low 6% vs 6% (expected calibration error
0.110 → 0.010). The map panel shows both: the gap score for ranking and "≈ X% chance below
10 Mb/s once the hexagon gets enough tests". The ranking itself does not change. The 2026 test set leans towards the west coast;
61% of it had 1–4 tests in 2025 (vs 7% of all unmeasured hexagons), so it over-represents the
group where the own-test feature helps most. One choice was made on this same set – using the
own / earlier tests at all – so it is not fully independent; every later change (sparse-prior
training, calibration, stack) was selected on the 2024 → 2025 backtest and kept only when 2026
confirmed it. The result will be re-checked when Ookla publishes Q4 2026.

**Speed regression in the same 2026 test (R² of log download speed, 95% interval over spatial blocks):**

| Predictor | R² | Median absolute error |
|---|---|---|
| GapMap regression stack, calibrated (current) | **0.291** [0.265, 0.318] | 16.1 Mb/s |
| Same stack, uncalibrated | 0.241 | 13.7 Mb/s |
| LightGBM only, calibrated (before Dec 2026) | 0.283 [0.255, 0.310] | 16.5 Mb/s |
| Previous model (own / earlier tests, dense earlier tests in training) | 0.175 | 13.5 Mb/s |
| Training median (47 Mb/s) | −0.076 | 29.8 Mb/s |
| Earlier-year speed of the hexagon | −0.469 | 22.4 Mb/s |

Speeds rise fast (median of well-measured hexagons: 2023 29 Mb/s, 2024 35, 2025 48, 2026 75), and
blind spots that get measured a year later are faster than the model trained on that year says.
The calibration (`src/gapmap/forward.py`) learns this shift from history only: the same model
trained on 2024 is compared with what its blind spots showed in 2025, and that line is applied to
the 2025 model. It assumes next year's rise is like last year's. Training also takes the earlier
speed of a well-measured hexagon from one random earlier quarter, so the model learns how little
one or two old tests are worth. These regression changes were chosen on the 2024 → 2025 backtest,
not on 2026.
For hexagons with no own or earlier test at all the regression stays weak (R² 0.14). The map
panel still shows measured speeds only.

The speed regression is a **stack of LightGBM, XGBoost and CatBoost** (weights 0.04 / 0.29 / 0.67,
learned on spatial out-of-fold predictions; `src/gapmap/methods.py`), adopted after the method
tests of Dec 2026 (`scripts/backtest_methods.py`: backtest R² +0.017, 2026 +0.008
[0.002, 0.013]). Inverse-propensity weighting, Empirical-Bayes rows with 3–4 tests, residual
kriging and an 8-quarter training panel (two years pooled with recency weights) were tested too
and did not help on 2026. P10–P90 speed intervals (conformalised quantile regression,
`scripts/backtest_intervals.py`) cover about 79% of the 2026 blind spots (target: 80%) only
when their margin is learned on earlier blind spots, and they are then about 8× wide (P90 / P10),
so they are not shown. The "below 10 Mb/s" classifier behind the gap score
stays LightGBM (TreeSHAP reasons). Labelling unmeasured hexagons by "predicted speed < 10 Mb/s"
was compared with the gap bands (`scripts/compare_labelling.py`): it finds only 11% of the
hexagons that turned out slow in 2026, so the bands stay.

**Checks of the 2026 test (January 2027, `scripts/validate_robustness.py`).** Neighbouring hexagons
are alike, so the 95% intervals resample whole spatial blocks (457 H3 res-4 cells), not single
hexagons.

*1. Is the model better than simple rules?* Yes. "The neighbours are slow" is the most frequent reason
in the app, so sorting by the neighbours' speed is the rule to beat. Every speed estimate below is
calibrated in the same way.

| | ROC-AUC (slow) | PR-AUC (slow) | R² (speed) |
|---|---|---|---|
| **GapMap** | **0.776** [0.756, 0.796] | **0.290** [0.249, 0.333] | **0.291** [0.265, 0.318] |
| Own 1–4 tests, else the neighbours' speed (rule) | 0.695 [0.671, 0.717] | 0.202 [0.176, 0.229] | 0.152 [0.129, 0.173] |
| LightGBM with the neighbour features only | 0.669 [0.645, 0.693] | 0.195 [0.166, 0.229] | 0.150 [0.126, 0.174] |
| Neighbours' speed (rule) | 0.656 [0.630, 0.680] | 0.178 [0.154, 0.205] | 0.130 [0.109, 0.150] |

On the same resamples every one of them is below GapMap in all three columns (no interval of the
difference reaches 0).

*2. What about places where nobody has ever tested?* This is the **main weakness**. 49% of the people in
blind spots live in hexagons without any fixed test from 2023 Q2 to the end of 2025. There the gap
score is only a weak guide:

| Blind spots | 2026 test hexagons | Really slow | ROC-AUC, GapMap | ROC-AUC, neighbours' speed |
|---|---|---|---|---|
| With own or earlier tests | 4,550 | 8.9% | 0.801 [0.779, 0.823] | 0.664 |
| **Never tested** | 1,116 | 15.2% | **0.638** [0.591, 0.682] | 0.621 |

Never-tested hexagons are slow more often, and the model ranks them little better than the neighbours'
speed alone. They are also only 20% of the test hexagons, so the overall 0.776 is probably too
optimistic for the blind spots as a whole. These are the places where field measurements would help most.

*3. Were the intervals too narrow?* Hardly: R² [0.268, 0.313] with single hexagons becomes
[0.265, 0.318] with blocks, ROC-AUC [0.758, 0.795] becomes [0.756, 0.796]. (The intervals of the
rejected data layers further down still resample single hexagons.)

*4. Are the 50 expansion zones better than a simple choice?* They find slower places, not more people:

| 50 zones chosen by | Unmeasured people covered | Hexagons measured in 2026 | Really slow | People in the slow ones |
|---|---|---|---|---|
| **GapMap** (gap-weighted people) | 1.29 M | 409 | **70 (17.1%)** | 14,551 |
| Most unmeasured people (no model) | 1.93 M | 510 | 34 (6.7%) | 10,334 |
| *All blind spots, for comparison* | | 5,666 | 577 (10.2%) | |

The hexagons measured in 2026 are not a random sample of a zone, so this is a check, not a proof. The
greedy selection reaches at least 98.3% of the best possible coverage (upper bound from a linear program).

**Own sparse tests and earlier years.** A hexagon with 1–4 tests is "unmeasured", but those few
tests still say something. The model therefore uses the hexagon's **own** test-weighted speed
and test count from its 1–4 tests (`own_log_kbps`, `own_tests`; 24,450 unmeasured hexagons,
5.6 M people) and its own speed in **earlier years**, 2023 Q2 – 2024 Q4 (`prior_log_kbps`,
`prior_tests`; 37,375 unmeasured hexagons, 7.6 M people). Together they cover 51% of the people in
unmeasured hexagons; for the other 49% (no test in any year) the gain was small (forward ROC-AUC
0.65 → 0.68 in the first version; the current model has 0.64 there, see check 2 above). To avoid a leak, training rows use one quarter with 1–4 tests as the `own` feature
and take the label from the **other** quarters (`src/gapmap/signals.py`). Speeds of measured
neighbour hexagons were also tested and added almost nothing (+0.005 ROC-AUC), so they are not
used in the first version (`scripts/compare_signals.py`); they were re-tested for the speed
regression (Dec 2026) and are now used (`nb2_*`, `nb5_*`: speed of measured hexagons within 2 and 5
rings, the hexagon itself excluded). In the SHAP reasons the own / earlier measurement only
appears when the hexagon actually has such tests.

**Spatial block cross-validation (28,254 hexagons with ≥ 5 tests):**

| | Current model, spatial CV | Random CV | Before own / earlier tests (spatial CV) |
|---|---|---|---|
| Regression R² (log download speed) | 0.62 | 0.62 | 0.32 |
| Regression R², lowest-density 25% of hexagons | 0.50 | – | 0.11 |
| Median baseline R² | 0.00 | – | 0.00 |
| "Below 10 Mb/s" classifier ROC-AUC | 0.90 | – | 0.80 |
| Classifier PR-AUC (random baseline ≈ 0.06) | 0.38 | – | 0.16 |
| Classifier ROC-AUC, lowest-density 25% | 0.82 | – | 0.64 |

**These spatial-CV numbers are inflated.** Nearly every training hexagon also has many tests in
2023–2024, so its earlier speed is close to its label even from a single quarter, and the
neighbour speeds come from the same year (`prior_log_kbps` and `nb2_log_kbps` carry 38% and 25%
of the regression's gain). The hexagons the model really has to predict mostly have few or
no earlier tests. Use the forward test above as the honest measure; spatial CV is kept for
comparing feature sets.

Every new feature was tested on the same spatial folds (`scripts/compare_features.py`) and in
the forward test (`scripts/validate_forward.py`) before it was adopted. OpenStreetMap road
features (distance to main / secondary roads, road length around the hexagon) and the share of
industrial / airport / military land improved both. Rejected: OSM building counts (mapping
varies about 55× per person between provinces, so the feature measures mapping effort, not
housing), OSM telecom exchanges (only 57 mapped), and terrain slope / ruggedness from the
Copernicus DEM (a small spatial-CV gain, but slightly worse in the forward test; flat plains
and steep land are both slower than gently sloped towns). Further data layers – Overture building
footprints, GHSL built-up height / volume, VIIRS night lights, the Meta wealth index, the MLS cell
registry, OSM power lines / railways / motorways and public institutions – were tested the same way
(`scripts/backtest_features.py`) and not adopted: the best set (buildings + GHSL + night lights) gained
R² +0.016 [0.007, 0.025] on the 2024 → 2025 backtest but only +0.005 [−0.002, 0.013] on 2026, with
ROC-AUC −0.006 [−0.012, 0.001].

The classifier's yes/no flags have low precision. Unmeasured
hexagons therefore get a **gap score and a relative gap band** (high = top 10%, medium = next
20%), not an "underserved" label. **Sparse hexagons** – at most 15 people and fewer than 100
together with their 6 neighbours (137 k hexagons, 0.59 M people) – are left out of the bands and
the expansion zones: before this rule, near-empty hexagons filled three quarters of the high band.
They still count in the population totals and are drawn as outlines on the map. They are not
"fine": 17% of the sparse hexagons that got enough tests in 2026 were below 10 Mb/s. Single-hexagon rankings are sensitive to the feature set (only
about half of the high-gap band stayed the same when roads were added, and again when
own / earlier tests were added), while the provinces and
regions with the largest gaps stayed stable – read the map as regional priorities. The model is still
weakest in sparsely populated hexagons.

## How it works

```mermaid
flowchart LR
    A[Ookla speed tiles<br/>2025] --> G[H3 grid<br/>res 8]
    H[Ookla 2023-24<br/>earlier tests] --> F
    B[OpenCelliD sites] --> F
    C[WorldPop] --> F
    D[OSM roads] --> F
    E[Copernicus DEM<br/>tested, not used] -.-> F
    G --> F[Features per hex]
    F --> M[LightGBM classifier +<br/>LGB/XGB/CatBoost speed stack<br/>spatial CV]
    M --> S[SHAP reasons]
    M --> P[Priority score]
    P --> O[Greedy max-coverage<br/>site selection, res 6]
    S --> R[PDF reports<br/>zone / area / hex]
    O --> W[Web map<br/>FastAPI + MapLibre/deck.gl]
    R --> W
```

| Step | What | Where in code |
|---|---|---|
| 1. Grid | Turkey → H3 hexagons (res 8 = 979,081 cells for prediction, res 6 = 19,992 cells for siting; geoBoundaries outline) | `src/gapmap/grid.py` |
| 2. Speed data | Ookla tiles → test-weighted mean speed per hex | `src/gapmap/ookla.py` |
| 3. Labels | `underserved` (< 10 Mb/s), `served`, `unmeasured` (too few tests), `sparse` or `uninhabited` | `scripts/train_classifier.py`, `src/gapmap/classify.py` |
| 4. Features | Distance to nearest cell (any / 4G / per operator), cells within 5 km, population, distance to towns / cities, BTK province rates, roads, special land use, own sparse tests, earlier-year speed and neighbours' speed | `src/gapmap/features.py`, `src/gapmap/signals.py` |
| 5. Model | LightGBM "below 10 Mb/s" classifier (gap score) + LightGBM / XGBoost / CatBoost speed stack, validated with **spatial block cross-validation** and a forward test | `src/gapmap/model.py`, `src/gapmap/methods.py` |
| 6. Explain | Interventional TreeSHAP against a sample of unmeasured hexagons → top-3 reasons and what lowers the score, in plain language | `src/gapmap/reasons.py` |
| 7. Siting | Greedy maximal-coverage algorithm (≥ 63% of optimum guaranteed, ≥ 98% reached for the 50 zones) | `src/gapmap/siting.py` |
| 8. App | REST API, interactive map, search, PDF reports, Street View, coverage scenario | `app/`, `src/gapmap/webdata.py`, `zone_report.py`, `stats_report.py`, `search.py`, `streetview.py`, `rf.py` |

## Repository structure
```
├── app/
│   ├── backend/main.py        # FastAPI: map data, search, tiles, Street View, coverage scenario, reports (see "API")
│   └── frontend/index.html    # one page, no build step: MapLibre + deck.gl map, panel, cards, 3D
├── configs/config.yaml        # all parameters (resolutions, 10 Mb/s threshold, model, budget)
├── data/                      # not committed except data/reference/ – see data/README.md
│   ├── raw/  interim/  processed/  external/
├── docs/
│   ├── deliverables/          # proposal, presentation, literature/data/technology review
│   └── img/                   # README figures (img/app = app screenshots)
├── notebooks/                 # exploration only (the pipeline is in scripts/)
├── reports/templates/         # HTML / CSS of the zone, area and hexagon reports
├── scripts/                   # pipeline steps: download, build, train, explain, validate, select sites
├── src/gapmap/                # the Python package
└── tests/                     # pytest unit tests
```

## Quick start
```bash
git clone https://github.com/edasaruhan/SIC_AI_20_Capstone_Group_1.git
cd SIC_AI_20_Capstone_Group_1
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                       # makes `import gapmap` work
pytest                                                 # all tests should pass

# 1) outlines: put the geoBoundaries files in data/external/ (turkey_adm0 / adm1 / adm2.geojson, see data/README.md)
python scripts/build_grid.py                           # -> data/interim/grid_r8.parquet, grid_r6.parquet
python scripts/build_districts.py                      # district of every hex -> districts_r8.parquet

# 2) speed data (reads the global file remotely, keeps Turkey only) – one run per quarter, then combine
python scripts/download_ookla.py --type fixed --year 2025 --quarter 1   # repeat for quarters 2-4
python scripts/download_ookla.py --type fixed --year 2024 --quarter 1   # repeat for quarters 2-4 (earlier-test features)
python scripts/download_ookla.py --type fixed --year 2023 --quarter 2   # repeat for 3-4 (2023 Q1 lacks tile_x)
python scripts/combine_ookla.py --type fixed --year 2025                # -> ookla_fixed_2025_r8.parquet
python scripts/combine_ookla.py --type fixed --year 2024
python scripts/combine_ookla.py --type fixed --year 2023
# optional: mobile tests (--type mobile --year 2025, quarters 1-4) for the "no test at all" statistics
# only to re-aggregate already downloaded tiles at another resolution (no download):
# python scripts/regrid_ookla.py --res 7 [--year 2025]

# 3) cell sites (free token from opencellid.org; copy .env.example to .env –
#    optional keys there: CARTO_KEY, ESRI_API_KEY, GOOGLE_STREETVIEW_KEY, GOOGLE_MAPS_EMBED_KEY, CESIUM_ION_TOKEN)
python scripts/download_opencellid.py

# 4) population (put the WorldPop GeoTIFF in data/raw/worldpop/, see data/README.md)
python scripts/build_population.py                     # -> population_r8.parquet

# 5) OpenStreetMap (put the Geofabrik extract in data/raw/osm/, see data/README.md)
python scripts/build_landuse.py                        # industrial / airport / military areas -> landuse_r8.parquet
python scripts/build_osm_features.py                   # roads (model features) -> osm_features_r8.parquet
python scripts/build_osm_context.py                    # places, schools, health, rivers ... -> osm_context_*.parquet
                                                       #   (search, "what is around", place names in 3D)

# 6) optional layers – the app works without them, the model does not use them
python scripts/download_dem.py                         # Copernicus DEM GLO-90 (~460 MB): needed for the coverage scenario
python scripts/build_terrain.py                        #   elevation / slope in the hexagon card
python scripts/build_towers.py                         # base-station layer: MLS + OpenCelliD registry (see data/README.md)
python scripts/build_osm_infra.py                      # communication towers / telephone exchanges layer
python scripts/build_viirs.py                          # night-lights background (EOG file by hand, see data/README.md)
python scripts/build_buildings.py                      # only for the feature tests: Overture buildings (~8 min, network)
python scripts/download_ghsl_rwi.py                    # only for the feature tests: GHSL + Meta RWI
python scripts/build_ghsl_rwi.py

# 7) model table, models, reasons and expansion zones (in this order)
python scripts/build_features.py                       # -> data/processed/features_r8.parquet
python scripts/train_model.py                          # speed regression -> predictions.parquet, cv_report.csv
python scripts/train_classifier.py                     # gap score + gap band -> predictions.parquet
python scripts/explain_zones.py                        # SHAP reasons -> reasons.parquet, models/reasons_background.json (~5-7 min)
python scripts/select_sites.py                         # 50 expansion zones -> sites.parquet, sites.csv

# 8) validation
# forward test: download_ookla.py --year 2026 --quarter 1..3, then combine_ookla.py --year 2026
python scripts/validate_forward.py                     # -> validation_forward_2026*.csv (shown in the map panel)
python scripts/validate_robustness.py                  # simple rules, never-tested hexagons, block intervals, zones -> robustness_2026.md
python scripts/report_figures.py                       # ROC / PR curves of the forward test -> docs/img/report/*.png
python scripts/validate_provinces.py                   # province check vs BTK and TÜİK
python scripts/validate_districts.py                   # district check: WorldPop vs TÜİK, data / model vs SEGE-2022
# feature and method experiments (optional): backtest_features.py, backtest_methods.py, backtest_intervals.py,
# compare_features.py, compare_labelling.py, compare_signals.py

# 9) run the app
uvicorn app.backend.main:app                           # open http://127.0.0.1:8000
```
> Reports open at `http://127.0.0.1:8000/report/zone/1` (also `/report/hex/<h3>`,
> `/report/province/<name>`, `/report/district/<key>`); the **Stats PDF** button in a card downloads
> the PDF, or use the browser's **Print → Save as PDF**. Direct PDF rendering
> (`/report/zone/1.pdf`) needs WeasyPrint with the Pango library. On Windows install
> [MSYS2](https://www.msys2.org/) to `C:\msys64` and run `pacman -S mingw-w64-ucrt-x86_64-pango`
> in its shell; the app finds `C:\msys64\ucrt64\bin` by itself (or set `WEASYPRINT_DLL_DIRECTORIES`).
> Without Pango the PDF route answers 501 and the HTML report still works.

## Documentation
| Document | What it covers |
|---|---|
| [Literature, data & technology review (PDF)](docs/deliverables/GapMap_Turkiye_Literature_Data_Technology.pdf) | Part 1: literature review (21 studies, synthesis table) · Part 2: data research with BTK / TÜİK analysis · Part 3: technology comparison and choices |
| [Concept note & implementation plan (PDF)](GapMap_Concept_Note_and_Implementation_Plan.pdf) | Problem, objectives, SDG link, methodology, technology and timeline |
| [Data preparation & model exploration (PDF)](GapMap_Data_Preparation_and_Model_Exploration.pdf) | Data cleaning, feature engineering, model choice and first results |
| [Model refinement & test submission (PDF)](GapMap_Model_Refinement_and_Test_Submission.pdf) | Refinement steps, 2026 test, metrics, deployment and code |
| [Exploratory data analysis (notebook)](notebooks/01_eda.ipynb) | Where speed tests are missing, speed distribution, change 2023–2026, relation with population, roads and terrain, comparison with BTK / TÜİK / SEGE – with charts and maps |
| [Project proposal](docs/deliverables/SIC20_AI_Capstone_Idea_Proposal.docx) | One-page idea proposal |
| [Proposal presentation](docs/deliverables/SIC20_GapMap_Presentation.pptx) | Slides used to present the idea |

## Data sources
| Dataset | Use | Licence |
|---|---|---|
| [Speedtest® by Ookla® Open Data](https://github.com/teamookla/ookla-open-data) | Speed label (quarterly, ~610 m tiles) | CC BY-NC-SA 4.0 |
| [OpenCelliD](https://opencellid.org) | Cell sites, MCC 286 (Turkcell 01, Vodafone 02, Türk Telekom 03) | CC BY-SA 4.0 |
| [WorldPop](https://www.worldpop.org) | Population per 100 m cell | CC BY 4.0 |
| [OpenStreetMap](https://www.openstreetmap.org) via [Geofabrik](https://download.geofabrik.de/europe/turkey.html) | Roads, settlements, schools | ODbL |
| [Copernicus DEM GLO-90](https://registry.opendata.aws/copernicus-dem/) | Terrain facts, coverage scenario (tested as features, not used) | Copernicus licence |
| [geoBoundaries](https://www.geoboundaries.org) | Country / province / district outlines | see dataset page (ADM2: ODbL) |
| [SEGE-2022](https://www.geka.gov.tr/uploads/news_v/sege-2022.pdf) (Sanayi ve Teknoloji Bakanlığı) | District development index – validation only | public report |
| [Mozilla Location Service](https://archive.org/details/MLS_Full_Cell_Export_Final) final cell export (2014–2024) | Base-station layer in the app | CC0 |
| [Overture Maps](https://overturemaps.org) buildings | Building count and footprint per hex (tested as features, not used) | CDLA-Permissive-2.0 (OSM parts ODbL) |
| [GHSL R2023A](https://human-settlement.emergency.copernicus.eu/) | Built-up height and volume (tested as features, not used) | CC BY 4.0 |
| [VIIRS night lights, EOG VNL V2](https://eogdata.mines.edu/products/vnl/) | Night-lights background in the app (tested as a feature, not used) | CC BY 4.0 |
| [Meta Relative Wealth Index](https://data.humdata.org/dataset/76f2a2ea-ba50-40f5-b79c-db95d668b843) | Relative wealth (tested as a feature, not used) | CC BY-NC 4.0 |
| [BTK](https://www.btk.gov.tr) and [TÜİK](https://data.tuik.gov.tr) | BTK province rates (3 model features) and validation; TÜİK population for validation only | public statistics |

Map services used by the web app (loaded by the browser, nothing stored): CARTO Positron basemap,
AWS Terrain Tiles (relief, physical colours, 3D), Esri World Imagery (with a key) or EOxCloudless
Sentinel-2 2025 (satellite), Google Maps Embed / Street View (with keys). Their terms are in
[Attribution](#attribution).

Ookla data is **non-commercial** (CC BY-NC-SA). This project is academic and non-commercial.

## Roadmap
- [x] Proposal, presentation, literature / data / technology review (`docs/deliverables/`)
- [x] Repository skeleton, config, H3 grid, Ookla and OpenCelliD loaders, siting algorithm, tests
- [x] H3 grid of Turkey built (979,081 hexes at res 8, chosen over res 7 after a measured comparison)
- [x] Ookla fixed 2025 (4 quarters combined), OpenCelliD (MCC 286) and WorldPop population on the grid
- [x] First EDA: 80.0% of the population lives in hexes with reliable speed data; 9.7 M people (11.2%) in hexes with no test at all
- [x] Ookla mobile 2025
- [x] Feature table (population, neighbour population, distances to cell sites per radio/operator, sites within 5 km, fixed + mobile speed)
- [x] LightGBM regression and "below 10 Mb/s" classifier with spatial block CV
- [x] Gap score and relative gap bands, SHAP reasons in plain language
- [x] Expansion zones (greedy maximal coverage at res 6)
- [x] OSM road and special land-use features (tested by spatial-CV ablation)
- [x] Terrain features (Copernicus DEM GLO-90) tested – not adopted
- [x] Forward validation on 2026 measurements of 2025 blind spots
- [x] Checks of the 2026 test: simple rules, never-tested hexagons, spatial-block intervals, zones against a
      simple choice (`scripts/validate_robustness.py`)
- [x] Own sparse tests and earlier years (2023–2024) as features (forward ROC-AUC 0.69 → 0.76)
- [x] EDA notebook with charts and maps (`notebooks/01_eda.ipynb`)
- [x] XGBoost / CatBoost compared (and stacked for the speed regression); IPW, Empirical Bayes, kriging,
      8-quarter panel and P10–P90 intervals tested, not adopted
- [x] Validation against BTK / TÜİK province figures (81 provinces, Spearman: consistent, not confirmed)
- [x] Web app: zoom-dependent hex map (status, gap bands), expansion zones, SHAP reasons in the click panel
- [x] Web app redesign: overview KPIs and 2026 check, rich hex panel (reasons, comparison with all hexes,
      neighbourhood, 2026 measurement), zone list, province search, shareable links (`?hex=…`, `?zone=…`)
- [x] "What is around" a hexagon and a zone: nearest named place, schools / hospitals / health centres /
      pharmacies mapped in OpenStreetMap, peaks, rivers, lakes, road bridges, terrain (Copernicus DEM)
- [x] 3D terrain view: hexes, zones and the selection draped over the terrain (`?view=3d`)
- [x] 3D view with CesiumJS (replaces the MapLibre terrain mode): terrain, draped hexes, zones, selection
- [x] Map layers: OpenCelliD mobile cells, OSM schools / health / pharmacies, terrain relief (hillshade),
      Street View / Mapillary / satellite links in the hex panel; `?layers=cells,services,relief` in the URL
- [x] Offline search (provinces, districts, villages, schools / hospitals by name, `lat, lon`, H3 ids),
      district and province views with outlines, district names in the panel and the zone report,
      satellite (Esri World Imagery with `ESRI_API_KEY` in `.env`, else Sentinel-2 cloudless 2025, EOX) and
      VIIRS night-light backgrounds with a hex-opacity slider, 4G sites (MLS +
      OpenCelliD, approximate area) and OSM masts / exchanges, "the speed model agrees" note on
      high-gap hexes; map settings kept in the browser; `?bg=satellite|night`, `?layers=lte,telecom`
- [x] "Why this zone?" report: 2-page A4 page per zone (`/report/zone/<rank>`, browser → Save as PDF;
      `/report/zone/<rank>.pdf` renders directly with WeasyPrint + Pango, e.g. MSYS2 on Windows)
- [x] Illustrative 4G coverage scenario in the hex panel ("Simulate a site here"): estimated outdoor
      signal (RSRP bands, not speeds) at every inhabited hex within 15 km from Okumura-Hata / COST-231
      Hata + one knife edge (ITU-R P.526) over the Copernicus DEM, people and gap-weighted people per
      band, a new site compared with upgrading a nearby existing 4G site, and a microwave / fibre
      backhaul line-of-sight check. No speeds and no costs; tower positions are estimates
      (`src/gapmap/rf.py`, assumptions in `configs/config.yaml` → `rf`)
- [x] App: floating panel with coverage filters, province focus and a map key; physical (elevation) and
      night-light backgrounds; outline style on imagery; selection cards for hexagons, zones, districts
      and provinces with one-page Stats PDFs; Street View viewer at the nearest panorama
- [x] Coverage scenario profiles 4.5G (800 + 1800 MHz) and 5G (700 MHz, 3.5 GHz with 3GPP TR 38.901)
- [x] First-visit introduction and a glossary of the map's terms
- [ ] Final report and demo

## Team
| Name | GitHub |
|---|---|
| Yağız Sedat Metin | [@Nexlative](https://github.com/Nexlative) |
| Burak Evren | [@brkevrn](https://github.com/brkevrn) |

Programme: Samsung Innovation Campus (SIC) 20 – AI Capstone, Group 1.

## Attribution
Speedtest® by Ookla® Global Fixed and Mobile Network Performance Maps. Ookla trademarks used under
license and reprinted with permission. Map data © OpenStreetMap contributors; basemap © CARTO. Cell data © OpenCelliD.
Building footprints © Overture Maps Foundation. Built-up height / volume © European Commission, JRC
(GHSL). Night lights: Earth Observation Group, Payne Institute, Colorado School of Mines (VNL V2).
Relative Wealth Index © Meta Data for Good (Chi et al., 2022).
Terrain relief: Mapzen Terrain Tiles on AWS (SRTM and GMTED2010 courtesy of the U.S. Geological Survey).
Satellite background: Esri World Imagery (Powered by Esri; Source: Esri, Vantor, GeoEye, Earthstar
Geographics, CNES/Airbus DS, USDA, USGS, AeroGRID, IGN, and the GIS User Community), used through an
ArcGIS Location Platform API key under Esri's terms – tiles are loaded by the browser, not stored. Without
a key: EOxCloudless https://cloudless.eox.at by EOX IT Services GmbH (Contains modified Copernicus
Sentinel data 2025), CC BY-NC-SA 4.0.
Street View imagery © Google, shown through the Maps Embed API (keys required, see above).

## License
Code: [MIT](LICENSE). The code licence does not change the licences of the datasets above –
in particular, Ookla data may only be used for non-commercial purposes (CC BY-NC-SA 4.0).
