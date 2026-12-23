# Reference tables (small, committed)

`btk_province_2025.csv` – BTK, *Elektronik Haberleşme Sektörüne İlişkin İl Bazında Yıllık İstatistik
Bülteni (2020–2025)*, year 2025: fixed-broadband, fibre and mobile-broadband subscriptions for all
81 provinces. Province names are as printed by BTK (Mersin appears as İÇEL).
The 81 rows sum exactly to BTK's national fibre and mobile totals; fixed broadband sums to
20,976,324 (0.11% below the national 20,999,895 – a small number of subscriptions are not
assigned to a province).
Source: https://www.btk.gov.tr/s3/web-btk-site/7708c26c-5161-4919-8b3d-daa31d4ac8fb/2026/05/643ef9c5-2f45-413c-8f32-234877fa38d3.pdf

`sege_2022_district.csv` – Sanayi ve Teknoloji Bakanlığı, Kalkınma Ajansları Genel Müdürlüğü,
*İlçelerin Sosyo-Ekonomik Gelişmişlik Sıralaması Araştırması SEGE-2022* (2023), Ek-1: rank, province,
district, score for all 973 districts (score = first principal component of 56 variables, data
2016–2020). `tier` (1–6) follows the report's tier sizes 67 / 173 / 175 / 215 / 222 / 121 by rank
(cross-checked against the per-province tables of the report: 552 rows, no conflict).
Extracted with `scripts/extract_sege.py` from https://www.geka.gov.tr/uploads/news_v/sege-2022.pdf
(checks: ranks 1–973 complete, score falls with rank, 81 provinces). Note: SEGE includes "ADSL
subscriptions per household" (2020), so it is not fully independent of broadband measures.

`tuik_district_2025.csv` – TÜİK ADNKS 2025 registered population of all 973 districts (province,
district, population), copied from the province pages of https://www.nufusu.com/ (same secondary
source as the province table). Checks: 973 districts, every province sums exactly to
`tuik_province_2025.csv`, total 86,092,168. District names match SEGE-2022 one to one.

`tuik_province_2025.csv` – TÜİK *Adrese Dayalı Nüfus Kayıt Sistemi (ADNKS) Sonuçları, 2025*:
registered population of all 81 provinces. The 81 rows sum exactly to the official national total
86,092,168. Used only by `scripts/validate_provinces.py` (WorldPop vs register check).
**Secondary source:** the official TÜİK portal (veriportali.tuik.gov.tr) renders its tables with
JavaScript and could not be downloaded (Dec 2026), so the numbers were copied from
https://www.nufusu.com/ (unofficial site, states it uses TÜİK ADNKS). Checks: sum = official
total; Bursa 3,263,011, Bayburt 82,836, Tunceli 85,083, Ardahan 90,392 agree with news reports
of the TÜİK release. Replace with the TÜİK table when it can be downloaded.
