"""Districts (ilçe): geoBoundaries ADM2 outlines, SEGE-2022 development index, TÜİK population.

- ADM2 (geoBoundaries gbOpen TUR, 973 districts, from OSM, ODbL) has district names only, written
  in several ways ("Kars merkez", "Osmaniye (merkez)", "Merkez") and repeated across provinces
  (three "Yenişehir"), so each district gets its province by a spatial join with ADM1 and is
  matched on (province, normalised name).
- SEGE-2022 = Sanayi ve Teknoloji Bakanlığı, Kalkınma Ajansları Genel Müdürlüğü, "İlçelerin
  Sosyo-Ekonomik Gelişmişlik Sıralaması Araştırması SEGE-2022" (2023): score (first principal
  component of 56 variables, 2016–2020 data), rank 1–973 and six tiers. `parse_sege` reads Ek-1 of
  the PDF; tiers follow the report's counts 67 / 173 / 175 / 215 / 222 / 121 by rank.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

SEGE_TIER_SIZES = (67, 173, 175, 215, 222, 121)
WORD = r"[A-ZÇĞİÖŞÜ][a-zçğıöşüâîû]+"
SEGE_ROW = re.compile(r"(?<![\d,])(\d{1,3}) (" + WORD + r") ((?:" + WORD + r"|\d+)(?: (?:" + WORD
                      + r"|\d+))*?) (-?\d,\d{3})(?!\d)")
# OSM (ADM2) names that differ from the official ones (checked Dec 2026: all 973 then match)
ALIASES = {"imbros": "gokceada", "princeislands": "adalar", "karakeceli": "karakecili",
           "ondokuzmayis": "19mayis"}


def tr_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def _fold(s: str) -> str:
    s = tr_lower(str(s)).translate(str.maketrans("çğıöşüâîû", "cgiosuaiu"))
    return re.sub(r"[^a-z0-9]", "", s)


def norm_province(name: str) -> str:
    s = _fold(name)
    return {"icel": "mersin"}.get(s, s)


def district_key(province: str, district: str) -> str:
    """'province/district' with spelling variants removed: 'Kars merkez', 'Osmaniye (merkez)',
    'Merkez', 'Ardahan' (in Ardahan), 'Giresun district' -> '<province>/merkez';
    'Gediz Merkez' -> 'kutahya/gediz'."""
    prov = norm_province(province)
    words = re.sub(r"[()]", " ", tr_lower(str(district))).split()
    rest = _fold("".join(w for w in words if w not in ("merkez", "merkezi", "district", "ilçe", "ilçesi")))
    if rest in ("", prov):
        return f"{prov}/merkez"
    return f"{prov}/{ALIASES.get(rest, rest)}"


def sege_tier(rank: pd.Series) -> pd.Series:
    edges = np.cumsum(SEGE_TIER_SIZES)
    return pd.Series(np.searchsorted(edges, rank.to_numpy(), side="left") + 1, index=rank.index)


def parse_sege_lines(lines) -> pd.DataFrame:
    """Rows 'rank province district score' (two per printed line) from Ek-1 text lines."""
    rows = {}
    for line in lines:
        for m in SEGE_ROW.finditer(line):
            rows.setdefault(int(m.group(1)), (m.group(2), m.group(3), float(m.group(4).replace(",", "."))))
    d = pd.DataFrame([(r, *v) for r, v in rows.items()], columns=["rank", "province", "district", "score"])
    d = d.sort_values("rank").reset_index(drop=True)
    d["tier"] = sege_tier(d["rank"])
    return d


def parse_sege(pdf_path, pages=range(38, 58)) -> pd.DataFrame:
    """Read Ek-1 of the SEGE-2022 PDF (needs pdfplumber, only for this one-off extraction)."""
    import pdfplumber

    with pdfplumber.open(str(pdf_path)) as pdf:
        lines = [ln for i in pages for ln in (pdf.pages[i].extract_text() or "").split("\n")]
    return parse_sege_lines(lines)


def adm2_table(adm2_path, adm1_path) -> pd.DataFrame:
    """One row per ADM2 district: district (as written), province (ADM1, by representative
    point), keys for matching and the geometry."""
    import geopandas as gpd

    d = gpd.read_file(adm2_path)[["shapeName", "geometry"]].rename(columns={"shapeName": "district"})
    p = gpd.read_file(adm1_path)[["shapeName", "geometry"]].rename(columns={"shapeName": "province"})
    pts = gpd.GeoDataFrame(d[["district"]], geometry=d.geometry.representative_point(), crs=d.crs)
    j = gpd.sjoin(pts, p, how="left", predicate="within")
    d["province"] = j["province"].to_numpy()
    if d["province"].isna().any():           # coast slivers: nearest province
        miss = d["province"].isna()
        near = gpd.sjoin_nearest(pts[miss].to_crs(3857), p.to_crs(3857), how="left")
        d.loc[miss, "province"] = near["province"].to_numpy()
    return add_key(d)


def add_key(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(key=[district_key(p, d) for p, d in zip(df["province"], df["district"])])


# (x, y, kind, what it checks). SEGE is not a model input, but it contains "ADSL subscriptions
# per household" (2020, loading 0.90), so a link to broadband measures is partly built into SEGE.
DISTRICT_PAIRS = [
    ("population", "tuik_population", "independent", "WorldPop totals per district match the register"),
    ("tests_per_100_people", "sege_score", "external", "more Ookla tests per person in more developed districts"),
    ("ookla_speed_mbps", "sege_score", "external", "measured speed is higher in more developed districts"),
    ("measured_share", "sege_score", "external", "more people covered by reliable tests in more developed districts"),
    ("slow_share_measured", "sege_score", "external", "fewer measured people below 10 Mb/s in more developed districts"),
    ("risk_share", "sege_score", "external", "model gap score (gap-weighted share) is lower in more developed districts"),
    ("high_band_share", "sege_score", "external", "fewer people in high-gap hexes in more developed districts"),
]


def district_table(hexes: pd.DataFrame, sege: pd.DataFrame, tuik: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hexes to districts and join SEGE-2022 and TÜİK population.

    hexes needs key (district key), population, fixed_tests, fixed_download_kbps, status,
    p_underserved, risk_band. sege / tuik need province, district (+ rank, score, tier / population).
    """
    from .province_check import _demand

    d = hexes.copy()
    tests = d["fixed_tests"].fillna(0)
    measured = d["status"].isin(["served", "underserved"])
    d = d.assign(
        tests=tests,
        kbps_x_tests=d["fixed_download_kbps"].fillna(0) * tests,
        risk_people=_demand(d["status"], d["p_underserved"]) * d["population"],
        measured_people=np.where(measured, d["population"], 0.0),
        slow_people=np.where(d["status"] == "underserved", d["population"], 0.0),
        high_people=np.where(d["risk_band"] == "high", d["population"], 0.0),
    )
    g = d.groupby("key").agg(
        population=("population", "sum"), ookla_tests=("tests", "sum"), kbps_x_tests=("kbps_x_tests", "sum"),
        risk_people=("risk_people", "sum"), measured_people=("measured_people", "sum"),
        slow_people=("slow_people", "sum"), high_people=("high_people", "sum"), n_hexes=("key", "size"))
    s = add_key(sege).set_index("key")[["province", "district", "rank", "score", "tier"]]
    s = s.rename(columns={"rank": "sege_rank", "score": "sege_score", "tier": "sege_tier"})
    t = add_key(tuik).set_index("key")["population"].rename("tuik_population")
    g = s.join(t).join(g, how="left")
    g["worldpop_over_tuik"] = g["population"] / g["tuik_population"]
    g["tests_per_100_people"] = 100 * g["ookla_tests"] / g["population"]
    g["ookla_speed_mbps"] = g["kbps_x_tests"] / g["ookla_tests"].where(g["ookla_tests"] > 0) / 1000
    g["measured_share"] = g["measured_people"] / g["population"]
    g["slow_share_measured"] = g["slow_people"] / g["measured_people"].where(g["measured_people"] > 0)
    g["risk_share"] = g["risk_people"] / g["population"]
    g["high_band_share"] = g["high_people"] / g["population"]
    return g.drop(columns="kbps_x_tests").reset_index()


def tier_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Population-weighted measures per SEGE tier (1 = most developed)."""
    g = table.groupby("sege_tier").agg(
        districts=("key", "size"), population=("population", "sum"), tuik_population=("tuik_population", "sum"),
        measured_people=("measured_people", "sum"), slow_people=("slow_people", "sum"),
        risk_people=("risk_people", "sum"), high_people=("high_people", "sum"), ookla_tests=("ookla_tests", "sum"))
    g["measured_share"] = g["measured_people"] / g["population"]
    g["slow_share_measured"] = g["slow_people"] / g["measured_people"]
    g["risk_share"] = g["risk_people"] / g["population"]
    g["high_band_share"] = g["high_people"] / g["population"]
    g["tests_per_100_people"] = 100 * g["ookla_tests"] / g["population"]
    return g.reset_index()
