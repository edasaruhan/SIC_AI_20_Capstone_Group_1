"""Place search for the web map, offline (no geocoding service is called).

Entries: provinces and districts (with a bounding box and summary numbers), OSM places
(city / town / village / hamlet, and mahalle = place=suburb / quarter / neighbourhood), named
universities, hospitals and schools, plus two direct forms: "lat, lon" coordinates and an H3 cell
id. Matching ignores case, Turkish letters (ı/i, ş/s, ğ/g, ç/c, ö/o, ü/u) and punctuation, so
"sanliurfa" finds Şanlıurfa, and a trailing "Mahallesi" / "Mah." on either side ("Fırat Mah." finds
"Fırat Mahallesi"). A query may name the district or province before or after the place:
"fırat siverek" / "siverek fırat" finds the Fırat neighbourhood of Siverek.

Ranking: whole-name match > name starts with the query > a word starts with it > contains it;
then by type (province, district, city, town, village or neighbourhood, hamlet, services) and by
people. The same name twice in one place (a village node and a mahalle node of a former village)
is shown once.
"""
from __future__ import annotations

import re

import h3
import numpy as np
import pandas as pd

from .districts import tr_lower

# villages and mahalle rank alike (many former villages are mahalle now); then by people
TYPE_RANK = {"province": 0, "district": 1, "city": 2, "town": 3, "village": 4, "neighbourhood": 4, "hamlet": 5,
             "university": 6, "hospital": 7, "school": 8}
PLACE_CATS = ["city", "town", "village", "hamlet", "neighbourhood"]
MAHALLE_SUFFIX = re.compile(r"(?: (?:mahallesi|mahalle|mah|mh))+$")
DEDUP_RES = 6                                                      # same name within one res-6 cell = one entry
NAMED_SERVICES = ["university", "hospital", "school"]
COORD = re.compile(r"^\s*(-?\d{1,2}(?:\.\d+)?)\s*[,;\s]\s*(-?\d{1,3}(?:\.\d+)?)\s*$")


def fold(s) -> str:
    """Lower case, Turkish letters to ASCII, anything but letters / digits / spaces removed."""
    s = tr_lower(str(s)).translate(str.maketrans("çğıöşüâîû", "cgiosuaiu"))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def core(folded: str) -> str:
    """A folded name without a trailing "mahallesi" / "mah" (kept when nothing else is left)."""
    return MAHALLE_SUFFIX.sub("", folded) or folded


def build_index(fine: pd.DataFrame, provinces: list[dict], districts: list[dict] | None,
                points: pd.DataFrame | None, res: int = 8) -> pd.DataFrame:
    """One row per searchable entry: type, name, sub (where), lat, lon, people, key, bbox, folded name.

    fine: inhabited hexes (h3, population, province[, district]); provinces / districts: summary
    dicts with name / key, people and bbox; points: OSM context points (cat, name, lat, lon)."""
    rows = [{"type": "province", "name": p["name"], "sub": "Province", "people": p["people"],
             "key": p["name"], "bbox": p["bbox"]} for p in provinces]
    for d in districts or []:
        rows.append({"type": "district", "name": d["name"], "sub": f"District · {d['province']}",
                     "people": d["people"], "key": d["key"], "bbox": d["bbox"]})
    out = pd.DataFrame(rows)
    if len(out):
        out["lon"] = [(b[0] + b[2]) / 2 for b in out["bbox"]]
        out["lat"] = [(b[1] + b[3]) / 2 for b in out["bbox"]]
    if points is not None and len(points):
        p = points[points["cat"].isin(PLACE_CATS + NAMED_SERVICES) & (points["name"].fillna("") != "")].copy()
        p["h3"] = [h3.latlng_to_cell(a, b, res) for a, b in zip(p["lat"], p["lon"])]
        f = fine.set_index("h3")
        p["people"] = p["h3"].map(f["population"]).fillna(0.0)
        prov = p["h3"].map(f["province"])
        dist = p["h3"].map(f["district"]) if "district" in f else pd.Series(np.nan, index=p.index)
        p["sub"] = [_where(c, d, pr) for c, d, pr in zip(p["cat"], dist, prov)]
        p = p.rename(columns={"cat": "type"})
        p["key"] = p["h3"]
        p["near"] = [h3.cell_to_parent(c, DEDUP_RES) for c in p["h3"]]
        out = pd.concat([out, p[["type", "name", "sub", "lat", "lon", "people", "key", "near"]]], ignore_index=True)
    if "bbox" not in out:
        out["bbox"] = None
    if "near" not in out:
        out["near"] = None
    out["near"] = out["near"].fillna(out["type"] + ":" + out["key"].astype(str))
    out["folded"] = [core(fold(n)) for n in out["name"]]
    out["sub_folded"] = [fold(s) for s in out["sub"]]
    out["type_rank"] = out["type"].map(TYPE_RANK).fillna(len(TYPE_RANK))
    return out.reset_index(drop=True)


LABEL_TYPES = ["city", "town", "village", "hamlet", "neighbourhood"]      # 3D map labels, most important first


def place_labels(index: pd.DataFrame, bbox: tuple[float, float, float, float], types: list[str],
                 limit: int = 1500) -> list[dict]:
    """Named OSM places in a box for the 3D view's labels (the 2D map has the basemap's own labels):
    cities before towns before villages ..., larger places first, one entry per name within a res-6 cell."""
    x0, y0, x1, y1 = bbox
    d = index[index["type"].isin([t for t in types if t in LABEL_TYPES])
              & index["lon"].between(x0, x1) & index["lat"].between(y0, y1)]
    if d.empty:
        return []
    d = d.assign(rank=d["type"].map({t: i for i, t in enumerate(LABEL_TYPES)}))
    d = d.sort_values(["rank", "people"], ascending=[True, False]).drop_duplicates(["folded", "near"]).head(limit)
    return [{"name": r.name, "type": r.type, "lat": round(float(r.lat), 5), "lon": round(float(r.lon), 5)}
            for r in d.itertuples(index=False)]


def _where(cat: str, district, province) -> str:
    label = {"city": "City", "town": "Town", "village": "Village", "hamlet": "Hamlet", "neighbourhood": "Neighbourhood",
             "university": "University", "hospital": "Hospital", "school": "School"}.get(cat, cat)
    place = ", ".join(str(x) for x in (district, province) if isinstance(x, str) and x)
    return f"{label} · {place}" if place else label


def search(index: pd.DataFrame, query: str, limit: int = 8, res: int = 8) -> list[dict]:
    """Ranked matches for a query (see module docstring)."""
    q = (query or "").strip()
    if not q:
        return []
    direct = _direct(q, res)
    if direct:
        return direct
    fq = core(fold(q))
    if len(fq) < 2:
        return []
    score = _score(index["folded"], fq)
    # "<name> <district / province>" or the other way round: the name part matches the name, the
    # place part a word of the result's district / province line
    words = fq.split()
    for k in range(1, len(words)):
        for name_part, place_part in ((words[:k], words[k:]), (words[k:], words[:k])):
            name_q, place_q = core(" ".join(name_part)), " ".join(place_part)
            if len(name_q) < 2 or len(place_q) < 2:
                continue
            ok = index["sub_folded"].str.contains(r"(?:^| )" + re.escape(place_q), regex=True).to_numpy()
            if not ok.any():
                continue
            s2 = np.full(len(index), -1)
            s2[ok] = _score(index["folded"][ok], name_q)
            score = np.where(score < 0, s2, np.where(s2 < 0, score, np.minimum(score, s2)))
    hit = index[score >= 0].assign(score=score[score >= 0])
    hit = hit.sort_values(["score", "type_rank", "people"], ascending=[True, True, False])
    # the same place mapped twice (a town node and a village node, a village and the mahalle it
    # became) -> keep the first
    hit = hit.drop_duplicates(["folded", "sub"]).drop_duplicates(["folded", "near"]).head(limit)
    return [_result(r) for r in hit.itertuples(index=False)]


def _score(names: pd.Series, fq: str) -> np.ndarray:
    """0 whole name, 1 name starts with fq, 2 a word starts with it, 3 contains it, -1 no match."""
    exact = names == fq
    starts = names.str.startswith(fq)
    word = names.str.contains(r"(?:^| )" + re.escape(fq), regex=True)
    contains = names.str.contains(fq, regex=False)
    return np.select([exact, starts, word, contains], [0, 1, 2, 3], default=-1)


def _result(r) -> dict:
    out = {"type": r.type, "name": r.name, "sub": r.sub, "lat": round(float(r.lat), 5), "lon": round(float(r.lon), 5),
           "people": None if pd.isna(r.people) else round(float(r.people)), "key": r.key}
    if isinstance(r.bbox, (list, tuple, np.ndarray)):
        out["bbox"] = [float(v) for v in r.bbox]
    return out


def _direct(q: str, res: int) -> list[dict]:
    """'lat, lon' inside Türkiye's surroundings, or an H3 cell id."""
    m = COORD.match(q)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if 34 <= lat <= 43 and 25 <= lon <= 46:
            cell = h3.latlng_to_cell(lat, lon, res)
            return [{"type": "coordinates", "name": f"{lat:.5f}, {lon:.5f}", "sub": "Coordinates",
                     "lat": lat, "lon": lon, "people": None, "key": cell}]
    s = q.lower()
    if re.fullmatch(r"[0-9a-f]{15}", s) and h3.is_valid_cell(s):
        lat, lon = h3.cell_to_latlng(s)
        return [{"type": "hex", "name": s, "sub": f"H3 cell, res {h3.get_resolution(s)}",
                 "lat": round(lat, 5), "lon": round(lon, 5), "people": None, "key": s}]
    return []
