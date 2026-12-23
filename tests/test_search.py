"""Offline place search. Synthetic entries (a few hexes near Ankara / Şanlıurfa), NOT real data."""
import h3
import pandas as pd

from gapmap.search import build_index, fold, place_labels, search


def _index():
    a = h3.latlng_to_cell(39.93, 32.85, 8)
    b = h3.latlng_to_cell(37.75, 39.32, 8)
    fine = pd.DataFrame({"h3": [a, b], "population": [5000.0, 800.0], "province": ["Ankara", "Şanlıurfa"],
                         "district": ["Çankaya", "Siverek"]})
    provinces = [{"name": "Şanlıurfa", "people": 2_200_000, "bbox": [36.7, 36.7, 41.3, 38.0]},
                 {"name": "Ankara", "people": 5_800_000, "bbox": [30.8, 38.6, 34.1, 40.7]}]
    districts = [{"key": "sanliurfa/siverek", "name": "Siverek", "province": "Şanlıurfa", "people": 277_000,
                  "bbox": [38.9, 37.2, 39.8, 38.0]}]
    pts = pd.DataFrame({"cat": ["town", "school", "village", "peak", "village", "neighbourhood", "village",
                                "neighbourhood"],
                        "name": ["Siverek", "Siverek Lisesi", "Kızılcaören", "Siverek Tepe", "", "Fırat Mahallesi",
                                 "Fırat", "Kızılcaören"],
                        "lat": [37.75, 37.75, 39.93, 37.7, 39.9, 37.751, 39.93, 39.931],
                        "lon": [39.32, 39.32, 32.85, 39.3, 32.8, 39.321, 32.85, 32.851]})
    return build_index(fine, provinces, districts, pts)


def test_fold_ignores_turkish_letters_case_and_punctuation():
    assert fold("ŞANLIURFA") == fold("Şanlıurfa") == "sanliurfa"
    assert fold("İstanbul") == "istanbul" and fold("Kızılcaören-Köyü") == "kizilcaoren koyu"


def test_ranking_and_types():
    idx = _index()
    assert set(idx["type"]) == {"province", "district", "town", "school", "village", "neighbourhood"}  # no peaks
    r = search(idx, "siverek")
    assert [x["type"] for x in r] == ["district", "town", "school"]
    assert r[0]["key"] == "sanliurfa/siverek" and r[0]["bbox"] == [38.9, 37.2, 39.8, 38.0]
    assert r[1]["sub"] == "Town · Siverek, Şanlıurfa" and r[1]["people"] == 800
    assert search(idx, "sanliurfa")[0]["name"] == "Şanlıurfa"
    assert search(idx, "kizilca")[0]["name"] == "Kızılcaören"                  # prefix, no Turkish letters
    assert search(idx, "lisesi")[0]["name"] == "Siverek Lisesi"                # word inside the name
    assert search(idx, "x") == [] and search(idx, "nothing here") == []


def test_coordinates_and_h3_ids():
    idx = _index()
    r = search(idx, "39.93, 32.85")
    assert r[0]["type"] == "coordinates" and r[0]["key"] == h3.latlng_to_cell(39.93, 32.85, 8)
    assert search(idx, "39.93 32.85")[0]["type"] == "coordinates"
    assert search(idx, "10.0, 10.0") == []                                       # far outside Türkiye
    cell = h3.latlng_to_cell(37.0, 35.3, 8)
    r = search(idx, cell.upper())
    assert r[0]["type"] == "hex" and r[0]["key"] == cell


def test_neighbourhoods_suffix_and_place_qualifier():
    idx = _index()
    r = search(idx, "firat mah.")                         # "Mah." / "Mahallesi" ignored on both sides
    assert {x["name"] for x in r[:2]} == {"Fırat", "Fırat Mahallesi"}
    assert r[0]["name"] == "Fırat"                         # same match and rank -> more people first
    for q in ("fırat siverek", "siverek fırat", "Fırat Mahallesi Şanlıurfa"):
        top = search(idx, q)[0]
        assert top["name"] == "Fırat Mahallesi" and top["type"] == "neighbourhood", q
        assert top["sub"] == "Neighbourhood · Siverek, Şanlıurfa"
    # a village and the mahalle it became, mapped at the same spot -> one entry
    assert [x["name"] for x in search(idx, "kizilcaoren")] == ["Kızılcaören"]
    assert search(idx, "siverek")[0]["type"] == "district"   # qualifier logic leaves plain queries alone


def test_place_labels_for_the_3d_view():
    idx = _index()
    box = (25.0, 35.0, 45.0, 43.0)
    labels = place_labels(idx, box, ["town", "village"])
    assert [x["name"] for x in labels] == ["Siverek", "Kızılcaören", "Fırat"]      # towns first; no schools
    assert set(labels[0]) == {"name", "type", "lat", "lon"}
    assert place_labels(idx, (30.0, 36.0, 35.0, 41.0), ["town"]) == []              # Siverek is not in this box
    assert [x["type"] for x in place_labels(idx, box, ["neighbourhood"])] == ["neighbourhood", "neighbourhood"]
    assert len(place_labels(idx, box, ["town", "village", "neighbourhood"], limit=2)) == 2
