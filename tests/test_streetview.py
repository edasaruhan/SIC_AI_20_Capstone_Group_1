"""Nearest Street View panorama. No request goes to Google: the metadata answers are faked."""
import urllib.parse

import pytest

from gapmap import streetview as sv


def _fake(answers):
    """fetch() that answers per radius and records the queries."""
    calls = []

    def fetch(url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        calls.append(q)
        return answers.get(int(q["radius"]), {"status": "ZERO_RESULTS"})
    return fetch, calls


def test_geometry():
    assert sv.distance_m(38.0, 35.0, 38.0, 35.0) == 0
    assert sv.distance_m(38.0, 35.0, 39.0, 35.0) == pytest.approx(111_195, rel=1e-3)
    assert sv.bearing_deg(38.0, 35.0, 39.0, 35.0) == pytest.approx(0, abs=1e-6)
    assert sv.bearing_deg(38.0, 35.0, 38.0, 36.0) == pytest.approx(90, abs=0.5)
    assert sv.bearing_deg(38.0, 35.0, 37.0, 35.0) == pytest.approx(180, abs=1e-6)


def test_widens_the_radius_until_a_panorama_is_found():
    pano = {"status": "OK", "pano_id": "P1", "location": {"lat": 38.004, "lng": 35.0}, "date": "2026-09",
            "copyright": "© 2026 Google"}
    fetch, calls = _fake({2000: pano})
    r = sv.nearest_panorama(38.0, 35.0, "K", fetch=fetch)
    assert [int(c["radius"]) for c in calls] == [50, 500, 2000]
    assert all(c["source"] == "google" and c["key"] == "K" for c in calls)
    assert r["status"] == "ok" and r["pano_id"] == "P1" and r["radius_m"] == 2000
    assert r["distance_m"] == pytest.approx(445, abs=2)
    assert r["heading"] == 180                       # the panorama is north of the point: look south


def test_close_panorama_keeps_its_own_heading():
    pano = {"status": "OK", "pano_id": "P2", "location": {"lat": 38.0001, "lng": 35.0}}
    r = sv.nearest_panorama(38.0, 35.0, "K", fetch=_fake({50: pano})[0])
    assert r["distance_m"] == 11 and r["heading"] is None and r["date"] is None


def test_result_far_outside_the_radius_is_not_taken():
    far = {"status": "OK", "pano_id": "FAR", "location": {"lat": 38.4, "lng": 35.0}}   # ~44 km
    fetch, calls = _fake({500: far, 2000: far, 10000: far})
    assert sv.nearest_panorama(38.0, 35.0, "K", fetch=fetch) == {"status": "none", "radius_m": 10_000}
    assert len(calls) == 4


def test_errors_stop_the_search():
    fetch, calls = _fake({50: {"status": "REQUEST_DENIED"}})
    assert sv.nearest_panorama(38.0, 35.0, "K", fetch=fetch) == {"status": "error", "message": "REQUEST_DENIED"}
    assert len(calls) == 1

    def boom(url):
        raise TimeoutError
    assert sv.nearest_panorama(38.0, 35.0, "K", fetch=boom)["status"] == "error"


def test_urls():
    p = {"pano_id": "P1", "lat": 38.0, "lon": 35.0, "heading": 201}
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(sv.embed_url(p, "EK")).query))
    assert q == {"key": "EK", "pano": "P1", "location": "38.000000,35.000000", "fov": "90", "heading": "201", "pitch": "0"}
    assert "heading" not in sv.embed_url({**p, "heading": None}, "EK")
    m = sv.maps_url(38.0, 35.0, "P1")
    assert m.startswith("https://www.google.com/maps/@?api=1&map_action=pano") and "pano=P1" in m


def test_lookup_without_keys_falls_back_to_the_maps_link(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_STREETVIEW_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_EMBED_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("OTHER=1\n", encoding="utf-8")
    r = sv.lookup(38.0, 35.0, env_file=env)
    assert r["status"] == "no_key" and "map_action=pano" in r["maps"]
    assert not sv.available(env)
    env.write_text("GOOGLE_STREETVIEW_KEY=s\nGOOGLE_MAPS_EMBED_KEY=e\n", encoding="utf-8")
    assert sv.available(env)


def test_lookup_caches_found_panoramas_but_not_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_STREETVIEW_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_EMBED_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("GOOGLE_STREETVIEW_KEY=s\n", encoding="utf-8")
    monkeypatch.setattr(sv, "_CACHE", {})
    n = {"calls": 0, "fail": True}

    def fake(lat, lon, key, radii=sv.RADII_M, fetch=None):
        n["calls"] += 1
        if n["fail"]:
            return {"status": "error", "message": "UNKNOWN_ERROR"}
        return {"status": "ok", "pano_id": "P", "lat": lat, "lon": lon, "heading": None}
    monkeypatch.setattr(sv, "nearest_panorama", fake)
    assert sv.lookup(38.0, 35.0, env_file=env)["status"] == "error"
    n["fail"] = False
    r = sv.lookup(38.0, 35.0, env_file=env)
    assert r["status"] == "ok" and r["embed"] is None and "pano=P" in r["maps"]     # no embed key
    sv.lookup(38.000001, 35.0, env_file=env)                                     # same ~1 m cell
    assert n["calls"] == 2
