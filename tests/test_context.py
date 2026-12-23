import h3
import pandas as pd
import pytest
from shapely.geometry import box

from gapmap.context import assign_province, distance_to_places, norm_name, province_features


def test_norm_name_matches_btk_and_geoboundaries_spellings():
    assert norm_name("AFYONKARAHİSAR") == norm_name("Afyonkarahisar") == "afyonkarahisar"
    assert norm_name("İÇEL") == norm_name("Mersin") == "mersin"
    assert norm_name("ŞANLIURFA") == norm_name("Şanlıurfa")
    assert norm_name("KAHRAMANMARAŞ") == norm_name("Kahramanmaraş")


def _grid():
    cells = [h3.latlng_to_cell(39.0, 30.0 + i * 0.1, 7) for i in range(4)]
    lat, lon = zip(*(h3.cell_to_latlng(c) for c in cells))
    return pd.DataFrame({"h3": cells, "lat": lat, "lon": lon, "population": [50000, 100, 100, 3000]})


def test_distance_to_places():
    g = _grid()
    d = distance_to_places(g, 20000)
    assert d[0] == pytest.approx(0, abs=1e-6)
    assert 8 < d[1] < 9.5          # 0.1° of longitude at 39° N ≈ 8.6 km


def test_assign_and_province_features():
    g = _grid()
    names = ["Eskişehir", "Kütahya"]
    geoms = [box(30.15, 38.5, 31.0, 39.5), box(29.0, 38.5, 30.15, 39.5)]   # west half Kütahya, east half Eskişehir
    g["province"] = assign_province(g, names, geoms)
    assert g.province.tolist() == ["Kütahya", "Kütahya", "Eskişehir", "Eskişehir"]
    btk = pd.DataFrame({"province": ["ESKİŞEHİR", "KÜTAHYA"], "fixed_broadband": [310, 501],
                        "fiber": [155, 100], "mobile_broadband": [3100, 5010]})
    f = province_features(g, btk).set_index("h3")
    # Kütahya population in this toy grid = 50,100 -> 501 / 50,100 * 100 = 1.0
    assert f.loc[g.h3[0], "prov_fixed_bb_per100"] == pytest.approx(1.0)
    assert f.loc[g.h3[2], "prov_fiber_share"] == pytest.approx(0.5)


def test_unknown_province_raises():
    g = _grid()
    g["province"] = "Atlantis"
    btk = pd.DataFrame({"province": ["ESKİŞEHİR"], "fixed_broadband": [1], "fiber": [1], "mobile_broadband": [1]})
    with pytest.raises(ValueError):
        province_features(g, btk)
