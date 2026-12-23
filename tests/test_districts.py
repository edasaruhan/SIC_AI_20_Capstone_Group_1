"""District keys, SEGE parsing and district aggregation. Rows here are synthetic examples,
except the district names, which are real spellings seen in ADM2 / SEGE / TÜİK."""
import numpy as np
import pandas as pd

from gapmap.districts import district_key, district_table, parse_sege_lines, sege_tier, tier_summary


def test_district_key_spelling_variants():
    assert district_key("Kars", "Kars merkez") == "kars/merkez"
    assert district_key("Osmaniye", "Osmaniye (merkez)") == "osmaniye/merkez"
    assert district_key("Afyonkarahisar", "Afyonkarahisar (Merkez İlçe)") == "afyonkarahisar/merkez"
    assert district_key("Ardahan", "Ardahan") == "ardahan/merkez"               # OSM: province name only
    assert district_key("Giresun", "Giresun district") == "giresun/merkez"
    assert district_key("Rize", "Rize Merkezi") == "rize/merkez"
    assert district_key("Kütahya", "Gediz Merkez") == "kutahya/gediz"          # a district, not the centre
    assert district_key("İstanbul", "Prince Islands") == "istanbul/adalar"
    assert district_key("Çanakkale", "Imbros") == "canakkale/gokceada"
    assert district_key("Samsun", "19 Mayıs") == "samsun/19mayis"
    assert district_key("İÇEL", "Yenişehir") == district_key("Mersin", "Yenişehir") != district_key("Bursa", "Yenişehir")


def test_parse_sege_lines_two_rows_per_line_and_tiers():
    lines = ["Sıra İl Adı İlçe Adı Skor Sıra İl Adı İlçe Adı Skor",
             "1 İstanbul Şişli 6,959 34 Kocaeli Gebze 2,334",
             "973 Şanlıurfa Harran -1,447 299 Samsun 19 Mayıs 0,123"]
    d = parse_sege_lines(lines).set_index("rank")
    assert list(d.index) == [1, 34, 299, 973]
    assert d.loc[299, "district"] == "19 Mayıs" and d.loc[973, "score"] == -1.447
    assert d.loc[1, "tier"] == 1 and d.loc[973, "tier"] == 6
    assert sege_tier(pd.Series([67, 68, 240, 241, 852, 853])).tolist() == [1, 2, 2, 3, 5, 6]


def test_district_table_measures():
    hexes = pd.DataFrame({
        "key": ["kars/merkez"] * 3 + ["kars/sarikamis"],
        "population": [100.0, 100.0, 200.0, 50.0],
        "fixed_tests": [10, 6, 0, 0],
        "fixed_download_kbps": [20000.0, 5000.0, np.nan, np.nan],
        "status": ["served", "underserved", "unmeasured", "unmeasured"],
        "p_underserved": [np.nan, np.nan, 0.5, 0.9],
        "risk_band": [None, None, "high", "high"],
    })
    sege = pd.DataFrame({"rank": [400, 900], "province": ["Kars", "Kars"], "district": ["Merkez", "Sarıkamış"],
                         "score": [0.1, -0.8], "tier": [3, 6]})
    tuik = pd.DataFrame({"province": ["Kars", "Kars"], "district": ["Merkez", "Sarıkamış"], "population": [500, 40]})
    t = district_table(hexes, sege, tuik).set_index("key")
    m = t.loc["kars/merkez"]
    assert m["measured_share"] == 0.5 and m["slow_share_measured"] == 0.5
    assert m["risk_share"] == (100 + 0.5 * 200) / 400 and m["high_band_share"] == 0.5
    assert np.isclose(m["ookla_speed_mbps"], (20 * 10 + 5 * 6) / 16) and m["worldpop_over_tuik"] == 0.8
    assert np.isnan(t.loc["kars/sarikamis", "slow_share_measured"])
    s = tier_summary(t.reset_index()).set_index("sege_tier")
    assert s.loc[6, "risk_share"] == 0.9 and s.loc[3, "districts"] == 1
