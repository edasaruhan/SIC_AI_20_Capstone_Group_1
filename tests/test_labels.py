import pandas as pd

from gapmap.labels import label_hexes


def test_labels():
    df = pd.DataFrame({"h3": ["a", "b", "c"], "download_kbps": [5000, 50000, 3000], "tests": [10, 10, 2]})
    out = label_hexes(df, 10_000, 5)
    assert out["status"].tolist() == ["underserved", "served", "unmeasured"]
    assert out["underserved"].isna().tolist() == [False, False, True]
