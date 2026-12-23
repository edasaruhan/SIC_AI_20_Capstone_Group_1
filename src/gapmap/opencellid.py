"""OpenCelliD cell-site data (licence CC BY-SA 4.0).

The country file for Turkey is MCC 286 and needs a free API token:
https://opencellid.org/ocid/downloads?token=<TOKEN>&type=mcc&file=286.csv.gz
The file has no header row; columns are listed in COLUMNS.
"""
from __future__ import annotations

import pandas as pd

COLUMNS = ["radio", "mcc", "net", "area", "cell", "unit", "lon", "lat", "range",
           "samples", "changeable", "created", "updated", "averageSignal"]


def download_url(token: str, mcc: int = 286) -> str:
    return f"https://opencellid.org/ocid/downloads?token={token}&type=mcc&file={mcc}.csv.gz"

def _has_header(path) -> bool:
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        return f.readline().lower().startswith("radio")


def read_cells(path, mcc: int = 286, operators: dict | None = None, radios=None) -> pd.DataFrame:
    """Read an OpenCelliD CSV (with or without a header row) and filter it."""
    df = pd.read_csv(path, header=0 if _has_header(path) else None, names=COLUMNS, low_memory=False)
    for col in ["mcc", "net", "area", "cell", "range", "samples"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["mcc"] == mcc]
    if radios:
        df = df[df["radio"].isin(radios)]
    if operators:
        df = df[df["net"].isin(operators.keys())].copy()
        df["operator"] = df["net"].map(operators)
    return df.reset_index(drop=True)
