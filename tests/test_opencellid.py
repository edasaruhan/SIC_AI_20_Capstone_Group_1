import gzip

from gapmap.opencellid import read_cells

ROWS = ["LTE,286,1,100,1,0,30.5,39.7,1000,5,1,1600000000,1700000000,0",
        "GSM,286,2,100,2,0,30.6,39.8,1000,5,1,1600000000,1700000000,0",
        "LTE,286,9,100,3,0,30.6,39.8,1000,5,1,1600000000,1700000000,0",
        "LTE,999,1,100,4,0,30.6,39.8,1000,5,1,1600000000,1700000000,0"]
HEADER = "radio,mcc,net,area,cell,unit,lon,lat,range,samples,changeable,created,updated,averageSignal"


def _write(tmp_path, lines):
    p = tmp_path / "cells.csv.gz"
    with gzip.open(p, "wt") as f:
        f.write("\n".join(lines) + "\n")
    return p


def test_reads_with_and_without_header(tmp_path):
    ops = {1: "Turkcell", 2: "Vodafone", 3: "Türk Telekom"}
    for lines in (ROWS, [HEADER] + ROWS):
        df = read_cells(_write(tmp_path, lines), 286, ops, ["GSM", "LTE"])
        assert sorted(df["operator"]) == ["Turkcell", "Vodafone"]
