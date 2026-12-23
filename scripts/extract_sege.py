"""One-off: SEGE-2022 district table from the official PDF -> data/reference/sege_2022_district.csv.

Usage:  python scripts/extract_sege.py [--pdf data/raw/sege/sege-2022.pdf]
Needs:  pdfplumber (pip install pdfplumber; only for this script) and the report PDF
        (https://www.geka.gov.tr/uploads/news_v/sege-2022.pdf, see data/reference/README.md).
Checks: ranks 1..973 complete, score falls with rank, 81 provinces.
"""
import argparse

from gapmap.config import REPO_ROOT, load_config
from gapmap.districts import parse_sege


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=None)
    a = ap.parse_args()
    pdf = a.pdf or load_config()["paths"]["raw"] / "sege" / "sege-2022.pdf"
    d = parse_sege(pdf)
    assert list(d["rank"]) == list(range(1, 974)), "ranks 1..973 not complete"
    assert (d["score"].diff().dropna() <= 0).all(), "score does not fall with rank"
    assert d["province"].nunique() == 81
    out = REPO_ROOT / "data" / "reference" / "sege_2022_district.csv"
    d.to_csv(out, index=False)
    print(f"{len(d)} districts, tiers {d['tier'].value_counts().sort_index().to_dict()} -> {out}")


if __name__ == "__main__":
    main()
