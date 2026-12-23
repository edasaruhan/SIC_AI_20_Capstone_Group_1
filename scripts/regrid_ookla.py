"""Re-aggregate already downloaded Ookla tiles to another H3 resolution (no new download).

Usage:  python scripts/regrid_ookla.py --res 8 [--year 2025]
Reads:  data/raw/ookla_{fixed,mobile}_{year}q{1..4}_tur_bbox.parquet  (saved by download_ookla.py)
        data/interim/grid_r{res}.parquet                            (scripts/build_grid.py --res N)
Writes: data/interim/ookla_{type}_{year}q{q}_r{res}.parquet and the combined
        data/interim/ookla_{type}_{year}_r{res}.parquet
"""
import pandas as pd

from gapmap.config import load_config, resolution_args
from gapmap.ookla import aggregate_to_h3, combine_periods


def main() -> None:
    cfg = load_config()
    a, res, _ = resolution_args(cfg, extra=[(("--year",), {"type": int, "default": cfg["ookla"]["year"]})])
    raw, inter = cfg["paths"]["raw"], cfg["paths"]["interim"]
    grid_path = inter / f"grid_r{res}.parquet"
    if not grid_path.exists():
        raise SystemExit(f"{grid_path.name} missing – run: python scripts/build_grid.py --res {res}")
    valid = set(pd.read_parquet(grid_path)["h3"])
    min_tests = cfg["labels"]["min_tests"]

    for kind in ("fixed", "mobile"):
        frames = []
        for q in (1, 2, 3, 4):
            src = raw / f"ookla_{kind}_{a.year}q{q}_tur_bbox.parquet"
            if not src.exists():
                print(f"{kind} Q{q}: missing {src.name}, skipped")
                continue
            hexes = aggregate_to_h3(pd.read_parquet(src), res, valid)
            hexes.to_parquet(inter / f"ookla_{kind}_{a.year}q{q}_r{res}.parquet", index=False)
            frames.append(hexes)
        if not frames:
            continue
        out = combine_periods(frames)
        path = inter / f"ookla_{kind}_{a.year}_r{res}.parquet"
        out.to_parquet(path, index=False)
        print(f"{kind}: {len(out):,} hexes with tests, {int((out.tests >= min_tests).sum()):,} with "
              f">= {min_tests} tests -> {path.name}")


if __name__ == "__main__":
    main()
