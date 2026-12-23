"""Load the YAML configuration and resolve paths relative to the repo root."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return the config dict. Paths under `paths:` become absolute Path objects."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (REPO_ROOT / v) for k, v in cfg.get("paths", {}).items()}
    return cfg


def resolution_args(cfg: dict[str, Any], argv=None, extra=None):
    """Parse `--res N` (plus any extra arguments) for the pipeline scripts.

    Returns (args, res, suffix). `suffix` is "" for the configured analysis resolution and
    "_r{N}" otherwise, so experiments at another resolution never overwrite the main outputs
    (predictions.parquet, cv_report.csv, model files).
    """
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=cfg["grid"]["analysis_resolution"],
                    help="H3 resolution (default: grid.analysis_resolution in config.yaml)")
    for args, kwargs in (extra or []):
        ap.add_argument(*args, **kwargs)
    a = ap.parse_args(argv)
    suffix = "" if a.res == cfg["grid"]["analysis_resolution"] else f"_r{a.res}"
    return a, a.res, suffix
