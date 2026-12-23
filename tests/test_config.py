from gapmap.config import load_config, resolution_args


def test_resolution_args_default_and_override():
    cfg = load_config()
    base = cfg["grid"]["analysis_resolution"]
    _, res, sfx = resolution_args(cfg, [])
    assert res == base and sfx == ""
    a, res, sfx = resolution_args(cfg, ["--res", str(base + 1), "--year", "2024"],
                                  extra=[(("--year",), {"type": int, "default": 2025})])
    assert res == base + 1 and sfx == f"_r{base + 1}" and a.year == 2024
