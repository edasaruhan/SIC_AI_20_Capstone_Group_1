"""Spatial-block bootstrap, zone bound, robustness helpers and the base map key.
Synthetic data only; NOT real measurements."""
import itertools

import h3
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import r2_score

from app.backend.main import app
from gapmap import imagery
from gapmap.backtest import paired_bootstrap
from gapmap.model import bootstrap_r2, resampler
from gapmap.siting import coverage_upper_bound, greedy_max_coverage, hex_demand
from scripts.validate_robustness import intervals, neighbour_speed, own_else_neighbours


def test_resampler_rows_and_whole_blocks():
    rows = resampler(10, seed=1)()
    assert len(rows) == 10 and (rows == np.random.default_rng(1).integers(0, 10, 10)).all()
    groups = np.array(["a"] * 3 + ["b"] * 2 + ["c"])
    draw = resampler(6, groups, seed=0)
    for _ in range(20):
        n = np.bincount(draw(), minlength=6)
        assert n[0] == n[1] == n[2] and n[3] == n[4] and n[0] + n[3] + n[5] == 3      # 3 whole blocks per draw


def test_block_intervals_are_wider_when_errors_are_shared_by_a_block():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 25)
    y = rng.normal(0, 1, 1000)
    p = y + rng.normal(0, 1, 40)[groups]                      # one error per block
    width = lambda g: np.subtract(*[bootstrap_r2(y, {"p": p}, 300, groups=g)["p"][c] for c in ("r2_ci_high", "r2_ci_low")])
    assert width(groups) > 2 * width(None)
    ci = paired_bootstrap(y, {"ref": p, "good": y}, r2_score, "ref", 100, groups=groups)
    assert ci.loc["good", "ci_low"] > 0


def test_hex_demand_by_status():
    p = pd.DataFrame({"status": ["underserved", "served", "unmeasured", "sparse", "uninhabited"],
                      "population": [100.0, 100, 100, 10, 0], "p_underserved": [0.9, 0.9, 0.3, 0.9, 0.9]})
    assert np.allclose(hex_demand(p), [100, 0, 30, 0, 0])
    assert np.allclose(hex_demand(p, np.array([0.5, 1, 0.5, 1, 1])), [50, 0, 15, 0, 0])


def test_upper_bound_is_never_below_the_best_zones():
    rng = np.random.default_rng(2)
    cells = list(h3.grid_disk(h3.latlng_to_cell(39.0, 35.0, 6), 3))
    demand = pd.Series(rng.pareto(1.5, len(cells)), index=cells)
    disk = {c: [d for d in h3.grid_disk(c, 1) if d in demand.index] for c in cells}
    best = max(demand[list({*disk[a], *disk[b]})].sum() for a, b in itertools.combinations(cells, 2))
    greedy = greedy_max_coverage(demand, 2)["cumulative"].iloc[-1]
    assert greedy <= best + 1e-9 <= coverage_upper_bound(demand, 2) + 1e-6


def test_neighbour_rules_fall_back():
    t = pd.DataFrame({"own_log_kbps": [np.nan, 8.0, np.nan], "nb2_log_kbps": [9.0, 9.0, np.nan], "nb5_log_kbps": [7.0, 7.0, np.nan]})
    assert neighbour_speed(t, [5, 2], level=10.0).tolist() == [9.0, 9.0, 10.0]
    assert own_else_neighbours(t, [2, 5], level=10.0).tolist() == [9.0, 8.0, 10.0]


def test_intervals_difference_to_reference():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 300)
    r = intervals(y, {"ref": y + rng.normal(0, 0.2, 300), "bad": y + rng.normal(0, 1, 300)}, r2_score, "ref", None, 100, 0)
    assert r.loc["ref", "diff"] == 0 and r.loc["bad", "diff_hi"] < 0
    assert r.loc["ref", "lo"] < r.loc["ref", "value"] < r.loc["ref", "hi"]


@pytest.mark.parametrize("key, end", [(None, "style.json"), ("ab&c", "style.json?key=ab%26c")])
def test_basemap_style_with_and_without_key(monkeypatch, tmp_path, key, end):
    monkeypatch.delenv("CARTO_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text(f"CARTO_KEY={key or ''}\n", encoding="utf-8")
    assert imagery.basemap_style(env).endswith(end)


def test_basemap_script_sets_the_style(monkeypatch):
    monkeypatch.setenv("CARTO_KEY", "k1")
    r = TestClient(app).get("/api/basemap.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert r.text == 'window.GAPMAP_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json?key=k1";\n'
