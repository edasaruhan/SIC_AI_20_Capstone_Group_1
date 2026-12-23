import h3

from gapmap.grid import build_grid

# Small square around Eskişehir city centre (~0.2° × 0.2°)
SQUARE = {"type": "Polygon", "coordinates": [[[30.4, 39.7], [30.6, 39.7], [30.6, 39.9], [30.4, 39.9], [30.4, 39.7]]]}


def test_grid_cells_are_inside_and_at_resolution():
    g = build_grid(SQUARE, 7)
    assert len(g) > 0
    assert all(h3.get_resolution(c) == 7 for c in g["h3"])
    assert g["lon"].between(30.4, 30.6).all() and g["lat"].between(39.7, 39.9).all()


def test_mean_area_matches_h3_res7():
    g = build_grid(SQUARE, 7)
    assert 4.0 < g["area_km2"].mean() < 6.5   # H3 res-7 average is ~5.16 km²
