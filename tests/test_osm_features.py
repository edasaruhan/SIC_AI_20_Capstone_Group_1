"""OSM infrastructure features. All coordinates are synthetic, NOT real OSM data."""
import h3
import numpy as np
import pandas as pd

from gapmap.osm_features import KM_PER_DEG, densify, infra_features, ring_sum


def test_densify_spacing_and_length():
    # 1 km straight east-west line at 39°N
    kx = KM_PER_DEG * np.cos(np.radians(39.0))
    lon = np.array([32.0, 32.0 + 1.0 / kx])
    lat = np.array([39.0, 39.0])
    x, y = densify(lon, lat, 0.1)
    assert len(x) == 11 and np.allclose(y, 39.0)                   # 0, 0.1, …, 1.0 km
    assert np.allclose(np.diff(x) * kx, 0.1)
    x1, y1 = densify(lon[:1], lat[:1], 0.1)                        # single node -> one point
    assert len(x1) == 1


def test_ring_sum():
    c = h3.latlng_to_cell(39.93, 32.85, 8)
    nb = [n for n in h3.grid_disk(c, 1) if n != c][0]
    far = h3.latlng_to_cell(37.0, 35.0, 8)
    vals = pd.Series({c: 2.0, nb: 3.0, far: 100.0})
    assert ring_sum(vals, pd.Series([c]))[0] == 5.0                # own + neighbour, not the far cell


def test_infra_features_distances_and_counts():
    c = h3.latlng_to_cell(39.93, 32.85, 8)
    lat, lon = h3.cell_to_latlng(c)
    grid = pd.DataFrame({"h3": [c], "lat": [lat], "lon": [lon]})
    kx = KM_PER_DEG * np.cos(np.radians(lat))
    infra = {
        "major": pd.DataFrame({"lat": [lat], "lon": [lon + 2.0 / kx]}),           # 2 km east
        "minor": pd.DataFrame({"lat": [lat], "lon": [lon + 0.5 / kx]}),           # 0.5 km east
        "local": pd.DataFrame({"lat": [lat] * 3, "lon": [lon] * 3}),              # 3 samples in the hex
        "building": pd.DataFrame({"lat": [lat] * 4, "lon": [lon] * 4}),
        "telecom": pd.DataFrame({"lat": [lat + 3.0 / KM_PER_DEG], "lon": [lon]}),  # 3 km north
    }
    f = infra_features(grid, infra, 8, step_km=0.1).iloc[0]
    assert abs(f.dist_major_road_km - 2.0) < 0.02
    assert abs(f.dist_minor_road_km - 0.5) < 0.02                  # minor includes major roads
    # 3 local samples in the hex + the minor sample 0.5 km away, which lies in a neighbour (res-8
    # edge ≈ 0.46 km) and so counts in the k=1 ring; the major sample 2 km away is outside the ring
    assert np.isclose(f.road_km_k1, 0.1 * 4)
    assert f.buildings_k1 == 4
    assert abs(f.dist_telecom_km - 3.0) < 0.03
