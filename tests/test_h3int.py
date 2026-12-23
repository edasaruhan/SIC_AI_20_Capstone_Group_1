"""Vectorised H3 helpers agree with h3-py on real cells."""
import h3
import numpy as np
import pandas as pd
import pytest

from gapmap import h3int


@pytest.fixture(scope="module")
def cells():
    # res-8 cells around a few Turkish places (inc. disk neighbours), as an Arrow-string Series (pandas 3)
    seeds = [h3.latlng_to_cell(lat, lon, 8) for lat, lon in [(37.75, 39.32), (41.0, 29.0), (39.9, 32.85), (37.57, 43.74)]]
    out = sorted({c for s in seeds for c in h3.grid_disk(s, 6)})
    return pd.Series(out, dtype="str")


def test_to_int_and_back(cells):
    ints = h3int.to_int(cells)
    assert ints.dtype == np.uint64
    assert ints.tolist() == [int(c, 16) for c in cells]
    assert h3int.to_str(ints) == cells.tolist()
    # a sliced Arrow array (non-zero offset) and plain Python lists work too
    assert h3int.to_int(cells.iloc[5:20]).tolist() == [int(c, 16) for c in cells.iloc[5:20]]
    assert h3int.to_int(list(cells[:3])).tolist() == [int(c, 16) for c in cells[:3]]
    assert len(h3int.to_int(pd.Series([], dtype="str"))) == 0


@pytest.mark.parametrize("res", [0, 4, 5, 6, 7, 8])
def test_parent_matches_h3(cells, res):
    got = h3int.to_str(h3int.parent(h3int.to_int(cells), res))
    assert got == [h3.cell_to_parent(c, res) for c in cells]
    assert (h3int.resolution(h3int.parent(h3int.to_int(cells), res)) == res).all()


def test_parent_refuses_finer_resolution(cells):
    with pytest.raises(ValueError):
        h3int.parent(h3int.to_int(cells), 9)


def test_isin_matches_pandas(cells):
    allowed = pd.Index(cells.iloc[::3])
    want = cells.isin(allowed).to_numpy()
    assert (h3int.isin(cells, allowed) == want).all()
    assert h3int.isin(cells, []).sum() == 0
    with_null = pd.Series([cells[0], None, cells[1]], dtype="str")
    assert h3int.isin(with_null, [cells[0]]).tolist() == [True, False, False]
