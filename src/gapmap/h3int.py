"""Vectorised H3 helpers on uint64 cell ids.

The web app loads ~1 M res-8 cells. With pandas 3 the h3 columns are Arrow strings, and looping
over them in Python (h3.cell_to_parent per row, int(x, 16) per row, Series.isin) took most of the
app's ~24 s data load (Dec 2026). The H3 index is a 64-bit integer, so parents can be computed
with bit operations on whole arrays:

  bits 52–55 = resolution; digit r (1..15) = 3 bits at offset 3·(15 − r); unused digits = 7.
"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

_HEX = np.zeros(256, np.uint64)
for _i, _c in enumerate(b"0123456789abcdef"):
    _HEX[_c] = _i
for _i, _c in enumerate(b"ABCDEF"):
    _HEX[_c] = 10 + _i
_POW16 = np.uint64(16) ** np.arange(14, -1, -1, dtype=np.uint64)
_RES_MASK = np.uint64(0xF << 52)


def _arrow(cells) -> pa.Array:
    a = pa.array(cells) if not isinstance(cells, (pa.Array, pa.ChunkedArray)) else cells
    if isinstance(a, pa.ChunkedArray):
        a = a.combine_chunks()
    return pc.cast(a, pa.large_binary())


def to_int(cells) -> np.ndarray:
    """H3 ids as strings (Series, Index, list, array) -> uint64 array."""
    a = _arrow(cells)
    n = len(a)
    if n == 0:
        return np.zeros(0, np.uint64)
    lens = pc.binary_length(a)
    if a.null_count or pc.min(lens).as_py() != 15 or pc.max(lens).as_py() != 15:
        # every valid H3 cell has 15 hex digits (mode bit -> leading "8"); anything else the slow way
        return np.array([int(x, 16) for x in a.to_pylist()], dtype=np.uint64)
    start = int(np.frombuffer(a.buffers()[1], np.int64)[a.offset])     # large_binary: int64 offsets
    raw = np.frombuffer(a.buffers()[2], np.uint8)[start:start + 15 * n].reshape(n, 15)
    return (_HEX[raw] * _POW16).sum(axis=1, dtype=np.uint64)


def to_str(ints) -> list[str]:
    """uint64 array -> H3 id strings (lower-case hex, as h3-py writes them)."""
    return [format(int(x), "x") for x in np.asarray(ints, np.uint64)]


def resolution(ints) -> np.ndarray:
    return ((np.asarray(ints, np.uint64) & _RES_MASK) >> np.uint64(52)).astype(np.int64)


def parent(ints, res: int) -> np.ndarray:
    """Parent at resolution `res` of every cell (cells must be at resolution >= res)."""
    v = np.asarray(ints, np.uint64)
    if len(v) and resolution(v).min() < res:
        raise ValueError(f"cells coarser than resolution {res}")
    return (v & ~_RES_MASK) | (np.uint64(res) << np.uint64(52)) | np.uint64((1 << (3 * (15 - res))) - 1)


def isin(values, allowed) -> np.ndarray:
    """Boolean mask: which `values` (strings) are in `allowed` – Arrow's hash set, not pandas' isin
    (pandas 3 Arrow-string isin took 3–4 s for 1 M against 370 k values)."""
    a = pa.array(values) if not isinstance(values, (pa.Array, pa.ChunkedArray)) else values
    s = pa.array(allowed) if not isinstance(allowed, (pa.Array, pa.ChunkedArray)) else allowed
    if isinstance(s, pa.ChunkedArray):
        s = s.combine_chunks()
    if s.type != a.type:
        s = pc.cast(s, a.type)
    return np.asarray(pc.fill_null(pc.is_in(a, value_set=s), False).to_numpy(zero_copy_only=False), bool)

