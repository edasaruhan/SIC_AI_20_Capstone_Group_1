"""Greedy maximal-coverage site selection on the H3 grid.

Each candidate site (a hex at the siting resolution) covers itself and its k-ring
neighbours. Greedy selection reaches at least (1 - 1/e) ≈ 63% of the optimum
(Nemhauser, Wolsey & Fisher, 1978).
"""
from __future__ import annotations

import heapq

import h3
import pandas as pd


def greedy_max_coverage(demand: pd.Series, n_sites: int, k: int = 1,
                        candidates=None) -> pd.DataFrame:
    """Pick `n_sites` hexes that cover the most demand.

    demand: Series indexed by H3 cell (siting resolution), e.g. population × priority score.
    candidates: optional iterable of allowed site hexes (default: all hexes with demand).
    Returns one row per chosen site with marginal and cumulative covered demand.
    """
    demand = demand[demand > 0]
    cand = list(candidates) if candidates is not None else list(demand.index)
    cover = {c: set(h3.grid_disk(c, k)) & set(demand.index) for c in cand}
    covered: set[str] = set()
    # lazy greedy: heap of (-upper bound gain, cell)
    heap = [(-demand.reindex(list(s)).sum(), c) for c, s in cover.items()]
    heapq.heapify(heap)
    chosen, total = [], 0.0
    while heap and len(chosen) < n_sites:
        neg_gain, c = heapq.heappop(heap)
        gain = demand.reindex(list(cover[c] - covered)).sum()
        if heap and gain < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-gain, c))
            continue
        if gain <= 0:
            break
        covered |= cover[c]
        total += gain
        chosen.append({"h3": c, "rank": len(chosen) + 1, "gain": gain, "cumulative": total})
    return pd.DataFrame(chosen)
