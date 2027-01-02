"""Greedy maximal-coverage site selection on the H3 grid.

Each candidate site (a hex at the siting resolution) covers itself and its k-ring
neighbours. Greedy selection reaches at least (1 - 1/e) ≈ 63% of the optimum
(Nemhauser, Wolsey & Fisher, 1978).
"""
from __future__ import annotations

import heapq

import h3
import numpy as np
import pandas as pd


def hex_demand(pred: pd.DataFrame, factor=1.0) -> np.ndarray:
    """Gap-weighted people per hex: population × gap × factor, with gap = 1 for measured underserved
    hexes, the gap score for unmeasured ones and 0 for the rest (served, sparse, uninhabited).
    factor: residential share (landuse.residential_factor)."""
    gap = np.select([pred["status"] == "underserved", pred["status"] == "unmeasured"],
                    [1.0, pred["p_underserved"]], 0.0)
    return pred["population"].to_numpy(float) * gap * np.asarray(factor, float)


def greedy_max_coverage(demand: pd.Series, n_sites: int, k: int = 1,
                        candidates=None) -> pd.DataFrame:
    """Pick `n_sites` hexes that cover the most demand.

    demand: Series indexed by H3 cell (siting resolution), e.g. population × priority score.
    candidates: optional iterable of allowed site hexes (default: all hexes with demand).
    Returns one row per chosen site with marginal and cumulative covered demand.
    """
    demand = demand[demand > 0]
    cand = list(candidates) if candidates is not None else list(demand.index)
    cells = set(demand.index)                # built once: inside the loop it took minutes for 20 k cells
    cover = {c: set(h3.grid_disk(c, k)) & cells for c in cand}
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


def coverage_upper_bound(demand: pd.Series, n_sites: int, k: int = 1) -> float:
    """Most demand that any `n_sites` zones could cover (linear relaxation of the exact problem, so
    never below the true optimum). greedy / bound is a guaranteed share of the optimum."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, hstack, identity, vstack

    demand = demand[demand > 0]
    n = len(demand)
    pos = {c: i for i, c in enumerate(demand.index)}
    pairs = [(pos[d], j) for j, c in enumerate(demand.index) for d in h3.grid_disk(c, k) if d in pos]
    rows, cols = np.array(pairs).T
    near = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    # x = zone centres, y = covered cells: y_i <= sum of x_j within k rings of i; sum of x <= n_sites
    cover = hstack([-near, identity(n)])
    budget = coo_matrix((np.ones(n), (np.zeros(n, int), np.arange(n))), shape=(1, 2 * n))
    w = demand.to_numpy(float)
    res = linprog(np.r_[np.zeros(n), -w / w.sum()], A_ub=vstack([cover, budget]).tocsr(),
                  b_ub=np.r_[np.zeros(n), n_sites], bounds=(0, 1), method="highs")
    if res.status != 0:
        raise RuntimeError(f"linear program not solved: {res.message}")
    return float(-res.fun * w.sum())
