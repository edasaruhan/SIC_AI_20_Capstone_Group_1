"""Measurement-based features: what the Ookla data itself says about a hex beyond the label.

Three signals the base model ignores:

1. Own sparse measurement ("own_*"): 24 k unmeasured hexes (5.6 M people) have 1–4 fixed tests.
   Too few to be a label, but informative. For training hexes (>= min_tests) the annual mean IS
   the label, so a sparse observation is simulated with the quarterly files: one quarter with
   1..min_tests-1 tests becomes the feature and the label is taken from the OTHER quarters
   (leave-one-quarter-out), so the feature never contains the label's tests.
2. Neighbour measurements ("nb{k}_*"): test-weighted speed of hexes with tests within k rings,
   excluding the hex itself. Under spatial CV the labelled hexes of the held-out blocks must be
   removed from the sources (`exclude`), otherwise their labels leak into the test features.
3. Earlier years ("prior_*"): the hex's own Ookla speed in earlier years (e.g. 2023–2024).
   Training hexes (>= min_tests in the training year) nearly always have many earlier tests, so
   prior ≈ label there, while the blind spots have a handful. With `prior_quarters` the training
   rows get their prior from ONE random earlier quarter instead (`sparse_prior`), so the model
   sees sparse priors in training too (forward test 2026: regression R² 0.175 -> 0.220).
"""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd

from .ookla import combine_periods


def own_sparse(quarters: list[pd.DataFrame], min_tests: int = 5, seed: int = 42) -> pd.DataFrame:
    """Per hex: own_kbps / own_tests (sparse observation) and label_kbps / label_tests.

    quarters: per-hex tables (h3, download_kbps, upload_kbps, latency_ms, tests, devices, n_tiles)
    for the quarters of the training year.
    - annual tests < min_tests: own_* = annual values, label_* = annual values (not a training row).
    - annual tests >= min_tests: if some quarter has 1..min_tests-1 tests AND the other quarters
      still have >= min_tests, one such quarter (random, seeded) becomes own_* and the other
      quarters give label_*. Otherwise own_* is NaN and label_* = annual values.
    """
    rng = np.random.default_rng(seed)
    quarters = [d for d in quarters if len(d)]
    q = pd.concat([d.assign(q=i) for i, d in enumerate(quarters)], ignore_index=True)
    annual = combine_periods(quarters).set_index("h3")
    out = pd.DataFrame(index=annual.index)
    out["label_kbps"], out["label_tests"] = annual["download_kbps"], annual["tests"]
    out["own_kbps"], out["own_tests"] = np.nan, np.nan
    # upload / latency of the same sparse tests: a technology fingerprint (ADSL ~1 Mb/s up,
    # satellite / long radio links high latency)
    out["own_upload_kbps"], out["own_latency_ms"] = np.nan, np.nan

    sparse = annual["tests"] < min_tests
    out.loc[sparse, "own_kbps"] = annual.loc[sparse, "download_kbps"]
    out.loc[sparse, "own_tests"] = annual.loc[sparse, "tests"]
    out.loc[sparse, "own_upload_kbps"] = annual.loc[sparse, "upload_kbps"]
    out.loc[sparse, "own_latency_ms"] = annual.loc[sparse, "latency_ms"]

    q = q[q["h3"].isin(annual.index[~sparse])]
    q = q.assign(rest=q["h3"].map(annual["tests"]) - q["tests"])
    cand = q[(q["tests"] < min_tests) & (q["rest"] >= min_tests)]
    if not cand.empty:
        cand = cand.assign(r=rng.random(len(cand))).sort_values("r").drop_duplicates("h3")
        chosen = cand.set_index("h3")
        others = q.merge(chosen[["q"]].reset_index(), on="h3", suffixes=("", "_held"))
        others = others[others["q"] != others["q_held"]]
        lab = combine_periods([others.drop(columns=["q", "q_held", "rest"])]).set_index("h3")
        out.loc[chosen.index, "own_kbps"] = chosen["download_kbps"]
        out.loc[chosen.index, "own_tests"] = chosen["tests"]
        out.loc[chosen.index, "own_upload_kbps"] = chosen["upload_kbps"]
        out.loc[chosen.index, "own_latency_ms"] = chosen["latency_ms"]
        out.loc[lab.index, "label_kbps"] = lab["download_kbps"]
        out.loc[lab.index, "label_tests"] = lab["tests"]
    return out.reset_index()


class NeighbourIndex:
    """Sums of test-weighted neighbour statistics, computed once and updated per CV fold.

    sources: hexes with tests (h3, download_kbps, tests). For every target hex and ring size k,
    sums over sources within k rings, the target itself excluded:
      w = tests, wv = tests * log1p(kbps), ws = tests * [kbps < slow_kbps].
    """

    def __init__(self, sources: pd.DataFrame, targets, ks=(2, 5), slow_kbps: float = 10_000):
        self.targets = pd.Index(np.asarray(targets))
        self.ks, self.slow_kbps = tuple(ks), slow_kbps
        self.sources = sources[sources["tests"] > 0].reset_index(drop=True)
        self.total = {k: self._spread(self.sources, k) for k in self.ks}

    def _spread(self, src: pd.DataFrame, k: int) -> np.ndarray:
        """(len(targets), 3) array of w, wv, ws received from `src`, excluding self."""
        w = src["tests"].to_numpy(float)
        vals = np.column_stack([w, w * np.log1p(src["download_kbps"].to_numpy(float)),
                                w * (src["download_kbps"].to_numpy(float) < self.slow_kbps)])
        rows, cells = [], []
        for i, c in enumerate(src["h3"].to_numpy()):
            disk = h3.grid_disk(c, k)
            disk.remove(c)                       # exclude self
            cells.extend(disk)
            rows.extend([i] * len(disk))
        pos = self.targets.get_indexer(cells)
        keep = pos >= 0
        out = np.zeros((len(self.targets), 3))
        np.add.at(out, pos[keep], vals[np.asarray(rows)[keep]])
        return out

    def features(self, exclude=None) -> pd.DataFrame:
        """Neighbour features for all targets; `exclude` = source h3 ids to leave out (held-out labels)."""
        cols = {}
        drop = None
        if exclude is not None and len(exclude):
            drop = self.sources[self.sources["h3"].isin(set(exclude))]
        for k in self.ks:
            s = self.total[k] if drop is None or drop.empty else self.total[k] - self._spread(drop, k)
            w = np.where(s[:, 0] > 1e-9, s[:, 0], np.nan)
            cols[f"nb{k}_log_kbps"] = s[:, 1] / w
            cols[f"nb{k}_slow_share"] = s[:, 2] / w
            cols[f"nb{k}_log_tests"] = np.log1p(np.nan_to_num(w))
        return pd.DataFrame(cols, index=self.targets)


def add_signal_features(table: pd.DataFrame, quarters: list[pd.DataFrame], priors: list[pd.DataFrame],
                        min_tests: int = 5, seed: int = 42, prior_quarters: list[pd.DataFrame] | None = None,
                        neighbour_rings=(), slow_kbps: float = 10_000) -> pd.DataFrame:
    """Add own_log_kbps, own_tests, label_kbps, label_tests (from the training year's quarters)
    and prior_log_kbps, prior_tests (from earlier years) to the feature table.

    Without quarterly files the own_* features only cover hexes with < min_tests annual tests and
    the labels equal the annual values (no simulated sparse observation for training rows).
    prior_quarters: the earlier years' quarterly tables; if given, training rows (fixed_tests >=
    min_tests) get a sparse prior from one random quarter (see `sparse_prior`).
    neighbour_rings: e.g. (2, 5) -> nb{k}_* features from the training year's measured hexes
    (`NeighbourIndex`, the hex itself excluded).
    """
    nb_cols = [c for c in table.columns if c.startswith("nb") and c[2:3].isdigit()]
    out = table.drop(columns=["own_log_kbps", "own_tests", "own_log_upload", "own_latency_ms",
                              "label_kbps", "label_tests",
                              "prior_log_kbps", "prior_tests", *nb_cols], errors="ignore")
    if quarters:
        own = own_sparse(quarters, min_tests, seed)
    else:
        own = out.loc[out["fixed_tests"] > 0, ["h3", "fixed_download_kbps", "fixed_tests"]].rename(
            columns={"fixed_download_kbps": "label_kbps", "fixed_tests": "label_tests"})
        sparse = own["label_tests"] < min_tests
        own["own_kbps"] = own["label_kbps"].where(sparse)
        own["own_tests"] = own["label_tests"].where(sparse)
        for col, src in (("own_upload_kbps", "fixed_upload_kbps"), ("own_latency_ms", "fixed_latency_ms")):
            vals = out.set_index("h3")[src] if src in out else pd.Series(np.nan, index=out["h3"])
            own[col] = own["h3"].map(vals).where(sparse)
    own["own_log_kbps"] = np.log1p(own["own_kbps"])
    own["own_log_upload"] = np.log1p(own["own_upload_kbps"])
    out = out.merge(own[["h3", "own_log_kbps", "own_tests", "own_log_upload", "own_latency_ms",
                         "label_kbps", "label_tests"]], on="h3", how="left")
    if priors:
        pr = prior_years(priors)
        if prior_quarters:
            train = out.loc[out["fixed_tests"].fillna(0) >= min_tests, "h3"]
            sp = sparse_prior(prior_quarters, train, seed)
            pr = pd.concat([pr[~pr["h3"].isin(set(train))], sp], ignore_index=True)
        out = out.merge(pr, on="h3", how="left")
    else:
        out["prior_log_kbps"], out["prior_tests"] = np.nan, np.nan
    if len(neighbour_rings):
        src = out.loc[out["fixed_tests"].fillna(0) > 0, ["h3", "fixed_download_kbps", "fixed_tests"]]
        src = src.rename(columns={"fixed_download_kbps": "download_kbps", "fixed_tests": "tests"})
        nb = NeighbourIndex(src, out["h3"], ks=tuple(neighbour_rings), slow_kbps=slow_kbps).features()
        out = pd.concat([out.reset_index(drop=True), nb.reset_index(drop=True)], axis=1)
    return out


def neighbour_means(src: pd.DataFrame, targets, k: int, values: dict[str, str]) -> pd.DataFrame:
    """Test-weighted means of `values` ({output name: source column}) over the measured hexes within
    k rings of each target, the target itself excluded. src needs h3, tests and the value columns."""
    src = src[src["tests"] > 0].reset_index(drop=True)
    targets = pd.Index(np.asarray(targets))
    w = src["tests"].to_numpy(float)
    cols = [w] + [w * src[c].to_numpy(float) for c in values.values()]
    ok = np.all(np.isfinite(np.column_stack(cols)), axis=1)
    vals = np.column_stack(cols)[ok]
    rows, cells = [], []
    for i, c in enumerate(src["h3"].to_numpy()[ok]):
        disk = h3.grid_disk(c, k)
        disk.remove(c)
        cells.extend(disk)
        rows.extend([i] * len(disk))
    pos = targets.get_indexer(cells)
    keep = pos >= 0
    acc = np.zeros((len(targets), vals.shape[1]))
    np.add.at(acc, pos[keep], vals[np.asarray(rows)[keep]])
    wsum = np.where(acc[:, 0] > 1e-9, acc[:, 0], np.nan)
    return pd.DataFrame({name: acc[:, j + 1] / wsum for j, name in enumerate(values)}, index=targets)


def sparse_prior(quarters: list[pd.DataFrame], hexes, seed: int = 42) -> pd.DataFrame:
    """prior_log_kbps / prior_tests of `hexes` from ONE random earlier quarter in which the hex had
    tests (seeded). Simulates the sparse prior of a blind spot for a densely measured training hex."""
    keep = set(hexes)
    d = pd.concat([q.loc[q["h3"].isin(keep) & (q["tests"] > 0), ["h3", "download_kbps", "tests"]]
                   for q in quarters], ignore_index=True)
    rng = np.random.default_rng(seed)
    d = d.assign(r=rng.random(len(d))).sort_values("r").drop_duplicates("h3")
    return pd.DataFrame({"h3": d["h3"].to_numpy(), "prior_log_kbps": np.log1p(d["download_kbps"].to_numpy(float)),
                         "prior_tests": d["tests"].to_numpy(float)})


def prior_years(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Own speed in earlier years: prior_log_kbps (test-weighted over all given tables) and prior_tests."""
    d = combine_periods(tables)
    return pd.DataFrame({"h3": d["h3"], "prior_log_kbps": np.log1p(d["download_kbps"]),
                         "prior_tests": d["tests"]})
