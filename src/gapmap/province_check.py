"""External plausibility check at province level: our data and model vs official statistics.

One row per province (81) with
- WorldPop population (our grid) and, if available, TÜİK ADNKS population,
- BTK fixed-broadband / fibre subscriptions,
- Ookla fixed tests and test-weighted mean speed (our label data),
- our hex status and model risk aggregated to the province.

Then Spearman rank correlations between them. Each pair is tagged
- "independent": the two sides come from different sources and nothing in our pipeline
  links them (e.g. Ookla tests vs BTK subscriptions, WorldPop vs TÜİK), or
- "circular": the model was given the BTK side as a feature (prov_fixed_bb_per100,
  prov_fiber_share, prov_mobile_bb_per100), so agreement is partly built in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .context import norm_name

# (x, y, kind, what it checks)
PAIRS = [
    # Per capita on both sides: raw counts (tests vs subscriptions) correlate mainly through
    # province size (each has rho ~0.85-0.93 with population).
    ("tests_per_100_people", "fixed_bb_per100", "independent",
     "Ookla tests per person follow broadband uptake per person"),
    ("tests_per_1000_subs", "fixed_bb_per100", "independent",
     "Ookla oversamples provinces with high broadband uptake"),
    ("ookla_speed_mbps", "fiber_share", "independent",
     "measured speed is higher where more subscriptions are fibre"),
    ("ookla_speed_mbps", "fixed_bb_per100", "independent",
     "measured speed is higher where broadband uptake is higher"),
    ("slow_share_measured", "fiber_share", "independent",
     "share of measured people below 10 Mb/s is lower where fibre share is higher"),
    ("measured_share", "fixed_bb_per100", "independent",
     "more of the population is covered by reliable tests where uptake is higher"),
    ("risk_share", "fixed_bb_per100", "circular",
     "model risk is higher where uptake is lower (BTK is a model feature)"),
    ("risk_share", "fiber_share", "circular",
     "model risk is higher where fibre share is lower (BTK is a model feature)"),
    ("high_band_share", "fixed_bb_per100", "circular",
     "share of people in high-risk hexes vs uptake (BTK is a model feature)"),
    ("population", "tuik_population", "independent",
     "WorldPop totals per province match the official register"),
]


def _demand(status: pd.Series, p: pd.Series) -> np.ndarray:
    """Risk weight per hex, as in siting: 1 measured underserved, 0 served, P(slow) unmeasured."""
    return np.select([status == "underserved", status == "served", status == "unmeasured"],
                     [1.0, 0.0, p.fillna(0).to_numpy()], 0.0)


def province_table(hexes: pd.DataFrame, btk: pd.DataFrame, tuik: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aggregate hexes to provinces and join official statistics.

    hexes needs h3, province, population, fixed_tests, fixed_download_kbps, status,
    p_underserved, risk_band. btk needs province, fixed_broadband, fiber.
    tuik (optional) needs province, population.
    """
    d = hexes.copy()
    d["key"] = d["province"].map(norm_name)
    tests = d["fixed_tests"].fillna(0)
    measured = d["status"].isin(["served", "underserved"])
    d = d.assign(
        tests=tests,
        kbps_x_tests=d["fixed_download_kbps"].fillna(0) * tests,
        risk_people=_demand(d["status"], d["p_underserved"]) * d["population"],
        measured_people=np.where(measured, d["population"], 0.0),
        slow_people=np.where(d["status"] == "underserved", d["population"], 0.0),
        high_people=np.where(d["risk_band"] == "high", d["population"], 0.0),
    )
    g = d.groupby("key").agg(
        province=("province", "first"), population=("population", "sum"), ookla_tests=("tests", "sum"),
        kbps_x_tests=("kbps_x_tests", "sum"), risk_people=("risk_people", "sum"),
        measured_people=("measured_people", "sum"), slow_people=("slow_people", "sum"),
        high_people=("high_people", "sum"))

    b = btk.assign(key=btk["province"].map(norm_name)).set_index("key")[["fixed_broadband", "fiber"]]
    missing = sorted(set(g.index) - set(b.index))
    if missing:
        raise ValueError(f"Provinces not found in the BTK table: {missing}")
    g = g.join(b)
    if tuik is not None:
        t = tuik.assign(key=tuik["province"].map(norm_name)).set_index("key")["population"]
        missing = sorted(set(g.index) - set(t.index))
        if missing:
            raise ValueError(f"Provinces not found in the TÜİK table: {missing}")
        g["tuik_population"] = t
        g["worldpop_over_tuik"] = g["population"] / g["tuik_population"]

    g["fixed_bb_per100"] = 100 * g["fixed_broadband"] / g["population"]
    g["fiber_share"] = g["fiber"] / g["fixed_broadband"]
    g["tests_per_100_people"] = 100 * g["ookla_tests"] / g["population"]
    g["tests_per_1000_subs"] =1000 * g["ookla_tests"] / g["fixed_broadband"]
    g["ookla_speed_mbps"] = g["kbps_x_tests"] / g["ookla_tests"].where(g["ookla_tests"] > 0) / 1000
    g["measured_share"] = g["measured_people"] / g["population"]
    g["slow_share_measured"] = g["slow_people"] / g["measured_people"].where(g["measured_people"] > 0)
    g["risk_share"] = g["risk_people"] / g["population"]
    g["high_band_share"] = g["high_people"] / g["population"]
    return g.drop(columns="kbps_x_tests").reset_index(drop=True)


def correlations(table: pd.DataFrame, pairs=PAIRS) -> pd.DataFrame:
    """Spearman rank correlation for every pair whose columns exist in the table."""
    rows = []
    for x, y, kind, what in pairs:
        if x not in table or y not in table:
            continue
        ok = table[[x, y]].dropna()
        r = spearmanr(ok[x], ok[y])
        rows.append({"x": x, "y": y, "kind": kind, "n": len(ok), "spearman": float(r.statistic),
                     "p_value": float(r.pvalue), "checks": what})
    return pd.DataFrame(rows)
