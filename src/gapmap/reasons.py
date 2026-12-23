"""Plain-language reasons from TreeSHAP contributions of the gap-score classifier.

For the 'below 10 Mb/s?' classifier a positive contribution raises the gap score. The top positive
contributions of a hex become sentences such as "Distance to nearest city: 48 km" (the settlement and
neighbour reasons with the value of a typical unmeasured hex next to them); the top negative ones say
what lowers the score.

Reference group (Dec 2026): SHAP explains the difference between a hex's score and the mean score of a
background sample. LightGBM's built-in TreeSHAP (`contributions`) uses the training data, i.e. measured,
mostly urban hexes – so for nearly every blind spot "small settlement" and "no test" came out as the
reasons, which says nothing about why THIS blind spot ranks above the others. `BlindSpotExplainer`
uses interventional TreeSHAP (shap package) against a fixed random sample of unmeasured hexes and so
answers "why is this hex's gap score higher than a typical unmeasured hex's?". Measured on 3,000
unmeasured hexes: settlement as reason 1 26.8% -> 9.6%; reasons 2–3 now name roads, city distance,
province rates and operator distances instead of settlement again. Background size 300: reason 1
agreed for 93% of hexes between two random samples (100 rows: 88%, 600 rows: 94%), ~85 ms per hex.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

# feature -> (label, unit/format)
LABELS = {
    "population": ("People in the hex", "people"),
    "log_population": ("People in the hex", "log_people"),
    "pop_density_km2": ("Population density", "per_km2"),
    "population_k1": ("People in the hex and its 6 neighbours", "people"),
    "dist_any_km": ("Distance to nearest mobile cell in OpenCelliD (any operator)", "km"),
    "dist_lte_km": ("Distance to nearest 4G/LTE cell in OpenCelliD", "km"),
    "dist_nr_km": ("Distance to nearest 5G cell in OpenCelliD", "km"),
    "dist_turkcell_km": ("Distance to nearest Turkcell cell in OpenCelliD", "km"),
    "dist_vodafone_km": ("Distance to nearest Vodafone cell in OpenCelliD", "km"),
    "dist_turk_telekom_km": ("Distance to nearest Türk Telekom cell in OpenCelliD", "km"),
    "sites_5km": ("Mobile cells within 5 km in OpenCelliD", "count"),
    "dist_town_km": ("Distance to nearest town", "km"),
    "dist_city_km": ("Distance to nearest city", "km"),
    "prov_fixed_bb_per100": ("Fixed-broadband subscriptions per 100 people (province)", "per100"),
    "prov_fiber_share": ("Fibre share of fixed broadband (province)", "share"),
    "prov_mobile_bb_per100": ("Mobile-broadband subscriptions per 100 people (province)", "per100"),
    "dist_major_road_km": ("Distance to nearest main road", "km"),
    "dist_minor_road_km": ("Distance to nearest secondary road", "km"),
    "road_km_k1": ("Road length in the hex and its 6 neighbours", "km"),
    "share_special": ("Share of industrial / airport / military land", "share"),
    "slope_mean_deg": ("Mean slope of the terrain", "deg"),
    "elev_std_m": ("Terrain ruggedness (elevation spread in the hex)", "m"),
}


# Features that measure the same thing are merged into one reason: their SHAP values are added
# (SHAP is additive, so the sum is the group's contribution). Without this, rural hexes almost
# always got "few people" as reason 1 (and sometimes 2 and 3), which says little to a planner.
# The sentence is neutral ("settlement size") on purpose: the group can raise the risk because the
# hex itself is small even when its neighbours are not, so "sparsely populated" would be wrong.
# road_km_k1 belongs here too: it correlates 0.90 with population_k1 (log, training hexes), so on
# its own it took reason 1 for 75% of hexes with sentences like "31 km of road" as a risk.
# group name -> member features
#
# Measurement signals (signals.py): speed and test count only make sense together, so each pair is
# one reason. A missing value is itself information ("no test here at all"), and SHAP can give it a
# positive contribution, so the sentence covers that case too.
GROUPS = {
    "settlement_group": ["population", "log_population", "pop_density_km2", "population_k1", "road_km_k1"],
    "own_group": ["own_log_kbps", "own_tests"],
    "prior_group": ["prior_log_kbps", "prior_tests"],
    "neighbour_group": ["nb2_log_kbps", "nb2_slow_share", "nb2_log_tests",
                        "nb5_log_kbps", "nb5_slow_share", "nb5_log_tests"],
}
# measurement group -> its test-count column (see top_reasons)
MEASUREMENT_GROUPS = {"own_group": "own_tests", "prior_group": "prior_tests", "neighbour_group": "nb5_log_tests"}
# Year labels in the measurement sentences; set_years() sets them from config.yaml.
YEARS = {"own": "2025", "prior": "2023–24"}
# shown next to a reason: "typical unmeasured hex: 2.1 km"
TYPICAL_LABEL = "typical unmeasured hex"


def set_years(cfg: dict) -> None:
    """Year labels of the measurement sentences from config.yaml (Ookla year, signals.prior_years)."""
    prior = cfg.get("signals", {}).get("prior_years", [])
    YEARS["own"] = str(cfg["ookla"]["year"])
    if prior:
        YEARS["prior"] = str(prior[0]) if len(prior) == 1 else f"{min(prior)}–{str(max(prior))[-2:]}"


def _measured(kbps_log, tests) -> tuple[str, str] | None:
    if tests is None or not np.isfinite(tests) or tests <= 0 or not np.isfinite(kbps_log):
        return None
    n = int(round(tests))
    return f"{np.expm1(kbps_log) / 1000:.1f} Mb/s", f"{n} test{'s' if n != 1 else ''}"


def _own_sentence(row: pd.Series) -> str:
    m = _measured(row.get("own_log_kbps", np.nan), row.get("own_tests", np.nan))
    if m is None:
        return f"No Ookla speed test in this hex in {YEARS['own']}"
    return f"Few speed tests here in {YEARS['own']}: {m[1]}, mean {m[0]}"


def _prior_sentence(row: pd.Series) -> str:
    m = _measured(row.get("prior_log_kbps", np.nan), row.get("prior_tests", np.nan))
    if m is None:
        return f"No Ookla speed test in this hex in {YEARS['prior']}"
    return f"Earlier measurement ({YEARS['prior']}): mean {m[0]} from {m[1]}"


RING_KM = {2: "1.5", 5: "4"}            # res-8 hexes: 2 rings ≈ 1.5 km, 5 rings ≈ 4 km around the hex


def _ring_has_tests(row: pd.Series, k: int) -> bool:
    tests = row.get(f"nb{k}_log_tests", np.nan)
    return tests is not None and bool(np.isfinite(tests)) and tests > 0


def _neighbour_ring(row: pd.Series) -> tuple[int, str] | None:
    """The ring the neighbour sentence describes: the one top_reasons picked (`_nb_ring`, the ring whose
    features carry most of the group's SHAP) if it holds tests, else 2 rings, else 5."""
    pref = row.get("_nb_ring")
    rings = ([int(pref)] if pref in RING_KM else []) + [2, 5]
    for k in rings:
        if _ring_has_tests(row, k):
            return k, RING_KM[k]
    return None


def _neighbour_sentence(row: pd.Series) -> str:
    ring = _neighbour_ring(row)
    if ring is None:
        return f"No measured hex within ~4 km in {YEARS['own']}"
    k, dist = ring
    n = int(round(np.expm1(row[f"nb{k}_log_tests"])))
    return (f"Measured hexes within ~{dist} km ({YEARS['own']}): mean "
            f"{np.expm1(row[f'nb{k}_log_kbps']) / 1000:.1f} Mb/s, "
            f"{100 * row[f'nb{k}_slow_share']:.0f}% of {n} tests below 10 Mb/s")


def _settlement_sentence(row: pd.Series) -> str:
    parts = []
    if "population" in row:
        parts.append(f"{format_value('population', row['population'])} people in the hex")
    if "population_k1" in row:
        parts.append(f"{format_value('population_k1', row['population_k1'])} with its 6 neighbours")
    text = "Settlement size: " + (", ".join(parts) if parts else "unknown")
    if "road_km_k1" in row:
        text += f"; {format_value('road_km_k1', row['road_km_k1'])} of road nearby"
    return text


GROUP_SENTENCES = {"settlement_group": _settlement_sentence, "own_group": _own_sentence,
                   "prior_group": _prior_sentence, "neighbour_group": _neighbour_sentence}


def format_value(feature: str, value: float) -> str:
    _, unit = LABELS.get(feature, (feature, ""))
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    if unit == "km":
        return f"{value:.1f} km" if value < 10 else f"{value:.0f} km"
    if unit == "people":
        return f"{value:,.0f}"
    if unit == "log_people":
        return f"{np.expm1(value):,.0f}"
    if unit == "per_km2":
        return f"{value:,.0f} per km²"
    if unit == "count":
        return f"{value:.0f}"
    if unit == "per100":
        return f"{value:.1f}"
    if unit == "share":
        return f"{100 * value:.0f}%"
    if unit == "deg":
        # qualifier helps the reader: in the data, flat plains (< 1°) AND steep land are slower
        # than gently sloped towns (U-shape, Dec 2026 analysis)
        q = " (flat)" if value < 2 else " (steep)" if value >= 15 else ""
        return (f"{value:.1f}°" if value < 10 else f"{value:.0f}°") + q
    if unit == "m":
        return f"{value:.0f} m"
    return f"{value:.3g}"


def sentence(feature: str, value: float) -> str:
    label = LABELS.get(feature, (feature, ""))[0]
    return f"{label}: {format_value(feature, value)}"


def typical_values(X: pd.DataFrame) -> dict:
    """Medians of the unmeasured hexes, shown next to each reason. Neighbour speeds and slow shares only
    over hexes that have measured neighbours in that ring (`nb2_kbps`, `nb2_slow_share`, …)."""
    out = {}
    for c in X.columns:
        if c.startswith(("nb2_", "nb5_", "own_", "prior_")):
            continue
        v = X[c].median()
        if pd.notna(v):
            out[c] = float(v)
    for k in (2, 5):
        if f"nb{k}_log_tests" in X.columns:
            m = X[f"nb{k}_log_tests"].fillna(0) > 0
            if m.any():
                out[f"nb{k}_kbps"] = float(np.expm1(X.loc[m, f"nb{k}_log_kbps"].median()))
                out[f"nb{k}_slow_share"] = float(X.loc[m, f"nb{k}_slow_share"].median())
    return out


def reference(name: str, row: pd.Series, typical: dict | None) -> str | None:
    """'typical unmeasured hex: …' for the settlement and neighbour reasons. None for the others: the
    hex's own / earlier tests speak for themselves against 10 Mb/s, and for single features the median
    misleads – SHAP compares the hex with every background hex, not with the median, so e.g. a main road
    3 km away raises the score (it is worse than the many blind spots right next to a main road) although
    the median is 4.4 km. With a median shown, 21% of reasons 2 and 33% of reasons 3 read as
    contradictions (Dec 2026, 21,578 explained hexes), mostly OpenCelliD distances and road distances,
    whose effect in the model is flat or step-shaped."""
    if not typical:
        return None
    if name == "settlement_group":
        parts = [f"{format_value('population', typical[c])}{' with its neighbours' if c == 'population_k1' else ' people'}"
                 for c in ("population", "population_k1") if c in typical and c in row]
        if "road_km_k1" in typical and "road_km_k1" in row:
            parts.append(f"{format_value('road_km_k1', typical['road_km_k1'])} of road")
        return f"{TYPICAL_LABEL}: {', '.join(parts)}" if parts else None
    if name == "neighbour_group":
        ring = _neighbour_ring(row)
        if ring is None or f"nb{ring[0]}_kbps" not in typical:
            return None
        k = ring[0]
        return (f"{TYPICAL_LABEL}: {typical[f'nb{k}_kbps'] / 1000:.1f} Mb/s, "
                f"{100 * typical[f'nb{k}_slow_share']:.0f}% below 10 Mb/s")
    return None


class BlindSpotExplainer:
    """Interventional TreeSHAP of the gap-score classifier against a fixed sample of unmeasured hexes
    (see the module note). Same interface as `contributions`: one column per feature plus 'bias'."""

    def __init__(self, booster: lgb.Booster, background: pd.DataFrame, typical: dict | None = None):
        import shap                                     # ~3 s import; only where reasons are computed

        self.features = booster.feature_name()
        self.background = background[self.features].astype(float)
        self.typical = typical or {}
        masker = shap.maskers.Independent(self.background, max_samples=len(self.background))
        self._ex = shap.TreeExplainer(booster, data=masker, feature_perturbation="interventional",
                                      model_output="raw")
        self.base_value = float(np.ravel(self._ex.expected_value)[0])

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        sv = self._ex.shap_values(X[self.features].astype(float), check_additivity=False)
        c = pd.DataFrame(sv, columns=self.features, index=X.index)
        c["bias"] = self.base_value
        return c

    def save(self, path: Path) -> None:
        bg = self.background.astype(object).where(self.background.notna(), None)
        path.write_text(json.dumps({"features": self.features, "background": bg.to_numpy().tolist(),
                                    "typical": self.typical}), encoding="utf-8")

    @classmethod
    def load(cls, booster: lgb.Booster, path: Path) -> "BlindSpotExplainer":
        d = json.loads(path.read_text(encoding="utf-8"))
        bg = pd.DataFrame(d["background"], columns=d["features"], dtype=float)
        return cls(booster, bg, d.get("typical"))


def contributions(booster: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """TreeSHAP contributions (log-odds) per feature; the 'bias' column is the model's base value."""
    c = booster.predict(X, pred_contrib=True)
    return pd.DataFrame(c, columns=[*X.columns, "bias"], index=X.index)


def group_contributions(contrib: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Merge grouped features (GROUPS): their SHAP values are summed into one column named after the group."""
    c = contrib[feats].copy()
    for group, members in GROUPS.items():
        present = [f for f in members if f in c.columns]
        if present:
            c[group] = c[present].sum(axis=1)
            c = c.drop(columns=present)
    return c


def _text(name: str, row: pd.Series) -> str:
    return GROUP_SENTENCES[name](row) if name in GROUP_SENTENCES else sentence(name, float(row[name]))


def top_reasons(X: pd.DataFrame, contrib: pd.DataFrame, k: int = 3, typical: dict | None = None,
                k_down: int = 0) -> pd.DataFrame:
    """For every row: the k features (or feature groups, see GROUPS) that raise the gap score most, as
    names, SHAP values and sentences (reason{j}, reason{j}_feature, reason{j}_shap). Fewer than k
    reasons are returned when fewer push the score up. With `typical` (typical_values) each reason also
    gets reason{j}_ref ("typical unmeasured hex: …"); with k_down > 0 the factors that lower the score
    most come as down{j}, down{j}_feature, down{j}_shap (negative), down{j}_ref."""
    cg = group_contributions(contrib, list(X.columns))
    # A missing measurement raised the score for almost every unmeasured hex with the old (training-
    # data) baseline: as reason 1 it took 80% of the top unmeasured hexes and pushed out the informative
    # reasons. So a measurement group is only a reason when the hex HAS such tests; the panel states
    # "no test" separately. Kept with the blind-spot baseline (no test is the normal case there).
    has_tests = {g: X[c].fillna(0).to_numpy() > 0 for g, c in MEASUREMENT_GROUPS.items()
                 if g in cg.columns and c in X.columns}
    names = list(cg.columns)
    vals = cg.to_numpy()
    up, down = vals.copy(), vals.copy()
    for g, ok in has_tests.items():
        up[~ok, names.index(g)] = -np.inf
        down[~ok, names.index(g)] = np.inf
    order_up = np.argsort(-up, axis=1)[:, :k]
    order_down = np.argsort(down, axis=1)[:, :k_down]
    # The neighbour group sums both rings; its sentence describes the ring that carries the contribution
    # (ring 5 did for 89% of the hexes whose sentence used to show ring 2).
    ring_shap = {k: contrib[[f for f in GROUPS["neighbour_group"] if f.startswith(f"nb{k}_") and f in contrib]]
                 .sum(axis=1).to_numpy() for k in RING_KM}
    rows = []
    for i in range(len(X)):
        rec = {}
        for prefix, idx, masked, sign in (("reason", order_up[i], up, 1), ("down", order_down[i], down, -1)):
            row = X.iloc[i].copy()
            row["_nb_ring"] = max(RING_KM, key=lambda k: sign * ring_shap[k][i])
            for j, f_i in enumerate(idx, start=1):
                v = vals[i, f_i]
                name = names[f_i]
                ok = bool(np.isfinite(masked[i, f_i]) and sign * v > 0)
                rec[f"{prefix}{j}_feature"] = name if ok else None
                rec[f"{prefix}{j}_shap"] = float(v) if ok else None
                rec[f"{prefix}{j}"] = _text(name, row) if ok else None
                if typical is not None:
                    rec[f"{prefix}{j}_ref"] = reference(name, row, typical) if ok else None
        rows.append(rec)
    return pd.DataFrame(rows, index=X.index)
