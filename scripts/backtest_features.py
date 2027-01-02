"""Compare candidate feature sets: DECIDE on the backtest, CONFIRM on the forward split.

Usage:  python scripts/backtest_features.py [--res 8] [--n-boot 1000] [--only NAME ...]
Needs:  data/processed/features_r{res}.parquet and the Ookla files of the backtest year
        (signals.calibration_backtest_year, e.g. 2024 + quarters), the config year and the next
        year (e.g. 2026, from combine_ookla.py), plus the earlier years for the prior features.
Writes: data/processed/backtest_features{sfx}.csv     (metrics per variant and split)
        data/processed/backtest_features_ci{sfx}.csv  (paired bootstrap vs "current")

Splits (src/gapmap/backtest.py): train on year Y, test on Y's blind spots (< min_tests) that have
>= min_tests tests in Y + 1. backtest: Y = 2024; forward: Y = 2025. Metrics: regression R² of
log speed (backtest raw; forward calibrated with the line learned on the backtest, as in
train_model.py) and classifier ROC-AUC / PR-AUC for "< 10 Mb/s". Adopt a candidate only if it
helps on the backtest and the forward CI does not contradict it.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

from gapmap.backtest import calibration_from, fit_lgbm_params, make_split, metrics, paired_bootstrap, predict
from gapmap.config import load_config, resolution_args
from gapmap.forward import apply_calibration
from gapmap import layer_features as lf
from gapmap.model import spatial_groups
from gapmap.signals import NeighbourIndex, neighbour_means

def nb_fingerprint(t: pd.DataFrame, inter, res: int, year: int, cfg: dict) -> pd.DataFrame:
    """nb2_log_upload / nb2_log_latency: test-weighted upload and latency (log1p) of the measured
    hexes within 2 rings in `year`, the hex itself excluded."""
    a = pd.read_parquet(inter / f"ookla_fixed_{year}_r{res}.parquet", columns=["h3", "tests", "upload_kbps", "latency_ms"])
    a = a.assign(log_up=np.log1p(a["upload_kbps"]), log_lat=np.log1p(a["latency_ms"]))
    nb = neighbour_means(a, t["h3"], 2, {"nb2_log_upload": "log_up", "nb2_log_latency": "log_lat"})
    t = t.drop(columns=list(nb.columns), errors="ignore")
    return t.merge(nb, left_on="h3", right_index=True, how="left")


def nb_momentum(t: pd.DataFrame, inter, res: int, year: int, cfg: dict) -> pd.DataFrame:
    """Change of the neighbourhood since the year before: nb{k}_delta_log_kbps (speed) and
    nb{k}_delta_log_tests (test volume) – fibre roll-out spreading from hex to hex."""
    a = pd.read_parquet(inter / f"ookla_fixed_{year - 1}_r{res}.parquet", columns=["h3", "tests", "download_kbps"])
    prev = NeighbourIndex(a, t["h3"], ks=(2, 5), slow_kbps=cfg["labels"]["underserved_kbps"]).features()
    for k in (2, 5):
        t[f"nb{k}_delta_log_kbps"] = t[f"nb{k}_log_kbps"].to_numpy() - prev[f"nb{k}_log_kbps"].to_numpy()
        t[f"nb{k}_delta_log_tests"] = t[f"nb{k}_log_tests"].to_numpy() - prev[f"nb{k}_log_tests"].to_numpy()
    return t


def osm_context(t: pd.DataFrame, inter, res: int, year: int, cfg: dict) -> pd.DataFrame:
    """Numeric OSM context columns (scripts/build_osm_context.py). One OSM snapshot (2026) for
    every year, like the other OSM features."""
    c = pd.read_parquet(inter / f"osm_context_r{res}.parquet")
    num = [col for col in c.columns if col.startswith(("dist_", "n_"))]
    return t.drop(columns=num, errors="ignore").merge(c[["h3", *num]], on="h3", how="left")


def mobile(t: pd.DataFrame, inter, res: int, year: int, cfg: dict) -> pd.DataFrame:
    """The hex's own mobile Ookla speed / tests in `year` and those of its measured neighbours
    (2 and 5 rings, self excluded). Mobile tests also come from places without fixed tests."""
    m = pd.read_parquet(inter / f"ookla_mobile_{year}_r{res}.parquet", columns=["h3", "tests", "download_kbps"])
    own = m.set_index("h3")
    t["mob_log_kbps"] = np.log1p(own["download_kbps"].reindex(t["h3"]).to_numpy())
    t["mob_log_tests"] = np.log1p(own["tests"].reindex(t["h3"]).fillna(0).to_numpy())
    nb = NeighbourIndex(m, t["h3"], ks=(2, 5), slow_kbps=cfg["labels"]["underserved_kbps"]).features()
    for k in (2, 5):
        t[f"nb{k}_mob_log_kbps"] = nb[f"nb{k}_log_kbps"].to_numpy()
        t[f"nb{k}_mob_log_tests"] = nb[f"nb{k}_log_tests"].to_numpy()
    return t


def static_layers(t: pd.DataFrame, inter, res: int, year: int, cfg: dict) -> pd.DataFrame:
    """Overture buildings, GHSL, RWI, VIIRS, MLS+OpenCelliD LTE sites, OSM infrastructure
    (src/gapmap/layer_features.py; one snapshot for every year)."""
    return lf.add_static_layers(t, inter, res)


def mobile_fp(t: pd.DataFrame, inter, res: int, year: int, cfg: dict) -> pd.DataFrame:
    """Own and 2-ring mobile upload / latency of `year`."""
    return lf.mobile_fingerprint(t, inter, res, year)


MOB_OWN = ["mob_log_kbps", "mob_log_tests"]
MOB_NB = ["nb2_mob_log_kbps", "nb2_mob_log_tests", "nb5_mob_log_kbps", "nb5_mob_log_tests"]
SERVICES = ["dist_school_km", "dist_clinic_km", "dist_hospital_km", "dist_pharmacy_km"]
PLACES = ["dist_village_km", "dist_place_km"]
WATER = ["dist_river_km", "dist_lake_shore_km", "dist_bridge_km"]
OWN_FP = ["own_log_upload", "own_latency_ms"]
NB_FP = ["nb2_log_upload", "nb2_log_latency"]
# name -> {"add": [...], "drop": [...], "builders": [...], "params": {...}}; builders add the
# per-year columns the candidate needs (f(table, inter, res, year, cfg) -> table).
BLD = ["bld_log_n", "bld_log_n_k1", "bld_m2_share", "bld_mean_m2"]
GHSL = ["ghsl_height_m", "ghsl_log_volume"]
VIIRS = ["viirs_log", "viirs_log_max", "viirs_log_k1"]
REG = ["reg_dist_lte_km", "reg_lte_sites_5km", "reg_dist_lte_recent_km"]
REG_OPS = ["reg_dist_turkcell_km", "reg_dist_vodafone_km", "reg_dist_turk_telekom_km"]
OCID = ["dist_any_km", "dist_lte_km", "dist_turkcell_km", "dist_vodafone_km", "dist_turk_telekom_km", "sites_5km"]
LINES = ["dist_power_line_km", "dist_railway_km", "dist_motorway_km"]
TELECOM = ["dist_telecom_site_km", "n_comm_mast_k1", "dist_substation_km"]
PUBLIC = ["dist_public_km", "dist_townhall_km", "n_public"]
MOB_FP = ["mob_log_upload", "mob_log_latency", "nb2_mob_log_upload", "nb2_mob_log_latency"]
# Data-layer candidates (Burak-repo integration, Dec 2026)
LAYER_CANDIDATES: dict[str, dict] = {
    "layer: overture buildings": {"add": BLD, "builders": [static_layers]},
    "layer: buildings per person": {"add": ["bld_per_person", "bld_mean_m2"], "builders": [static_layers]},
    "layer: ghsl height+volume": {"add": GHSL, "builders": [static_layers]},
    "layer: meta rwi": {"add": ["rwi"], "builders": [static_layers]},
    "layer: viirs night lights": {"add": VIIRS, "builders": [static_layers]},
    "layer: buildings+ghsl+viirs": {"add": BLD + GHSL + VIIRS, "builders": [static_layers]},
    "layer: cell registry (add)": {"add": REG + REG_OPS, "builders": [static_layers]},
    "layer: cell registry (replace opencellid)": {"add": REG + REG_OPS, "drop": OCID, "builders": [static_layers]},
    "layer: power / rail / motorway": {"add": LINES, "builders": [static_layers]},
    "layer: telecom sites + masts": {"add": TELECOM, "builders": [static_layers]},
    "layer: public institutions": {"add": PUBLIC, "builders": [static_layers]},
    "layer: mobile upload+latency": {"add": MOB_FP, "builders": [mobile_fp]},
    "layer: all new layers": {"add": BLD + GHSL + ["rwi"] + VIIRS + REG + REG_OPS + LINES + TELECOM + PUBLIC + MOB_FP,
                              "builders": [static_layers, mobile_fp]},
}
CANDIDATES: dict[str, dict] = {
    # technology fingerprint of the hex's own sparse tests / its measured neighbours
    "own upload+latency": {"add": OWN_FP},
    "nb2 upload+latency": {"add": NB_FP, "builders": [nb_fingerprint]},
    "own+nb2 upload+latency": {"add": OWN_FP + NB_FP, "builders": [nb_fingerprint]},
    # terrain re-test (rejected in Dec 2026 on the forward set only; elevation left out: location proxy)
    "terrain slope+ruggedness": {"add": ["slope_mean_deg", "elev_std_m"]},
    # LightGBM settings
    "params: lr 0.03, 1000 trees": {"params": {"learning_rate": 0.03, "n_estimators": 1000}},
    "params: 31 leaves, min 50 rows": {"params": {"num_leaves": 31, "min_child_samples": 50}},
    "params: L2 5": {"params": {"reg_lambda": 5.0}},
    "params: 15 leaves, min 100 rows": {"params": {"num_leaves": 15, "min_child_samples": 100}},
    "params: 31 leaves, min 100 rows": {"params": {"num_leaves": 31, "min_child_samples": 100}},
    "params: 31 leaves, min 50, colsample 0.5": {"params": {"num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.5}},
    # OSM context (distances only; counts need the per-province mapping check first)
    "osm: services (school, clinic, hospital, pharmacy)": {"add": SERVICES, "builders": [osm_context]},
    # pharmacies (25.5 k in OSM) and hospitals (2.1 k) are nearly complete; schools ~1/3, clinics uneven
    "osm: pharmacy + hospital": {"add": ["dist_pharmacy_km", "dist_hospital_km"], "builders": [osm_context]},
    "osm: nearest village / place": {"add": PLACES, "builders": [osm_context]},
    "osm: river, lake, bridge": {"add": WATER, "builders": [osm_context]},
    "osm: all context distances": {"add": SERVICES + PLACES + WATER, "builders": [osm_context]},
    # mobile Ookla (2024 downloaded for the backtest, Dec 2026)
    "mobile: own hex": {"add": MOB_OWN, "builders": [mobile]},
    "mobile: neighbours": {"add": MOB_NB, "builders": [mobile]},
    "mobile: own + neighbours": {"add": MOB_OWN + MOB_NB, "builders": [mobile]},
    # roll-out momentum: how the neighbourhood changed since the year before
    "nb momentum (speed)": {"add": ["nb2_delta_log_kbps", "nb5_delta_log_kbps"], "builders": [nb_momentum]},
    "nb momentum (speed+tests)": {"add": ["nb2_delta_log_kbps", "nb5_delta_log_kbps", "nb2_delta_log_tests",
                                          "nb5_delta_log_tests"], "builders": [nb_momentum]},
    **LAYER_CANDIDATES,
}


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--n-boot",), {"type": int, "default": 1000}),
                                              (("--only",), {"nargs": "*", "default": None})])
    inter, proc = cfg["paths"]["interim"], cfg["paths"]["processed"]
    thr, year = cfg["labels"]["underserved_kbps"], cfg["ookla"]["year"]
    bt_year = cfg.get("signals", {}).get("calibration_backtest_year") or year - 1
    base = list(cfg["model"]["features"])
    cands = {k: v for k, v in CANDIDATES.items() if not a.only or k in a.only}
    variants = {"current": {"feats": base, "params": {}}}
    for name, c in cands.items():
        feats = [f for f in base if f not in c.get("drop", [])] + [f for f in c.get("add", []) if f not in base]
        variants[name] = {"feats": feats, "params": c.get("params", {})}
    builders = list({id(b): b for c in cands.values() for b in c.get("builders", [])}.values())

    static = pd.read_parquet(proc / f"features_r{res}.parquet")
    ann = lambda y: pd.read_parquet(inter / f"ookla_fixed_{y}_r{res}.parquet", columns=["h3", "download_kbps", "tests"])
    splits = {"backtest": make_split(static, inter, res, bt_year, ann(bt_year + 1), cfg, builders, f"backtest {bt_year}->{bt_year + 1}")}
    if (inter / f"ookla_fixed_{year + 1}_r{res}.parquet").exists():
        splits["forward"] = make_split(static, inter, res, year, ann(year + 1), cfg, builders, f"forward {year}->{year + 1}")
    for s in splits.values():
        print(f"{s.name}: {len(s.train):,} training rows, {len(s.test):,} blind spots measured later "
              f"({100 * (s.test.later_kbps < thr).mean():.1f}% slow)", flush=True)

    rows, preds = [], {k: {} for k in splits}
    for name, v in variants.items():
        params = fit_lgbm_params(cfg, **v["params"])
        p_bt = predict(splits["backtest"], v["feats"], params, thr)
        cal = calibration_from(splits["backtest"], p_bt)
        preds["backtest"][name] = p_bt
        rows.append({"variant": name, "split": "backtest", "n_feats": len(v["feats"]),
                     **metrics(splits["backtest"], p_bt, thr)})
        if "forward" in splits:
            p_fw = predict(splits["forward"], v["feats"], params, thr)
            p_fw["reg_cal"] = apply_calibration(p_fw["reg_raw"], splits["forward"].level, cal)
            preds["forward"][name] = p_fw
            rows.append({"variant": name, "split": "forward", "n_feats": len(v["feats"]),
                         **metrics(splits["forward"], p_fw, thr, cal)})
        print(f"  {name} done", flush=True)
    report = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n", report.round(3).to_string(index=False))
    report.to_csv(proc / f"backtest_features{sfx}.csv", index=False)

    if len(variants) > 1:
        cis = []
        for split, s in splits.items():
            y = np.log1p(s.test["later_kbps"].to_numpy(float))
            slow = (s.test["later_kbps"].to_numpy(float) < thr).astype(int)
            key = "reg_cal" if split == "forward" else "reg_raw"
            for metric, yy, k, fn in [("r2", y, key, r2_score), ("roc_auc", slow, "p_slow", roc_auc_score)]:
                ci = paired_bootstrap(yy, {n: p[k] for n, p in preds[split].items()}, fn, "current", a.n_boot,
                                      cfg["model"]["random_state"],
                                      groups=spatial_groups(s.test["h3"], cfg["grid"]["cv_block_resolution"]))
                cis.append(ci.assign(split=split, metric=f"{metric} ({k})" if metric == "r2" else metric))
        ci = pd.concat(cis).rename_axis("variant").reset_index()
        print("\nDifference vs current (paired bootstrap over spatial blocks, 95% CI):")
        print(ci.round(3).to_string(index=False))
        ci.to_csv(proc / f"backtest_features_ci{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
