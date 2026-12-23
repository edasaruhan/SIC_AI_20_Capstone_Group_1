"""Ablation: does a feature group improve the models under spatial block CV?

Usage:  python scripts/compare_features.py [--res 8] [--only NAME ...] [--n-boot 1000]
Reads:  data/processed/features_r{res}.parquet (+ the layer files of src/gapmap/layer_features.py)
Writes: data/processed/feature_ablation{sfx}.csv, feature_ablation_ci{sfx}.csv

Baseline = the features in config.yaml (minus any candidate below); every variant = baseline +
one candidate set, evaluated on the SAME spatial folds, so differences are paired per fold.
History: OSM roads + share_special were tested here and adopted (Dec 2026, see README "Key findings");
buildings_k1 and dist_telecom_km were rejected. Reported per variant:
  regression R² (log speed), all and lowest-density 25%;
  classifier (< 10 Mb/s) ROC-AUC and PR-AUC, all and lowest-density 25%;
  folds_better = in how many of the 5 folds the regression R² beat the baseline;
  95% CI of the difference to the baseline (R², ROC-AUC) from a paired BLOCK bootstrap: the
  res-4 CV blocks are resampled, so nearby hexes stay together (rows are spatially correlated).
Spatial-CV numbers of the current model are inflated by the prior features (see README) – decide
with scripts/backtest_features.py, use this as a second opinion.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from gapmap import layer_features as lf
from gapmap.config import load_config, resolution_args
from gapmap.model import spatial_groups, training_label

# Candidate feature sets (name -> columns). Mean elevation alone can act as a location proxy
# (the east is high), so slope / ruggedness are also tested without it.
BLD = ["bld_log_n", "bld_log_n_k1", "bld_m2_share", "bld_mean_m2"]
GHSL = ["ghsl_height_m", "ghsl_log_volume"]
VIIRS = ["viirs_log", "viirs_log_max", "viirs_log_k1"]
REG = ["reg_dist_lte_km", "reg_lte_sites_5km", "reg_dist_lte_recent_km",
       "reg_dist_turkcell_km", "reg_dist_vodafone_km", "reg_dist_turk_telekom_km"]
LINES = ["dist_power_line_km", "dist_railway_km", "dist_motorway_km"]
TELECOM = ["dist_telecom_site_km", "n_comm_mast_k1", "dist_substation_km"]
PUBLIC = ["dist_public_km", "dist_townhall_km", "n_public"]
MOB_FP = ["mob_log_upload", "mob_log_latency", "nb2_mob_log_upload", "nb2_mob_log_latency"]
CANDIDATES = {
    "terrain (elev+slope+std)": ["elev_mean_m", "slope_mean_deg", "elev_std_m"],
    "slope+std only": ["slope_mean_deg", "elev_std_m"],
    "elevation only": ["elev_mean_m"],
    # data layers (Burak-repo integration, Dec 2026)
    "overture buildings": BLD,
    "buildings per person": ["bld_per_person", "bld_mean_m2"],
    "ghsl height+volume": GHSL,
    "meta rwi": ["rwi"],
    "viirs night lights": VIIRS,
    "buildings+ghsl+viirs": BLD + GHSL + VIIRS,
    "cell registry": REG,
    "power / rail / motorway": LINES,
    "telecom sites + masts": TELECOM,
    "public institutions": PUBLIC,
    "mobile upload+latency": MOB_FP,
    "all new layers": BLD + GHSL + ["rwi"] + VIIRS + REG + LINES + TELECOM + PUBLIC + MOB_FP,
}


def block_bootstrap(y, a, b, groups, metric, n_boot, seed):
    """95% CI of metric(y, b) − metric(y, a), resampling whole spatial blocks."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    idx_by = [np.flatnonzero(codes == g) for g in range(len(uniq))]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(metric(y[idx], b[idx]) - metric(y[idx], a[idx]))
    return metric(y, b) - metric(y, a), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def run(train, feats, folds, params, thr):
    """Out-of-fold regression predictions and classifier probabilities + per-fold R²."""
    X = train[feats]
    kbps, tests = training_label(train, "fixed")
    y = np.log1p(kbps).to_numpy()
    slow = (kbps < thr).astype(int).to_numpy()
    w = np.log1p(tests).to_numpy()
    reg, prob, fold_r2 = np.empty(len(y)), np.empty(len(y)), []
    for tr, te in folds:
        m = lgb.LGBMRegressor(**params, verbose=-1).fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        reg[te] = m.predict(X.iloc[te])
        c = lgb.LGBMClassifier(**params, verbose=-1).fit(X.iloc[tr], slow[tr])
        prob[te] = c.predict_proba(X.iloc[te])[:, 1]
        fold_r2.append(r2_score(y[te], reg[te]))
    return y, slow, reg, prob, np.array(fold_r2)


def metrics(y, slow, reg, prob, mask):
    return {"r2": r2_score(y[mask], reg[mask]), "roc_auc": roc_auc_score(slow[mask], prob[mask]),
            "pr_auc": average_precision_score(slow[mask], prob[mask])}


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--only",), {"nargs": "*", "default": None}),
                                              (("--n-boot",), {"type": int, "default": 1000})])
    mc = cfg["model"]
    inter = cfg["paths"]["interim"]
    t = pd.read_parquet(cfg["paths"]["processed"] / f"features_r{res}.parquet")
    cands = {k: v for k, v in CANDIDATES.items() if not a.only or k in a.only}
    train = t[t["fixed_tests"] >= mc["min_tests_train"]].reset_index(drop=True)
    needed = {c for cols in cands.values() for c in cols}
    if needed - set(train.columns):
        train = lf.add_static_layers(train, inter, res)
        if needed & set(MOB_FP):
            train = lf.mobile_fingerprint(train, inter, res, cfg["ookla"]["year"])
    groups = spatial_groups(train["h3"], cfg["grid"]["cv_block_resolution"])
    folds = list(GroupKFold(n_splits=mc["n_splits"]).split(train, groups=groups))
    params = {**mc["lgbm_params"], "random_state": mc["random_state"]}
    thr = cfg["labels"]["underserved_kbps"]
    rural = (train["pop_density_km2"] < train["pop_density_km2"].quantile(0.25)).to_numpy()
    cand_cols = {c for cols in cands.values() for c in cols}
    base_feats = [f for f in mc["features"] if f not in cand_cols]
    missing = sorted(c for c in cand_cols if c not in train)
    if missing:
        raise SystemExit(f"Missing columns {missing} – build them and re-run build_features.py")

    variants = {"baseline": base_feats}
    variants.update({f"+{name}": base_feats + [c for c in cols if c not in base_feats] for name, cols in cands.items()})

    rows, base_fold, base_pred, cis = [], None, None, []
    for name, feats in variants.items():
        y, slow, reg, prob, fold_r2 = run(train, feats, folds, params, thr)
        allm = metrics(y, slow, reg, prob, np.ones(len(y), bool))
        rur = metrics(y, slow, reg, prob, rural)
        if base_fold is None:
            base_fold, base_pred = fold_r2, (reg, prob)
        else:
            for metric, yy, k, fn in (("r2", y, 0, r2_score), ("roc_auc", slow, 1, roc_auc_score)):
                d, lo, hi = block_bootstrap(yy, base_pred[k], (reg, prob)[k], groups, fn, a.n_boot,
                                            mc["random_state"])
                cis.append({"variant": name, "metric": metric, "diff": d, "ci_low": lo, "ci_high": hi})
        rows.append({"variant": name, "n_features": len(feats),
                     "r2": allm["r2"], "r2_rural": rur["r2"],
                     "roc_auc": allm["roc_auc"], "roc_auc_rural": rur["roc_auc"],
                     "pr_auc": allm["pr_auc"], "pr_auc_rural": rur["pr_auc"],
                     "folds_better": int((fold_r2 > base_fold + 1e-9).sum()),
                     "fold_r2_delta_min": (fold_r2 - base_fold).min(),
                     "fold_r2_delta_max": (fold_r2 - base_fold).max()})
        print(f"{name:28s} R² {allm['r2']:.3f}  rural {rur['r2']:.3f}  ROC {allm['roc_auc']:.3f}  "
              f"rural ROC {rur['roc_auc']:.3f}  PR {allm['pr_auc']:.3f}", flush=True)
    out = pd.DataFrame(rows).set_index("variant")
    pd.set_option("display.width", 200)
    print("\nPR-AUC baseline (random) = share slow =", round(train.eval(f"fixed_download_kbps < {thr}").mean(), 3))
    print(out.round(3).to_string())
    out.to_csv(cfg["paths"]["processed"] / f"feature_ablation{sfx}.csv")
    if cis:
        ci = pd.DataFrame(cis)
        print("\nDifference vs baseline (paired block bootstrap over res-4 blocks, 95% CI):")
        print(ci.round(4).to_string(index=False))
        ci.to_csv(cfg["paths"]["processed"] / f"feature_ablation_ci{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
