"""Experiment: do measurement-based signals improve the slow-hex classifier?

Usage:  python scripts/compare_signals.py [--res 8] [--forward-year 2026] [--prior-years 2023 2024]
Reads:  features_r{res}.parquet, ookla_fixed_{year}q{1..4}_r{res}.parquet (training year),
        ookla_fixed_{forward_year}_r{res}.parquet, ookla_fixed_{prior}_r{res}.parquet (optional)
Writes: data/processed/signal_ablation{sfx}.csv

Variants (see src/gapmap/signals.py): baseline (config features) and baseline +
  own   – the hex's own sparse measurement (1–4 tests), leave-one-quarter-out for training rows
  nb    – test-weighted speed of measured neighbours (2 and 5 rings), self excluded
  prior – the hex's own speed in earlier years
  all   – all three
All variants use the same label: training year speed WITHOUT the quarter used for `own`
(= the annual speed for rows without such a quarter), so differences come from features only.

Two evaluations:
  spatial CV  – 5 res-4 block folds; neighbour features of held-out rows are rebuilt WITHOUT the
                held-out labelled hexes (no leakage; pessimistic, as a whole block is blind).
  forward     – train on all training-year hexes, test on hexes unmeasured in the training year
                with >= min_tests tests in the forward year (the deployment case, as in
                validate_forward.py); paired bootstrap 95% CI of the difference vs baseline.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from gapmap.config import load_config, resolution_args
from gapmap.model import spatial_groups
from gapmap.signals import NeighbourIndex, own_sparse, prior_years

OWN = ["own_log_kbps", "own_tests"]
NB = [f"nb{k}_{s}" for k in (2, 5) for s in ("log_kbps", "slow_share", "log_tests")]
PRIOR = ["prior_log_kbps", "prior_tests"]


def fit_predict(Xtr, ytr, Xte, params):
    m = lgb.LGBMClassifier(**params, is_unbalance=True, verbose=-1).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def scores(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[
        (("--forward-year",), {"type": int, "default": 2026}),
        (("--prior-years",), {"type": int, "nargs": "*", "default": [2023, 2024]}),
        (("--n-boot",), {"type": int, "default": 1000})])
    mc, inter, proc = cfg["model"], cfg["paths"]["interim"], cfg["paths"]["processed"]
    year, m, thr = cfg["ookla"]["year"], cfg["labels"]["min_tests"], cfg["labels"]["underserved_kbps"]
    params = {**mc["lgbm_params"], "random_state": mc["random_state"]}
    base = list(mc["features"])

    t = pd.read_parquet(proc / f"features_r{res}.parquet")
    # this script builds the signal features itself, so the baseline must not contain them
    sig = ["own_log_kbps", "own_tests", "prior_log_kbps", "prior_tests", "label_kbps", "label_tests"]
    base = [f for f in base if f not in sig]
    t = t.drop(columns=sig, errors="ignore")
    quarters = [pd.read_parquet(p) for q in (1, 2, 3, 4)
                if (p := inter / f"ookla_fixed_{year}q{q}_r{res}.parquet").exists()]
    own = own_sparse(quarters, m, mc["random_state"])
    own["own_log_kbps"] = np.log1p(own["own_kbps"])
    t = t.merge(own[["h3", "own_log_kbps", "own_tests", "label_kbps", "label_tests"]], on="h3", how="left")
    priors = [pd.read_parquet(p) for y in a.prior_years if (p := inter / f"ookla_fixed_{y}_r{res}.parquet").exists()]
    print(f"Prior-year tables found: {len(priors)} of {a.prior_years}")
    variants = {"baseline": base, "+own": base + OWN, "+nb": base + NB}
    if priors:
        t = t.merge(prior_years(priors), on="h3", how="left")
        variants["+prior"] = base + PRIOR
        variants["+own+nb"] = base + OWN + NB
        variants["+own+prior"] = base + OWN + PRIOR
    variants["+all"] = base + OWN + NB + (PRIOR if priors else [])

    src = t.loc[t["fixed_tests"] > 0, ["h3", "fixed_download_kbps", "fixed_tests"]].rename(
        columns={"fixed_download_kbps": "download_kbps", "fixed_tests": "tests"})
    nbi = NeighbourIndex(src, t["h3"], ks=(2, 5), slow_kbps=thr)
    nb_full = nbi.features().reset_index(drop=True)
    t = pd.concat([t.reset_index(drop=True), nb_full], axis=1)

    train_mask = (t["fixed_tests"] >= mc["min_tests_train"]).to_numpy()
    train = t[train_mask].reset_index(drop=True)
    y = (train["label_kbps"] < thr).astype(int).to_numpy()
    print(f"Training rows {len(train):,}, slow {y.mean():.3f}; with an own sparse quarter: "
          f"{train['own_tests'].notna().sum():,}")
    groups = spatial_groups(train["h3"], cfg["grid"]["cv_block_resolution"])
    folds = list(GroupKFold(n_splits=mc["n_splits"]).split(train, groups=groups))
    rural = (train["pop_density_km2"] < train["pop_density_km2"].quantile(0.25)).to_numpy()
    has_own = train["own_tests"].notna().to_numpy()

    # neighbour features per fold without the held-out labelled hexes
    fold_nb = []
    for _, te in folds:
        f = nbi.features(exclude=train["h3"].iloc[te]).reset_index(drop=True)
        fold_nb.append(f.loc[np.where(train_mask)[0][te]].reset_index(drop=True))

    # forward test set (deployment case)
    later = pd.read_parquet(inter / f"ookla_fixed_{a.forward_year}_r{res}.parquet", columns=["h3", "tests", "download_kbps"])
    unmeasured = (t["population"] >= 1) & ~(t["fixed_tests"] >= m)
    fw = t[unmeasured].merge(later, on="h3")
    fw = fw[fw["tests"] >= m].reset_index(drop=True)
    yf = (fw["download_kbps"] < thr).astype(int).to_numpy()
    fw_few = fw["own_tests"].notna().to_numpy()
    print(f"Forward test {a.forward_year}: {len(fw):,} hexes, slow {yf.mean():.3f}, "
          f"with own 1–{m - 1} tests in {year}: {fw['own_tests'].notna().sum():,}")

    rows, fw_preds = [], {}
    for name, feats in variants.items():
        oof = np.empty(len(train))
        for i, (tr, te) in enumerate(folds):
            Xte = train.iloc[te][feats].copy()
            nbc = [c for c in feats if c in NB]
            if nbc:
                Xte[nbc] = fold_nb[i][nbc].to_numpy()
            oof[te] = fit_predict(train.iloc[tr][feats], y[tr], Xte, params)
        fw_preds[name] = fit_predict(train[feats], y, fw[feats], params)
        r = {"variant": name, "n_features": len(feats)}
        r["cv_roc"], r["cv_pr"] = scores(y, oof)
        r["cv_roc_rural"], r["cv_pr_rural"] = scores(y[rural], oof[rural])
        r["cv_roc_own_rows"], r["cv_pr_own_rows"] = scores(y[has_own], oof[has_own])
        r["fw_roc"], r["fw_pr"] = scores(yf, fw_preds[name])
        # 1–4 tests in the training year vs none at all (93% of unmeasured hexes have none)
        r["fw_roc_few"], r["fw_pr_few"] = scores(yf[fw_few], fw_preds[name][fw_few])
        r["fw_roc_zero"], r["fw_pr_zero"] = scores(yf[~fw_few], fw_preds[name][~fw_few])
        rows.append(r)
        print(f"{name:10s} CV ROC {r['cv_roc']:.3f} PR {r['cv_pr']:.3f} rural ROC {r['cv_roc_rural']:.3f} | "
              f"forward ROC {r['fw_roc']:.3f} PR {r['fw_pr']:.3f} (few tests {r['fw_roc_few']:.3f}, "
              f"zero tests {r['fw_roc_zero']:.3f})", flush=True)

    # paired bootstrap on the forward test set
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(yf), len(yf)) for _ in range(a.n_boot)]
    idx = [i for i in idx if 0 < yf[i].sum() < len(i)]
    for r in rows:
        if r["variant"] == "baseline":
            continue
        d = np.array([[a_ - b_ for a_, b_ in zip(scores(yf[i], fw_preds[r["variant"]][i]),
                                                  scores(yf[i], fw_preds["baseline"][i]))] for i in idx])
        r["fw_roc_diff_lo"], r["fw_roc_diff_hi"] = np.percentile(d[:, 0], [2.5, 97.5])
        r["fw_pr_diff_lo"], r["fw_pr_diff_hi"] = np.percentile(d[:, 1], [2.5, 97.5])

    out = pd.DataFrame(rows).set_index("variant")
    pd.set_option("display.width", 220)
    print(f"\nRandom PR-AUC: CV {y.mean():.3f}, forward {yf.mean():.3f}")
    print(out.round(3).to_string())
    out.to_csv(proc / f"signal_ablation{sfx}.csv")


if __name__ == "__main__":
    main()
