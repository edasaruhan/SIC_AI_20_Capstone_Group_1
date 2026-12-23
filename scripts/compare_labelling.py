"""Labelling rules for blind spots, compared on the forward test (report only – no status change).

Usage:  python scripts/compare_labelling.py [--year 2026] [--res 8] [--n-boot 1000]
Needs:  data/processed/predictions.parquet, features_r{res}.parquet, cv_report_classifier.csv,
        data/interim/ookla_fixed_{year}_r{res}.parquet
Writes: data/processed/labelling_{year}.csv          (precision / recall per rule, with 95% CIs)
        data/processed/labelling_{year}_matched.csv  (each speed rule vs the gap score at the same volume)
        data/processed/labelling_{year}_country.csv  (hexes / people each rule would flag nationwide)

Question: the team's second prototype (Burak Evren) labels an unmeasured hex "underserved" when
its PREDICTED download speed is < 10 Mb/s (labels.assign_serving_status). Ours gives unmeasured
hexes a gap score and relative bands (high = top 10%, medium = next 20%) instead of a label.
Test set = the same as validate_forward.py: inhabited hexes with < min_tests tests in the training
year (unmeasured or sparse) and >= min_tests tests in `year`; truth = later speed < 10 Mb/s.

Rules (flag = 1):
  bands: high / high+medium            current relative bands (sparse hexes are never in a band)
  classifier: P >= F1 threshold        the raw score's best-F1 cut from spatial CV (cv_report_classifier.csv)
  classifier: calibrated P >= 0.5      p_slow_cal (Platt, train_classifier.py)
  speed: raw / calibrated < 10 Mb/s    regression prediction (pred_download_kbps_raw / pred_download_kbps)
  speed: P10 < 10 Mb/s                 LightGBM quantile regression (alpha 0.1), same features, weights
                                       and training rows as train_model.py, not calibrated
  combined: band AND / OR speed < 10   the band and the raw speed rule together (AND = both agree)
"Expected": the sum of the calibrated chance – a count without labelling single hexes (the chance
was learned on blind spots that DID get measured a year later, not on a random sample).
"Matched": a rule that flags k hexes is compared with the k hexes of highest gap score – so the
difference is the ranking, not the volume (paired bootstrap over test hexes).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from gapmap.config import load_config, resolution_args
from gapmap.model import fit, training_label


def rule_metrics(flag: np.ndarray, slow: np.ndarray, people: np.ndarray) -> dict:
    tp = flag & slow
    return {"flagged": int(flag.sum()), "flagged_share": flag.mean(),
            "precision": tp.sum() / max(flag.sum(), 1), "recall": tp.sum() / max(slow.sum(), 1),
            "slow_caught": int(tp.sum()),
            "people_flagged": people[flag].sum(), "people_recall": people[tp].sum() / max(people[slow].sum(), 1),
            "f1": 2 * tp.sum() / max(flag.sum() + slow.sum(), 1)}


def boot_ci(flag, slow, people, n_boot, seed) -> dict:
    rng = np.random.default_rng(seed)
    n, out = len(slow), {"precision": [], "recall": []}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        m = rule_metrics(flag[i], slow[i], people[i])
        out["precision"].append(m["precision"])
        out["recall"].append(m["recall"])
    return {f"{k}_{q}": float(np.percentile(v, p)) for k, v in out.items() for q, p in (("lo", 2.5), ("hi", 97.5))}


def top_k(score: np.ndarray, k: int) -> np.ndarray:
    flag = np.zeros(len(score), bool)
    if k:
        flag[np.argsort(-score, kind="stable")[:k]] = True
    return flag


def p10_model(t: pd.DataFrame, cfg: dict) -> np.ndarray:
    """log1p kbps P10 for every row of t, trained like train_model.py (quantile objective)."""
    mc = cfg["model"]
    train = t[t["fixed_tests"] >= mc["min_tests_train"]]
    kbps, tests = training_label(train, "fixed")
    params = {**mc["lgbm_params"], "random_state": mc["random_state"], "objective": "quantile", "alpha": 0.1}
    m = fit(train[mc["features"]], np.log1p(kbps), params, np.log1p(tests))
    return m.predict(t[mc["features"]])


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--year",), {"type": int, "default": 2026}),
                                              (("--n-boot",), {"type": int, "default": 1000})])
    proc, inter = cfg["paths"]["processed"], cfg["paths"]["interim"]
    m, thr, seed = cfg["labels"]["min_tests"], cfg["labels"]["underserved_kbps"], cfg["model"]["random_state"]

    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet")
    feats = pd.read_parquet(proc / f"features_r{res}.parquet")
    pred = pred.merge(pd.DataFrame({"h3": feats["h3"], "p10_kbps": np.expm1(p10_model(feats, cfg))}), on="h3")
    f1_cut = float(pd.read_csv(proc / f"cv_report_classifier{sfx}.csv", index_col=0).loc["spatial CV", "threshold"])

    def flags(d: pd.DataFrame) -> dict[str, np.ndarray]:
        band = d["risk_band"].fillna("").to_numpy()
        high, hm = band == "high", np.isin(band, ["high", "medium"])
        fast = (d["pred_download_kbps_raw"] < thr).to_numpy()
        p10 = (d["p10_kbps"] < thr).to_numpy()
        return {
            "bands: high": band == "high",
            "bands: high+medium": np.isin(band, ["high", "medium"]),
            f"classifier: P >= F1 threshold ({f1_cut:.3f})": (d["p_underserved"] >= f1_cut).to_numpy(),
            "classifier: calibrated P >= 0.5": (d["p_slow_cal"] >= 0.5).to_numpy(),
            "speed: raw prediction < 10 Mb/s": (d["pred_download_kbps_raw"] < thr).to_numpy(),
            "speed: calibrated prediction < 10 Mb/s": (d["pred_download_kbps"] < thr).to_numpy(),
            "speed: P10 < 10 Mb/s": p10,
            # combined: band AND speed rule agree (more certain) / either of them (wider net)
            "combined: high AND speed < 10": high & fast,
            "combined: high+medium AND speed < 10": hm & fast,
            "combined: high AND P10 < 10": high & p10,
            "combined: high OR speed < 10": high | fast,
            "combined: high+medium OR speed < 10": hm | fast,
        }

    later = pd.read_parquet(inter / f"ookla_fixed_{a.year}_r{res}.parquet", columns=["h3", "tests", "download_kbps"])
    blind = pred[pred["status"].isin(["unmeasured", "sparse"])]
    test = blind.merge(later.rename(columns={"tests": "tests_later", "download_kbps": "kbps_later"}), on="h3")
    test = test[test["tests_later"] >= m].reset_index(drop=True)
    slow = (test["kbps_later"] < thr).to_numpy()
    people = test["population"].to_numpy(float)
    print(f"Test set: {len(test):,} blind spots of {cfg['ookla']['year']} with >= {m} tests in {a.year} "
          f"({(test.status == 'sparse').sum():,} sparse); {slow.sum():,} slow = {100 * slow.mean():.1f}%; "
          f"{people[slow].sum():,.0f} of {people.sum():,.0f} people in slow hexes")

    q = test["p_slow_cal"].to_numpy()
    print(f"Expected from the calibrated chance (sum of p_slow_cal): {q.sum():,.0f} slow hexes "
          f"(really {slow.sum():,}), {(q * people).sum():,.0f} people (really {people[slow].sum():,.0f})")
    for st in ("unmeasured", "sparse"):
        mk = (test["status"] == st).to_numpy()
        print(f"  {st}: expected {q[mk].sum():,.0f} hexes / {(q * people)[mk].sum():,.0f} people, "
              f"really {slow[mk].sum():,} / {people[slow & mk].sum():,.0f}")

    score = test["p_underserved"].to_numpy()
    ranking = pd.DataFrame({name: {"roc_auc": roc_auc_score(slow, s), "pr_auc": average_precision_score(slow, s)}
                            for name, s in [("gap score P(slow)", score),
                                            ("−predicted speed (calibrated)", -test["pred_download_kbps"].to_numpy()),
                                            ("−P10 speed", -test["p10_kbps"].to_numpy())]}).T
    print("\nRanking quality (all test hexes):\n", ranking.round(3).to_string())

    rows, matched = [], []
    for subset, mask in [("all test hexes", np.ones(len(test), bool)),
                         ("ranked only (no sparse)", (test["status"] == "unmeasured").to_numpy())]:
        sub = test[mask].reset_index(drop=True)
        s, pp, sc = slow[mask], people[mask], score[mask]
        for name, fl in flags(sub).items():
            rows.append({"subset": subset, "rule": name, **rule_metrics(fl, s, pp),
                         **boot_ci(fl, s, pp, a.n_boot, seed)})
            if name.startswith(("speed", "classifier", "combined")):
                ref = top_k(sc, int(fl.sum()))
                rng = np.random.default_rng(seed)
                diffs = []
                for _ in range(a.n_boot):
                    i = rng.integers(0, len(s), len(s))
                    diffs.append(rule_metrics(fl[i], s[i], pp[i])["precision"]
                                 - rule_metrics(ref[i], s[i], pp[i])["precision"])
                r, g = rule_metrics(fl, s, pp), rule_metrics(ref, s, pp)
                matched.append({"subset": subset, "rule": name, "flagged": r["flagged"],
                                "precision_rule": r["precision"], "precision_gap_top_k": g["precision"],
                                "diff": r["precision"] - g["precision"],
                                "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
                                "overlap_with_top_k": (fl & ref).sum() / max(fl.sum(), 1)})
    report = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    cols = ["subset", "rule", "flagged", "precision", "precision_lo", "precision_hi", "recall", "recall_lo",
            "recall_hi", "slow_caught", "people_recall", "f1"]
    print("\nRules on the test set (95% CI: bootstrap over test hexes):\n", report[cols].round(3).to_string(index=False))
    report.to_csv(proc / f"labelling_{a.year}{sfx}.csv", index=False)
    mt = pd.DataFrame(matched)
    print("\nSame number of flags taken from the top of the gap score (precision difference, paired bootstrap):\n",
          mt.round(3).to_string(index=False))
    mt.to_csv(proc / f"labelling_{a.year}_matched{sfx}.csv", index=False)

    # nationwide: what each rule would call underserved among the blind spots
    country = []
    for group, d in [("unmeasured (ranked)", pred[pred.status == "unmeasured"]),
                     ("unmeasured + sparse", blind)]:
        d = d.reset_index(drop=True)
        for name, fl in flags(d).items():
            country.append({"blind spots": group, "rule": name, "hexes": int(fl.sum()), "share": fl.mean(),
                            "people_m": d.loc[fl, "population"].sum() / 1e6})
        country.append({"blind spots": group, "rule": "expected: sum of calibrated chance",
                        "hexes": d["p_slow_cal"].sum(), "share": d["p_slow_cal"].mean(),
                        "people_m": (d["p_slow_cal"] * d["population"]).sum() / 1e6})
    ct = pd.DataFrame(country)
    print(f"\nNationwide ({cfg['ookla']['year']} blind spots) – hexes / million people each rule would flag:\n",
          ct.round(3).to_string(index=False))
    ct.to_csv(proc / f"labelling_{a.year}_country{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
