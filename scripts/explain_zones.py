"""Why is a hex's gap score high? Top SHAP reasons for the most important hexes.

Usage:  python scripts/explain_zones.py        (after train_model.py and train_classifier.py; ~3 min)
Reads:  models/lgbm_{target}_slow.txt, data/processed/features_r{res}.parquet, predictions.parquet
Writes: models/reasons_background{sfx}.json  (background sample of unmeasured hexes + their medians;
                                             the web app explains any clicked hex with it)
        data/processed/reasons.parquet      (h3 + reason1..3 / down1..2 sentences, refs, SHAP values)
Reasons compare a hex with a typical unmeasured hex (interventional TreeSHAP against a fixed random
sample of unmeasured hexes, gapmap.reasons.BlindSpotExplainer). Explains every measured-underserved
hex and the highest-priority unmeasured hexes (explain.max_hexes in config.yaml) – the zone reports
read these; the web app computes the reasons of any other clicked hex on demand (~0.1 s).
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.reasons import BlindSpotExplainer, set_years, top_reasons, typical_values

_worker: BlindSpotExplainer | None = None


def _init(model_path: str, bg_path: str) -> None:
    global _worker
    booster = lgb.Booster(model_str=Path(model_path).read_text(encoding="utf-8"))
    _worker = BlindSpotExplainer.load(booster, Path(bg_path))


def _explain(X: pd.DataFrame) -> pd.DataFrame:
    return _worker.contributions(X)


def main() -> None:
    cfg = load_config()
    set_years(cfg)
    _, res, sfx = resolution_args(cfg)
    mc, ec = cfg["model"], cfg["explain"]
    proc = cfg["paths"]["processed"]
    model_path = REPO_ROOT / "models" / f"lgbm_{mc['target']}_slow{sfx}.txt"
    booster = lgb.Booster(model_str=model_path.read_text(encoding="utf-8"))
    feats = booster.feature_name()
    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet")
    t = pd.read_parquet(proc / f"features_r{res}.parquet", columns=["h3", *feats]).set_index("h3")

    # reference group: unmeasured hexes (sparse ones are not ranked, measured ones are not blind spots)
    um = pred.loc[pred.status == "unmeasured", "h3"]
    bg = t.loc[um.sample(ec.get("background_size", 300), random_state=ec.get("background_seed", 0))]
    explainer = BlindSpotExplainer(booster, bg, typical_values(t.loc[um]))
    bg_path = REPO_ROOT / "models" / f"reasons_background{sfx}.json"
    explainer.save(bg_path)
    print(f"Background: {len(bg)} random unmeasured hexes (base value {explainer.base_value:.3f} log-odds) -> {bg_path}")

    under = pred[pred.status == "underserved"]
    unmeasured = pred[pred.status == "unmeasured"].nlargest(ec["max_hexes"], "priority")
    sel = t.loc[pd.concat([under.h3, unmeasured.h3])]
    print(f"Explaining {len(sel):,} hexes ({len(under):,} measured underserved + "
          f"{len(unmeasured):,} highest-priority unmeasured)")

    t0 = time.time()
    workers = max(1, min(ec.get("workers", 8), (os.cpu_count() or 2) - 1))
    chunks = np.array_split(np.arange(len(sel)), workers * 4)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(model_path), str(bg_path))) as pool:
        contrib = pd.concat(pool.map(_explain, [sel.iloc[c] for c in chunks]))
    print(f"SHAP: {time.time() - t0:.0f} s with {workers} processes")

    reasons = top_reasons(sel, contrib, ec["n_reasons"], typical=explainer.typical,
                          k_down=ec.get("n_down", 2)).reset_index()
    out = proc / f"reasons{sfx}.parquet"
    reasons.to_parquet(out, index=False)

    imp = contrib[feats].abs().mean().sort_values(ascending=False)
    print("\nMean |SHAP| on these hexes (log-odds):\n", imp.round(3).to_string())
    for j in (1, 2):
        top = reasons[f"reason{j}_feature"].value_counts(normalize=True).mul(100).round(1)
        print(f"\nMost frequent reason {j} (% of hexes):\n", top.head(8).to_string())
    ex = reasons.merge(pred[["h3", "status", "p_underserved", "population"]], on="h3")
    ex = ex[ex.status == "unmeasured"].head(3)
    for _, r in ex.iterrows():
        print(f"\n{r.h3}  (gap score {r.p_underserved:.2f}, {r.population:,.0f} people)")
        for j in range(1, ec["n_reasons"] + 1):
            if isinstance(r[f"reason{j}"], str):
                print(f"   {j}. {r[f'reason{j}']}  [{r[f'reason{j}_ref']}]")
        for j in range(1, ec.get("n_down", 2) + 1):
            if isinstance(r.get(f"down{j}"), str):
                print(f"   lowers: {r[f'down{j}']}  [{r[f'down{j}_ref']}]")
    print("->", out)


if __name__ == "__main__":
    main()
