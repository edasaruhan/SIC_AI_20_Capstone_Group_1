"""Four questions the forward test left open. Nothing is trained for the app and no output of the
pipeline is changed; the answers go into one Markdown file.

Usage:  python scripts/validate_robustness.py [--year 2026] [--n-boot 1000] [--zones 50 200]
Needs:  everything validate_forward.py needs, plus the quarterly Ookla files (add_year_signals) and
        data/interim/landuse_r{res}.parquet (optional, as in select_sites.py)
Writes: data/processed/robustness_{year}{sfx}.md

1. Is the model better than looking at the neighbours? The speed of nearby measured hexes is the most
   frequent reason in the app, so "sort by the neighbours' speed" is the rule to beat. It is compared
   as a plain rule and as a LightGBM model that sees only the neighbour features.
2. How good is the gap score where nobody has ever tested (no own and no earlier tests)?
3. How wide are the confidence intervals when nearby hexes are not treated as independent?
   Rows = the intervals reported so far; blocks = whole res-4 cells are resampled (model.resampler).
4. Are the expansion zones better than simply taking the places with the most unmeasured people, and
   how close is the greedy selection to the best possible one?

Test hexes, labels and the production predictions are those of validate_forward.py. The comparison
models are trained with the backtest harness (src/gapmap/backtest.py): same rows, labels and weights.
Every speed estimate gets its own calibration line learned on 2024 -> 2025, also the simple rules, so
none of them loses only because speeds rise every year.
"""
import time

import h3
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

from gapmap.backtest import fit_lgbm_params, make_split, predict
from gapmap.config import load_config, resolution_args
from gapmap.forward import apply_calibration, fit_calibration
from gapmap.landuse import residential_factor
from gapmap.model import resampler, spatial_groups
from gapmap.siting import coverage_upper_bound, greedy_max_coverage, hex_demand

GAPMAP = "**GapMap**"


def neighbour_speed(t: pd.DataFrame, rings, level: float) -> np.ndarray:
    """log1p speed of the measured hexes nearby: the closest ring that has some, else the national level."""
    out = pd.Series(np.nan, index=t.index)
    for k in sorted(rings):
        out = out.fillna(t[f"nb{k}_log_kbps"])
    return out.fillna(level).to_numpy(float)


def own_else_neighbours(t: pd.DataFrame, rings, level: float) -> np.ndarray:
    """The hex's own 1-4 tests if it has some, else the neighbours' speed."""
    own = t["own_log_kbps"].to_numpy(float)
    return np.where(np.isfinite(own), own, neighbour_speed(t, rings, level))


def intervals(y, preds: dict, metric, reference: str, groups, n_boot: int, seed: int) -> pd.DataFrame:
    """metric of every prediction and its difference to `reference`, each with a 95% interval from
    the same resamples of whole groups (groups = None: rows)."""
    draw = resampler(len(y), groups, seed)
    vals = {k: [] for k in preds}
    while len(vals[reference]) < n_boot:
        i = draw()
        if len(np.unique(y[i])) < 2:
            continue
        for k, p in preds.items():
            vals[k].append(metric(y[i], p[i]))
    ref, rows = np.array(vals[reference]), {}
    for k, v in vals.items():
        v, d = np.array(v), np.array(v) - ref
        rows[k] = {"value": metric(y, preds[k]), "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5),
                   "diff": metric(y, preds[k]) - metric(y, preds[reference]),
                   "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5)}
    return pd.DataFrame(rows).T


def fmt(r, a="value", lo="lo", hi="hi", sign=False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(r[a])} [{f.format(r[lo])}, {f.format(r[hi])}]"


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in [head, ["---"] * len(head), *rows]) + "\n"


def zone_rows(strategies: dict, demand: pd.Series, people: pd.Series, test: pd.DataFrame, n: int, k: int, parent_res: int):
    """What the n zones of each strategy cover, and what was measured inside them a year later."""
    test = test.assign(cell=[h3.cell_to_parent(c, parent_res) for c in test["h3"]])
    rows, chosen = [], {}
    for name, weight in strategies.items():
        sites = greedy_max_coverage(weight, n, k)["h3"]
        cells = set().union(*(h3.grid_disk(c, k) for c in sites))
        chosen[name] = cells
        inside = test[test["cell"].isin(cells)]
        slow = inside["slow_later"] == 1
        rows.append([name, f"{100 * demand[demand.index.isin(cells)].sum() / demand.sum():.1f}%",
                     f"{people[people.index.isin(cells)].sum() / 1e6:.2f} M", f"{len(inside):,}", f"{slow.sum():,}",
                     f"{100 * slow.mean():.1f}%" if len(inside) else "-", f"{inside.loc[slow, 'population'].sum():,.0f}"])
    return rows, chosen


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--year",), {"type": int, "default": 2026}),
                                              (("--n-boot",), {"type": int, "default": 1000}),
                                              (("--zones",), {"type": int, "nargs": "+", "default": [50, 200]})])
    proc, inter = cfg["paths"]["processed"], cfg["paths"]["interim"]
    m, thr, seed = cfg["labels"]["min_tests"], cfg["labels"]["underserved_kbps"], cfg["model"]["random_state"]
    year, rings = cfg["ookla"]["year"], cfg["signals"]["neighbour_rings"]
    back = cfg["signals"]["calibration_backtest_year"]
    if a.year != year + 1:
        raise SystemExit(f"--year must be the year after the training year ({year + 1})")
    say = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)

    # ---- test hexes with the production predictions, exactly as in validate_forward.py
    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet")
    table_all = pd.read_parquet(proc / f"features_r{res}.parquet")
    annual = lambda y: pd.read_parquet(inter / f"ookla_fixed_{y}_r{res}.parquet", columns=["h3", "download_kbps", "tests"])
    say("building the 2 splits (same rows as the backtest harness)")
    bt = make_split(table_all, inter, res, back, annual(back + 1), cfg)
    fw = make_split(table_all, inter, res, year, annual(a.year), cfg)
    keep = ["h3", "status", "risk_band", "p_underserved", "pred_download_kbps"]
    blind = pred["status"].isin(["unmeasured", "sparse"])
    t = fw.test.drop(columns=["status"], errors="ignore").merge(pred.loc[blind, keep], on="h3", how="inner")
    n_valid = (pred[blind].merge(annual(a.year), on="h3")["tests"] >= m).sum()
    if not len(t) == len(fw.test) == n_valid:
        raise SystemExit(f"Different test sets ({len(t)}, {len(fw.test)}, {n_valid}): re-run the pipeline first")
    fw.test = t
    t["slow_later"] = (t["later_kbps"] < thr).astype(int)
    slow, y = t["slow_later"].to_numpy(), np.log1p(t["later_kbps"].to_numpy(float))
    blocks = spatial_groups(t["h3"], cfg["grid"]["cv_block_resolution"])
    say(f"{len(t):,} test hexes, {slow.sum():,} slow, {len(set(blocks)):,} spatial blocks")

    # ---- comparison models
    params, nb_feats = fit_lgbm_params(cfg), [f for f in cfg["model"]["features"] if f.startswith("nb")]
    say("training the comparison models (LightGBM, 2 years x 2 feature sets)")
    p_bt = {"nb": predict(bt, nb_feats, params, thr), "lgb": predict(bt, cfg["model"]["features"], params, thr)}
    p_fw = {"nb": predict(fw, nb_feats, params, thr), "lgb": predict(fw, cfg["model"]["features"], params, thr)}

    rule_nb, rule_own = "Rule: neighbours' speed", "Rule: own 1–4 tests, else neighbours' speed"
    model_nb = "LightGBM with the neighbour features only"
    score = {GAPMAP: t["p_underserved"].to_numpy(float), model_nb: p_fw["nb"]["p_slow"],
             rule_own: -own_else_neighbours(t, rings, fw.level), rule_nb: -neighbour_speed(t, rings, fw.level),
             "Rule: few people": -t["population"].to_numpy(float),
             "Rule: far from a city": t["dist_city_km"].to_numpy(float)}

    y_bt = np.log1p(bt.test["later_kbps"].to_numpy(float))
    def calibrated(raw_bt, raw_fw):
        return apply_calibration(raw_fw, fw.level, fit_calibration(raw_bt, y_bt, bt.level))
    speed = {GAPMAP: np.log1p(t["pred_download_kbps"].to_numpy(float)),
             "LightGBM only (before the stack)": calibrated(p_bt["lgb"]["reg_raw"], p_fw["lgb"]["reg_raw"]),
             model_nb: calibrated(p_bt["nb"]["reg_raw"], p_fw["nb"]["reg_raw"]),
             rule_own: calibrated(own_else_neighbours(bt.test, rings, bt.level), own_else_neighbours(t, rings, fw.level)),
             rule_nb: calibrated(neighbour_speed(bt.test, rings, bt.level), neighbour_speed(t, rings, fw.level))}

    say("bootstrap")
    boot = lambda yy, p, metric, g: intervals(yy, p, metric, GAPMAP, g, a.n_boot, seed)
    roc, pr = boot(slow, score, roc_auc_score, blocks), boot(slow, score, average_precision_score, blocks)
    r2 = boot(y, speed, r2_score, blocks)
    roc_rows, pr_rows, r2_rows = (boot(slow, {k: score[k] for k in (GAPMAP, rule_nb)}, roc_auc_score, None),
                                  boot(slow, {k: score[k] for k in (GAPMAP, rule_nb)}, average_precision_score, None),
                                  boot(y, {k: speed[k] for k in (GAPMAP, "LightGBM only (before the stack)")}, r2_score, None))

    out = [f"# Robustness of the {a.year} forward test\n",
           f"Written by `scripts/validate_robustness.py`. Test set: {len(t):,} hexagons with fewer than {m} fixed tests "
           f"in {year} and at least {m} in {a.year}; {slow.sum():,} of them ({100 * slow.mean():.1f}%) below {thr / 1000:g} Mb/s. "
           f"Brackets: 95% interval from {a.n_boot:,} resamples of {len(set(blocks)):,} spatial blocks (H3 resolution "
           f"{cfg['grid']['cv_block_resolution']}). \"Difference\" = the row minus GapMap on the same resamples; an interval "
           "entirely below 0 means GapMap is better.\n",
           "## 1. Is the model better than looking at the neighbours?\n",
           "Finding slow hexagons (gap score):\n",
           table(["Ranking by", "ROC-AUC", "Difference", "PR-AUC", "Difference"],
                 [[k, fmt(roc.loc[k]), "–" if k == GAPMAP else fmt(roc.loc[k], "diff", "diff_lo", "diff_hi", True),
                   fmt(pr.loc[k]), "–" if k == GAPMAP else fmt(pr.loc[k], "diff", "diff_lo", "diff_hi", True)] for k in score]),
           f"Random ranking: ROC-AUC 0.500, PR-AUC {slow.mean():.3f}.\n",
           "Estimating the speed (R² of log speed; every row calibrated on the year before):\n",
           table(["Estimate", "R²", "Difference"],
                 [[k, fmt(r2.loc[k]), "–" if k == GAPMAP else fmt(r2.loc[k], "diff", "diff_lo", "diff_hi", True)] for k in speed])]

    # ---- 2. by what is known about the hex
    has = ((t["own_tests"].fillna(0) > 0) | (t["prior_tests"].fillna(0) > 0)).to_numpy()
    near = np.isfinite(t[[f"nb{k}_log_kbps" for k in rings]].to_numpy(float)).any(axis=1)
    f = table_all.set_index("h3").loc[pred.loc[blind, "h3"]]
    f_has = ((f["own_tests"].fillna(0) > 0) | (f["prior_tests"].fillna(0) > 0)).to_numpy()
    f_near = np.isfinite(f[[f"nb{k}_log_kbps" for k in rings]].to_numpy(float)).any(axis=1)
    f_people = f["population"].to_numpy(float)
    subsets = [("All blind spots", np.ones(len(t), bool), np.ones(len(f), bool)),
               ("With own or earlier tests", has, f_has), ("**Never tested**", ~has, ~f_has),
               ("Never tested, measured hexagons nearby", ~has & near, ~f_has & f_near),
               ("Never tested, nothing measured nearby", ~has & ~near, ~f_has & ~f_near)]
    rows = []
    for name, mask, nation in subsets:
        share = f"{100 * f_people[nation].sum() / f_people.sum():.0f}%"
        n, pos = int(mask.sum()), int(slow[mask].sum())
        if min(pos, n - pos) < 20:
            rows.append([name, share, f"{n:,}", f"{pos:,}", "too few", "too few", "–"])
            continue
        sub = {k: score[k][mask] for k in (GAPMAP, rule_nb)}
        b, q = (intervals(slow[mask], sub, fn, GAPMAP, blocks[mask], a.n_boot, seed)
                for fn in (roc_auc_score, average_precision_score))
        rows.append([name, share, f"{n:,}", f"{pos:,} ({100 * pos / n:.1f}%)", fmt(b.loc[GAPMAP]), f"{b.loc[rule_nb, 'value']:.3f}",
                     f"{q.loc[GAPMAP, 'value']:.3f} ({pos / n:.3f})"])
    out += ["## 2. How good is the gap score where nobody has ever tested?\n",
            table(["Hexagons", "Share of the people in all blind spots", "Test hexagons", "Slow", "ROC-AUC, GapMap",
                   "ROC-AUC, neighbours' speed", "PR-AUC, GapMap (random)"], rows),
            f"\"Nearby\" = within {max(rings)} rings (about 4 km). Blind spots include the sparse hexagons.\n"]

    # ---- 3. rows vs blocks
    lgb_name = "LightGBM only (before the stack)"
    gain = lambda b: f"{-b.loc[lgb_name, 'diff']:+.3f} [{-b.loc[lgb_name, 'diff_hi']:+.3f}, {-b.loc[lgb_name, 'diff_lo']:+.3f}]"
    lead = lambda b: f"{-b.loc[rule_nb, 'diff']:+.3f} [{-b.loc[rule_nb, 'diff_hi']:+.3f}, {-b.loc[rule_nb, 'diff_lo']:+.3f}]"
    out += ["## 3. Confidence intervals with and without spatial blocks\n",
            table(["Number", "Hexagons independent (as reported so far)", "Spatial blocks"],
                  [["Gap score, ROC-AUC", fmt(roc_rows.loc[GAPMAP]), fmt(roc.loc[GAPMAP])],
                   ["Gap score, PR-AUC", fmt(pr_rows.loc[GAPMAP]), fmt(pr.loc[GAPMAP])],
                   ["Gap score minus neighbours' speed, ROC-AUC", lead(roc_rows), lead(roc)],
                   ["Speed stack, R²", fmt(r2_rows.loc[GAPMAP]), fmt(r2.loc[GAPMAP])],
                   ["Speed stack minus LightGBM only, R²", gain(r2_rows), gain(r2)]])]

    # ---- 4. expansion zones
    say("expansion zones")
    lu = inter / f"landuse_r{res}.parquet"
    factor = residential_factor(pred["h3"], pd.read_parquet(lu, columns=["h3", "share_special"]) if lu.exists() else None)
    sres, k = cfg["grid"]["siting_resolution"], cfg["siting"]["coverage_k"]
    parent = np.array([h3.cell_to_parent(c, sres) for c in pred["h3"]])
    demand = pd.Series(hex_demand(pred, factor)).groupby(parent).sum()
    people = pd.Series(np.where(pred["status"] == "unmeasured", pred["population"] * factor, 0.0)).groupby(parent).sum()
    strategies = {"**GapMap zones** (gap-weighted people)": demand, "Most unmeasured people (no model)": people}
    out.append("## 4. Are the expansion zones better than a simple choice?\n")
    for n in a.zones:
        rows, chosen = zone_rows(strategies, demand, people, t, n, k, sres)
        g, s = chosen.values()
        best = greedy_max_coverage(demand, n, k)["cumulative"].iloc[-1] / coverage_upper_bound(demand, n, k)
        out += [f"{n} zones:\n",
                table(["Zones chosen by", "Gap-weighted people covered", "Unmeasured people covered", f"Hexagons measured in {a.year}",
                       "Slow", "Share slow", "People in the slow ones"], rows),
                f"The greedy selection reaches at least {100 * best:.1f}% of the best possible coverage; "
                f"{100 * len(g & s) / len(g):.0f}% of the area of the GapMap zones is also in the simple choice.\n"]
    out.append(f"All blind spots measured in {a.year}: {100 * slow.mean():.1f}% slow. \"Gap-weighted people\" is what the GapMap "
               "zones optimise, so they win that column by construction; the measured columns are the real test.\n")

    path = proc / f"robustness_{a.year}{sfx}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    say("done")
    print("\n" + "\n".join(out))
    print("->", path)


if __name__ == "__main__":
    main()
