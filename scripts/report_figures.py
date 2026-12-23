"""Figures for the final report: ROC and precision-recall curves of the forward test.

Usage:  python scripts/report_figures.py [--year 2026] [--res 8] [--dpi 300]
Needs:  data/processed/predictions.parquet, data/processed/features_r{res}.parquet,
        data/interim/ookla_fixed_{year}_r{res}.parquet and
        data/processed/validation_forward_{year}.csv (validate_forward.py)
Writes: docs/img/report/roc_forward_{year}.png, docs/img/report/pr_forward_{year}.png
        (nothing under data/ or models/)

Same test set as validate_forward.py: blind spots of the training year (unmeasured or sparse)
with >= min_tests fixed tests in the later year; positive = later-year mean below 10 Mb/s.
The areas are computed again from the plotted scores and must equal the saved
validation_forward_{year}.csv; if they do not (e.g. the model was retrained but the validation
was not re-run), the script stops and draws nothing.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from gapmap.config import REPO_ROOT, load_config, resolution_args

OUT = REPO_ROOT / "docs" / "img" / "report"

# row in validation_forward_{year}.csv -> (label, colour). Violet = the app's accent; the three
# colours pass the dataviz palette validator on white (all pairs, worst CVD ΔE 11.1).
CURVES = {
    "model risk score P(slow)": ("Gap score (model)", "#8044cb"),
    "baseline: fewer people (−population)": ("Fewest people first (baseline)", "#f47230"),
    "baseline: distance to city": ("Farthest from a city first (baseline)", "#00a888"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e3"


def forward_test_set(cfg: dict, year: int, res: int, sfx: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Labels (1 = slow in `year`) and the score of each curve, selected as in validate_forward.py."""
    proc, inter = cfg["paths"]["processed"], cfg["paths"]["interim"]
    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet", columns=["h3", "status", "population", "p_underserved"])
    city = pd.read_parquet(proc / f"features_r{res}.parquet", columns=["h3", "dist_city_km"])
    later = pd.read_parquet(inter / f"ookla_fixed_{year}_r{res}.parquet", columns=["h3", "tests", "download_kbps"])
    later = later[later["tests"] >= cfg["labels"]["min_tests"]]
    d = pred[pred["status"].isin(["unmeasured", "sparse"])].merge(later, on="h3").merge(city, on="h3", how="left")
    y = (d["download_kbps"] < cfg["labels"]["underserved_kbps"]).to_numpy(int)
    return y, {"model risk score P(slow)": d["p_underserved"].to_numpy(),
               "baseline: fewer people (−population)": -d["population"].to_numpy(),
               "baseline: distance to city": d["dist_city_km"].to_numpy()}


def check_against_saved(y: np.ndarray, scores: dict[str, np.ndarray], saved: pd.DataFrame) -> pd.DataFrame:
    """ROC-AUC / PR-AUC (average precision) per curve; stops if they differ from the saved validation."""
    now = pd.DataFrame({k: {"n": len(y), "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
                        for k, s in scores.items()}).T
    old = saved.loc[now.index, now.columns]
    if not np.allclose(now, old, rtol=0, atol=1e-9):
        raise SystemExit(f"Areas differ from the saved validation; run validate_forward.py first.\n"
                         f"now:\n{now}\nsaved:\n{old}")
    return now


def pr_steps(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recall and precision for drawstyle "steps-post"; the area under the steps is the average
    precision. Only thresholds that find at least one slow hexagon count: scikit-learn's extra
    point (recall 0, precision 1) and the ones before the first hit are not measurements."""
    precision, recall, _ = precision_recall_curve(y, score)      # recall falls from 1 to 0
    found = recall > 0
    return np.append(recall[found], 0.0), np.append(precision[found], precision[found][-1])


def axes(title: str, subtitle: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(5.6, 6.145))
    fig.subplots_adjust(left=0.12, right=0.965, top=0.865, bottom=0.095)
    fig.text(0.12, 0.955, title, fontsize=13, fontweight="bold", color=INK)
    fig.text(0.12, 0.895, subtitle, fontsize=8.8, color=INK2, linespacing=1.35)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=xlabel, ylabel=ylabel, aspect="equal")
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, labelcolor=INK2)
    ax.xaxis.label.set(color=INK, size=9.5)
    ax.yaxis.label.set(color=INK, size=9.5)
    for side, spine in ax.spines.items():
        spine.set(visible=side in ("left", "bottom"), color="#c9c9c5", linewidth=0.8)
    return fig, ax


def finish(fig, ax, path, legend_title: str, loc: str, dpi: int) -> None:
    leg = ax.legend(loc=loc, title=legend_title, alignment="left", fontsize=9, labelcolor=INK,
                    frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, handlelength=1.8, borderaxespad=0.6)
    leg.get_title().set(fontsize=9, color=INK2)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Wrote {path.relative_to(REPO_ROOT).as_posix()}")


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--year",), {"type": int, "default": 2026}),
                                              (("--dpi",), {"type": int, "default": 300})])
    y, scores = forward_test_set(cfg, a.year, res, sfx)
    saved = pd.read_csv(cfg["paths"]["processed"] / f"validation_forward_{a.year}{sfx}.csv", index_col=0)
    areas = check_against_saved(y, scores, saved)
    print(areas.rename(index={k: label for k, (label, _) in CURVES.items()}).round(3).to_string())
    print(f"{len(y):,} hexes, {y.sum():,} slow ({y.mean():.1%}); areas equal validation_forward_{a.year}{sfx}.csv")

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    OUT.mkdir(parents=True, exist_ok=True)
    mbps = cfg["labels"]["underserved_kbps"] / 1000
    subtitle = (f"Model trained on {cfg['ookla']['year']}, tested on {len(y):,} hexagons without enough tests then and\n"
                f"measured in {a.year}; {y.sum():,} of them ({y.mean():.1%}) are below {mbps:g} Mb/s")

    fig, ax = axes(f"Forward test {a.year}: ROC curve", subtitle,
                   "False positive rate (fast hexagons flagged)", "True positive rate (slow hexagons found)")
    for i, (key, (label, colour)) in enumerate(CURVES.items()):
        fpr, tpr, _ = roc_curve(y, scores[key])
        ax.plot(fpr, tpr, color=colour, linewidth=1.5, solid_joinstyle="round", zorder=5 - i,
                label=f"{label}: {areas.loc[key, 'roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1.1, dashes=(5, 3.3), label="Random: 0.500", zorder=2)
    finish(fig, ax, OUT / f"roc_forward_{a.year}{sfx}.png", "ROC-AUC", "lower right", a.dpi)

    fig, ax = axes(f"Forward test {a.year}: precision-recall curve", subtitle,
                   "Recall (slow hexagons found)", "Precision (flagged hexagons that are really slow)")
    for i, (key, (label, colour)) in enumerate(CURVES.items()):
        ax.plot(*pr_steps(y, scores[key]), color=colour, linewidth=1.5, solid_joinstyle="round", zorder=5 - i,
                drawstyle="steps-post", label=f"{label}: {areas.loc[key, 'pr_auc']:.3f}")
    ax.axhline(y.mean(), color=INK2, linewidth=1.1, dashes=(5, 3.3), zorder=2,
               label=f"Random (share slow): {y.mean():.3f}")
    finish(fig, ax, OUT / f"pr_forward_{a.year}{sfx}.png", "PR-AUC (average precision)", "upper right", a.dpi)


if __name__ == "__main__":
    main()
