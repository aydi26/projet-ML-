"""Figures for the final report. Owner: Module 4.

    python scripts/report_figures.py                      # validation figures
    python scripts/report_figures.py --final-test <date>  # adds the test figures

Reads only recorded runs, so it costs seconds and every figure is traceable to
the run id that produced it. Nothing here refits a model, and nothing here
reads the test block unless `scripts/run_final_test.py --confirm` has already
written its result file.

House style is one place, `_style()`, so the figures are a set rather than a
collection of whatever each call passed: no second y-axis ever (two measures of
different scale get two panels sharing the x-axis), gridlines behind the data
on the value axis only, direct labels where there is one series and a legend
where there are two or more.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RESULTS  # noqa: E402
from src.utils.plotting import save_figure  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# Which model carries each version, and the date of its recorded runs.
VERSIONS = [
    ("baseline", "week2", None),
    ("v0_1", "logreg", "20261126"),
    ("v0_2", "lightgbm", "20261126"),
    ("v0_3", "stacking", "20261126"),
    ("v0_4", "ft_transformer", "20261127"),
]
LABEL = {
    "baseline": "Baseline\nweek 2",
    "v0_1": "v0.1\nlogreg",
    "v0_2": "v0.2\nLightGBM",
    "v0_3": "v0.3\nstacking",
    "v0_4": "v0.4\nFT-Transformer",
    "lc_grade": "Lending Club\ngrade",
    "lc_int_rate": "Lending Club\ninterest rate",
}


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
        "legend.fontsize": 8.5, "lines.linewidth": 2.0,
    })


def _summary(version: str, feature_set: str, date: str) -> pd.DataFrame:
    path = RESULTS / f"{version}__summary-{feature_set}__{date}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing; run that version first.")
    return pd.read_csv(path)


def collect_validation(feature_set: str) -> pd.DataFrame:
    """One row per version: the mean validation AP of the model that carries it."""
    rows = []
    week2 = json.loads((RESULTS / "week2_baseline.json").read_text(encoding="utf-8"))
    rows.append({
        "version": "baseline", "model": "logreg",
        "ap": week2["baseline_logreg"]["pr_auc"],
        "low": week2["baseline_logreg"]["pr_auc_ci"][0],
        "high": week2["baseline_logreg"]["pr_auc_ci"][1],
        "chance": week2["baseline_logreg"]["pr_auc_chance"],
    })
    for name, key in (("lc_grade", "lc_grade"), ("lc_int_rate", "lc_int_rate")):
        rows.append({"version": name, "model": "reference",
                     "ap": week2[key]["pr_auc"], "low": np.nan, "high": np.nan,
                     "chance": week2[key]["pr_auc_chance"]})
    for version, _, date in VERSIONS[1:]:
        try:
            summary = _summary(version, feature_set, date)
        except FileNotFoundError as exc:
            # Loudly, not silently: a figure missing a version must say so,
            # otherwise it reads as "that version was not worth plotting".
            print(f"  SKIPPING {version}: {exc}")
            continue
        best = summary.loc[summary["valid_ap_mean"].idxmax()]
        rows.append({
            "version": version, "model": best["model"],
            "ap": best["valid_ap_mean"], "low": best["valid_ap_min"],
            "high": best["valid_ap_max"], "chance": rows[0]["chance"],
        })
    return pd.DataFrame(rows)


def figure_model_comparison(table: pd.DataFrame, feature_set: str) -> Path:
    """Every version against the two references and the chance floor."""
    _style()
    order = ["baseline", "v0_1", "v0_2", "v0_3", "v0_4", "lc_grade", "lc_int_rate"]
    table = table.set_index("version").reindex([v for v in order if v in set(table["version"])])
    colours = [ORANGE if v.startswith("lc_") else BLUE for v in table.index]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(table))
    ax.bar(x, table["ap"], color=colours, width=0.68, linewidth=0)
    spread = table[["low", "high"]].notna().all(axis=1)
    if spread.any():
        ax.errorbar(
            x[spread.to_numpy()], table.loc[spread, "ap"],
            yerr=[(table.loc[spread, "ap"] - table.loc[spread, "low"]).clip(lower=0),
                  (table.loc[spread, "high"] - table.loc[spread, "ap"]).clip(lower=0)],
            fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3,
        )
    chance = float(table["chance"].iloc[0])
    ax.axhline(chance, color=BASE, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"chance {chance:.3f}", (-0.52, chance), xytext=(0, 5),
                textcoords="offset points", ha="left", color=MUTED, fontsize=8)
    for i, value in enumerate(table["ap"]):
        ax.annotate(f"{value:.4f}", (i, value), xytext=(0, 4), textcoords="offset points",
                    ha="center", color=INK2, fontsize=8.5)

    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(v, v) for v in table.index], fontsize=8.5)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylabel("average precision (validation)")
    ax.set_ylim(0, float(table["ap"].max()) * 1.22)
    ax.set_title(f"Every version against the lender's own assessment — {feature_set} features")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    return save_figure(fig, f"w4_fig01_model_comparison_{feature_set}", dpi=200)


def figure_slices(predictions: dict[str, np.ndarray], frame: pd.DataFrame, feature_set: str) -> Path:
    """Where each model wins and loses: by vintage month and by lender grade."""
    from src.evaluation.diagnostics import slice_performance

    _style()
    y = frame["target"].to_numpy()
    fig, (ax_month, ax_grade) = plt.subplots(2, 1, figsize=(7.2, 5.0),
                                             gridspec_kw={"hspace": 0.42})
    months = frame["issue_d"].dt.to_period("M").astype(str)
    grades = frame["grade"].astype(str)

    for (name, p), colour in zip(predictions.items(), (BLUE, ORANGE, AQUA, MUTED)):
        by_month = slice_performance(y, p, months, min_size=200)
        ax_month.plot(by_month["slice"], by_month["pr_auc"], "o-", color=colour,
                      ms=4, label=LABEL.get(name, name).replace("\n", " "))
        by_grade = slice_performance(y, p, grades, min_size=200)
        ax_grade.plot(by_grade["slice"], by_grade["pr_auc"], "o-", color=colour, ms=4)

    ax_month.set_title("Average precision by origination month")
    ax_month.set_ylabel("average precision")
    ax_month.legend(ncol=len(predictions), loc="upper left", bbox_to_anchor=(0, 1.32))
    ax_grade.set_title("Average precision within each Lending Club grade")
    ax_grade.set_ylabel("average precision")
    ax_grade.set_xlabel("grade assigned at origination")
    for ax in (ax_month, ax_grade):
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    return save_figure(fig, f"w4_fig03_slices_{feature_set}", dpi=200)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feature-sets", nargs="+", default=["extended"])
    ap.add_argument("--slices", action="store_true",
                    help="also draw the per-month and per-grade panels (loads the cohort)")
    args = ap.parse_args()

    written = []
    for feature_set in args.feature_sets:
        table = collect_validation(feature_set)
        print(f"\n=== {feature_set}\n{table.round(4).to_string(index=False)}")
        written.append(figure_model_comparison(table, feature_set))

        if args.slices:
            from src.automl.experiment import load_experiment_data
            from src.utils.io import load_predictions

            data = load_experiment_data()
            valid = data["valid"]
            predictions = {}
            for version, model, date in VERSIONS[1:]:
                rid = f"{version}__{model}-{feature_set}__seed42__{date}"
                try:
                    predictions[version] = load_predictions(rid)
                except FileNotFoundError:
                    print(f"  (skipping {version}: {rid} not recorded yet)")
            if predictions:
                written.append(figure_slices(predictions, valid, feature_set))

    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
