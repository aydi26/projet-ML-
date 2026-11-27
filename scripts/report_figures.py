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
    """Every version against the two references and the chance floor.

    A dot plot, not bars, and the choice is forced by the data. The versions sit
    between 0.21 and 0.26, so on the zero-based axis a bar chart requires they
    are visually indistinguishable -- and the 0.01 between them is the entire
    question. Truncating a bar axis would make the differences visible by
    overstating them, which is the one thing a bar chart may never do, because a
    bar encodes its value as a *length* from zero. A dot encodes position only,
    so a zoomed axis is honest for it. The chance floor moves to the subtitle
    rather than being drawn, since including it would re-flatten the scale.
    """
    _style()
    order = ["baseline", "v0_1", "v0_2", "v0_3", "v0_4"]
    present = set(table["version"])
    indexed = table.set_index("version")
    models = indexed.reindex([v for v in order if v in present])
    chance = float(indexed["chance"].iloc[0])

    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    y = np.arange(len(models))[::-1]  # first version at the top

    # The lender's two assessments are the bar to clear, so they are the
    # reference lines the models are read against, not two more dots.
    # Labelled horizontally above the top row: rotated labels sat on the dots,
    # and int_rate at 0.2517 runs straight through v0.1 and v0.4 at 0.2512.
    short = {"lc_grade": "grade", "lc_int_rate": "interest rate"}
    for name, style in (("lc_grade", (0, (5, 3))), ("lc_int_rate", (0, (1.5, 2)))):
        if name not in present:
            continue
        value = float(indexed.loc[name, "ap"])
        ax.axvline(value, color=ORANGE, lw=1.3, ls=style, zorder=1)
        ax.annotate(f"Lending Club {short[name]}\n{value:.4f}",
                    (value, len(models) - 0.42), ha="center", va="bottom",
                    color=ORANGE, fontsize=8, linespacing=1.3,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.4))

    spread = models[["low", "high"]].notna().all(axis=1).to_numpy()
    ax.errorbar(models["ap"][spread], y[spread],
                xerr=[(models["ap"] - models["low"]).clip(lower=0)[spread],
                      (models["high"] - models["ap"]).clip(lower=0)[spread]],
                fmt="none", ecolor=BASE, elinewidth=1.4, capsize=3, zorder=2)
    ax.scatter(models["ap"], y, s=74, color=BLUE, zorder=3,
               edgecolor=SURFACE, linewidth=2)
    for value, row in zip(models["ap"], y):
        ax.annotate(f"{value:.4f}", (value, row), xytext=(0, 11),
                    textcoords="offset points", ha="center", color=INK2, fontsize=8.5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.4))

    ax.set_yticks(y)
    ax.set_yticklabels([LABEL.get(v, v).replace("\n", " ") for v in models.index], fontsize=9)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_ylim(-0.7, len(models) + 0.35)
    ax.set_xlabel("average precision (validation)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"Every version against the lender's own assessment — {feature_set} features",
                 pad=30)
    ax.text(0, 1.015, f"whiskers span the three seeds · chance level {chance:.4f} is below the axis",
            transform=ax.transAxes, ha="left", va="bottom", color=MUTED, fontsize=8.2)
    return save_figure(fig, f"w4_fig01_model_comparison_{feature_set}", dpi=200)


def figure_slices(predictions: dict[str, np.ndarray], frame: pd.DataFrame, feature_set: str) -> Path:
    """Where each model wins and loses: by vintage month and by lender grade.

    Plotted as **lift over each slice's own chance level**, not as raw average
    precision, because the slices have wildly different prevalence and raw AP is
    therefore not comparable between them. Grade A defaults at 5.8 % and grade F
    at 41.6 %, so raw AP climbs from 0.098 to 0.506 across the grades and the
    panel appears to say the models do far better on bad grades. In lift the
    ordering inverts: 1.70x on grade A against 1.17x on grade E. The models are
    at their *best* on the safest borrowers. This is the same prevalence trap
    that made LightGBM look like it improved out of time (`docs/10` L1.2), in a
    second place.

    Slices the diagnostic marks unreliable are drawn hollow and annotated rather
    than hidden: grade G is 95 loans and 33 defaults, and its apparent peak is
    noise that a line through it would present as a finding.
    """
    from src.evaluation.diagnostics import slice_performance

    _style()
    y = frame["target"].to_numpy()
    fig, (ax_month, ax_grade) = plt.subplots(2, 1, figsize=(7.2, 5.4),
                                             gridspec_kw={"hspace": 0.52})
    months = frame["issue_d"].dt.to_period("M").astype(str)
    grades = frame["grade"].astype(str)

    unreliable: dict[str, int] = {}
    for (name, p), colour in zip(predictions.items(), (BLUE, ORANGE, AQUA, MUTED)):
        for ax, keys, label in ((ax_month, months, True), (ax_grade, grades, False)):
            sliced = slice_performance(y, p, keys, min_size=200)
            lift = sliced["pr_auc"] / sliced["pr_auc_chance"]
            ax.plot(sliced["slice"], lift, "-", color=colour, lw=1.8,
                    label=LABEL.get(name, name).replace("\n", " ") if label else None)
            solid = sliced["reliable"].to_numpy(dtype=bool)
            ax.plot(sliced["slice"][solid], lift[solid], "o", color=colour, ms=4.5)
            ax.plot(sliced["slice"][~solid], lift[~solid], "o", ms=5.5,
                    markerfacecolor=SURFACE, markeredgecolor=colour, markeredgewidth=1.4)
            for key, n_pos, ok in zip(sliced["slice"], sliced["n_positive"], solid):
                if not ok:
                    unreliable[str(key)] = int(n_pos)

    for ax in (ax_month, ax_grade):
        ax.axhline(1.0, color=BASE, lw=1, ls=(0, (4, 3)))
        ax.set_ylabel("lift over the slice's\nown chance level")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)

    ax_month.set_title("Ranking power by origination month")
    ax_month.legend(ncol=len(predictions), loc="upper left", bbox_to_anchor=(0, 1.34))
    ax_grade.set_title("Ranking power within each Lending Club grade")
    ax_grade.set_xlabel("grade assigned at origination")
    if unreliable:
        note = "hollow = below the reliability floor: " + ", ".join(
            f"{k} ({v} defaults)" for k, v in sorted(unreliable.items()))
        ax_grade.annotate(note, (0, -0.42), xycoords="axes fraction",
                          color=MUTED, fontsize=8)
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
