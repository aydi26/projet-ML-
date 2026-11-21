"""Figure helpers. Owner: Module 4.

Every figure referenced by the report is produced here or in notebook 4.2 and
saved to report/figures/ at publication resolution.

Slide 19 of the guidelines lists what to audit on a plot: axis labels, scale,
units, normalisation. A figure without units is not finished.
"""

from __future__ import annotations

from pathlib import Path


def save_figure(fig, name: str, *, dpi: int = 150) -> Path:
    """Save to report/figures/<name>.png, creating the folder if needed."""
    raise NotImplementedError("TODO(M4)")


def plot_missingness(df, *, top: int = 30):
    """Horizontal bar chart of the most-missing columns. Doc 02 section 2.1.

    Only columns with at least one missing value are shown. Descriptive only:
    nothing is fitted, so this is safe to run on the full cohort.
    """
    import matplotlib.pyplot as plt

    pct = df.isna().mean().mul(100)
    pct = pct[pct > 0].sort_values(ascending=False).head(top).sort_values()
    fig, ax = plt.subplots(figsize=(10, max(3, 0.25 * len(pct) + 1)))
    ax.barh(pct.index.astype(str), pct.values, color="#4c78a8")
    ax.set_xlabel("Missing values (% of rows)")
    ax.set_xlim(0, 100)
    ax.set_title(f"Top {len(pct)} columns by missingness (n = {len(df):,} rows)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_class_balance(y):
    """Class distribution, annotated with the majority-class accuracy."""
    import matplotlib.pyplot as plt
    import pandas as pd

    counts = pd.Series(y).value_counts().sort_index()
    if counts.empty:
        raise ValueError("y is empty")
    majority_accuracy = counts.max() / counts.sum()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index.astype(str), counts.values, color=["#4c78a8", "#e45756"][: len(counts)])
    for bar, n in zip(bars, counts.values):
        ax.annotate(f"{n:,}\n({n / counts.sum():.1%})", (bar.get_x() + bar.get_width() / 2, n),
                    ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of loans")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title(f"Class balance; always-majority accuracy = {majority_accuracy:.1%}")
    fig.tight_layout()
    return fig


def plot_target_over_time(df, time_column: str, target: str, *, freq: str = "Y"):
    """Target rate per period.

    If this drifts, it is the evidence that justifies an out-of-time split
    (doc 04 section 2.1). Produce it before choosing the split, not after.

    Plots the positive rate per period (left axis) with a Wilson 95 % interval
    and the number of loans per period (right axis), and returns the figure.
    Rows with a missing or unparseable time value are dropped.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    t = pd.to_datetime(df[time_column], errors="coerce")
    frame = pd.DataFrame({"period": t.dt.to_period(freq), "y": df[target]}).dropna()
    grouped = frame.groupby("period")["y"].agg(["sum", "count"])
    if grouped.empty:
        raise ValueError(f"no valid values in {time_column!r}")

    n = grouped["count"].to_numpy(dtype=float)
    p = grouped["sum"].to_numpy(dtype=float) / n
    z = 1.959964
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    labels = grouped.index.astype(str)
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax2 = ax.twinx()
    ax2.bar(x, n, color="#bab0ac", alpha=0.45, label="Loans per period")
    ax2.set_ylabel("Number of loans")
    ax.plot(x, p * 100, marker="o", color="#e45756", label="Positive rate")
    ax.fill_between(x, (centre - half) * 100, (centre + half) * 100,
                    color="#e45756", alpha=0.2, label="Wilson 95% CI")
    overall = frame["y"].mean() * 100
    ax.axhline(overall, color="#4c78a8", linestyle="--", linewidth=1,
               label=f"Overall rate ({overall:.2f}%)")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45 if len(labels) > 12 else 0)
    ax.set_xlabel(f"{time_column} period")
    ax.set_ylabel(f"Positive rate of {target!r} (%)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Target rate per period (n = {int(n.sum()):,})")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_reliability(y_true, y_prob, *, n_bins: int = 10, label: str = ""):
    """Reliability diagram: mean predicted probability vs observed rate."""
    raise NotImplementedError("TODO(M4)")
