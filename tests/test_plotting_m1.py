"""Module 1 figure helpers in src/utils/plotting.py — Owner: Module 1."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.utils.plotting import plot_class_balance, plot_missingness, plot_target_over_time


def test_plot_target_over_time_one_point_per_period_and_ignores_bad_dates():
    df = pd.DataFrame({
        "issue_d": ["2015-01-01", "2015-06-01", "2016-03-01", "2016-09-01", "not a date"],
        "target": [1, 0, 0, 0, 1],
    })
    fig = plot_target_over_time(df, "issue_d", "target")
    ax = fig.axes[0]
    rates = ax.lines[0].get_ydata()
    np.testing.assert_allclose(rates, [50.0, 0.0])
    assert "n = 4" in ax.get_title()


def test_plot_target_over_time_rejects_all_missing_dates():
    df = pd.DataFrame({"issue_d": [None, None], "target": [0, 1]})
    with pytest.raises(ValueError):
        plot_target_over_time(df, "issue_d", "target")


def test_plot_class_balance_reports_majority_accuracy():
    fig = plot_class_balance([0, 0, 0, 1])
    assert "75.0%" in fig.axes[0].get_title()


def test_plot_missingness_shows_only_missing_columns():
    df = pd.DataFrame({"full": [1, 2, 3, 4], "half": [1, None, 3, None]})
    fig = plot_missingness(df)
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels == ["half"]
