"""Leakage guardrails for CES daily sensing windows."""
from __future__ import annotations

import pandas as pd


def assert_window_dates(survey_day, sensing_days, baseline_days=()) -> None:
    """Require input sensing to be strictly prior and baseline to end by t-29."""
    t = pd.Timestamp(survey_day).normalize()
    window = pd.DatetimeIndex(pd.to_datetime(list(sensing_days))).normalize()
    baseline = pd.DatetimeIndex(pd.to_datetime(list(baseline_days))).normalize()
    if len(window):
        assert (window < t).all(), "survey-day or future sensing leaked into history"
        assert (window >= t - pd.Timedelta(days=28)).all(), "sensing is outside [t-28,t-1]"
    if len(baseline):
        assert (baseline <= t - pd.Timedelta(days=29)).all(), "personal baseline overlaps the history window"


def assert_participant_disjoint(train_ids, validation_ids, test_ids) -> None:
    train, valid, test = map(set, (train_ids, validation_ids, test_ids))
    assert train.isdisjoint(valid), "participant overlap between train and validation"
    assert train.isdisjoint(test), "participant overlap between train and test"
    assert valid.isdisjoint(test), "participant overlap between validation and test"


def prior_window_days(survey_day) -> pd.DatetimeIndex:
    """Return exactly the calendar dates t-28 through t-1."""
    t = pd.Timestamp(survey_day).normalize()
    return pd.date_range(t - pd.Timedelta(days=28), t - pd.Timedelta(days=1), freq="D")
