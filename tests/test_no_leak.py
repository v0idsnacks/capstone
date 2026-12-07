import unittest

import pandas as pd

from src.ces_v3.protocol import assert_participant_disjoint, assert_window_dates, prior_window_days


class LeakageAssertions(unittest.TestCase):
    def test_window_is_exactly_prior_28_calendar_days(self):
        survey = pd.Timestamp("2020-02-01")
        days = prior_window_days(survey)
        self.assertEqual(len(days), 28)
        self.assertEqual(days[0], pd.Timestamp("2020-01-04"))
        self.assertEqual(days[-1], pd.Timestamp("2020-01-31"))
        assert_window_dates(survey, days)

    def test_rejects_survey_day_and_future(self):
        with self.assertRaises(AssertionError):
            assert_window_dates("2020-02-01", ["2020-02-01"])
        with self.assertRaises(AssertionError):
            assert_window_dates("2020-02-01", ["2020-02-02"])

    def test_rejects_too_old_history_and_overlapping_baseline(self):
        with self.assertRaises(AssertionError):
            assert_window_dates("2020-02-01", ["2020-01-03"])
        with self.assertRaises(AssertionError):
            assert_window_dates("2020-02-01", [], ["2020-01-04"])
        assert_window_dates("2020-02-01", [], ["2020-01-03"])

    def test_participant_splits_are_disjoint(self):
        assert_participant_disjoint([1, 2], [3], [4])
        with self.assertRaises(AssertionError):
            assert_participant_disjoint([1, 2], [2], [4])


if __name__ == "__main__":
    unittest.main()
