import unittest
from pathlib import Path

import pandas as pd
import numpy as np
import torch

from src.ces_v3.features import build_feature_blocks
from src.ces_v3.protocol import assert_participant_disjoint, assert_window_dates, prior_window_days
from src.ces_v3.splits import repeated_participant_stratified_folds
from src.ces_v3.tensors import CESWindowTensorDataset, TrainOnlyRobustScaler
from src.ces_v3.personalization import AdaptedPatchedTAST, support_query_indices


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

    def test_real_ces_feature_builder_respects_window_and_baseline_bounds(self):
        root = Path(__file__).resolve().parents[1]
        data_dir = root / "data" / "CES_DATASET"
        ema = pd.read_csv(data_dir / "EMA" / "general_ema.csv", usecols=["uid", "phq4_score"])
        eligible_counts = ema.loc[ema.phq4_score.notna()].groupby("uid").size()
        participant = eligible_counts.idxmax()
        result = build_feature_blocks(data_dir=data_dir, participant_ids=[participant], last_n_per_participant=1)

        self.assertEqual(len(result.metadata), 1)
        row = result.metadata.iloc[0]
        survey_day = pd.Timestamp(row.survey_day)
        self.assertFalse(row.no_prior_history)
        self.assertGreaterEqual(row.history_day_count, 1)
        self.assertLess(row.history_min_day, survey_day)
        self.assertGreaterEqual(row.history_min_day, survey_day - pd.Timedelta(days=28))
        self.assertLess(row.history_max_day, survey_day)
        self.assertLessEqual(row.baseline_max_day, survey_day - pd.Timedelta(days=29))
        self.assertGreaterEqual(row.baseline_day_count, 14)

        expected_features = {
            "raw_daily_v3": 88,
            "deviation": 88 * 7,
            "deviation+missingness": 88 * 9,
            "static_baseline_only": 88 * 2,
            "missingness_only": 88 * 2,
        }
        for block, n_features in expected_features.items():
            self.assertEqual(result.blocks[block].shape, (1, n_features))
            self.assertEqual(len(result.columns[block]), n_features)

    def test_real_ces_tensors_use_only_prior_history_and_t29_baseline(self):
        root = Path(__file__).resolve().parents[1]
        data_dir = root / "data" / "CES_DATASET"
        ema = pd.read_csv(data_dir / "EMA" / "general_ema.csv", usecols=["uid", "phq4_score"])
        eligible_counts = ema.loc[ema.phq4_score.notna()].groupby("uid").size()
        participant = eligible_counts.idxmax()
        dataset = CESWindowTensorDataset(data_dir=data_dir, participant_ids=[participant])
        scaler = TrainOnlyRobustScaler().fit(dataset, [participant])
        index = int(dataset.labels["date"].argmax())
        sample = dataset.window(index, scaler)

        self.assertEqual(scaler.training_participants_, frozenset([participant]))
        self.assertEqual(tuple(sample.X_raw.shape), (28, 88))
        self.assertEqual(tuple(sample.X_personal_deviation.shape), (28, 88))
        self.assertEqual(tuple(sample.M.shape), (28, 88))
        self.assertEqual(tuple(sample.Delta.shape), (28, 88))
        self.assertEqual(tuple(sample.no_prior.shape), (28, 88))
        self.assertEqual(sample.window_days[0], sample.survey_day - pd.Timedelta(days=28))
        self.assertEqual(sample.window_days[-1], sample.survey_day - pd.Timedelta(days=1))
        self.assertTrue((sample.window_days < sample.survey_day).all())
        if len(sample.observed_history_dates):
            self.assertLess(sample.observed_history_dates.max(), sample.survey_day)
        if len(sample.baseline_dates):
            self.assertLessEqual(sample.baseline_dates.max(), sample.survey_day - pd.Timedelta(days=29))

        mask = sample.M.numpy()
        delta = sample.Delta.numpy()
        no_prior = sample.no_prior.numpy()
        for feature in range(mask.shape[1]):
            last_seen = None
            for day_index in range(mask.shape[0]):
                if mask[day_index, feature]:
                    expected_delta, expected_no_prior = 0.0, False
                    last_seen = day_index
                elif last_seen is None:
                    expected_delta, expected_no_prior = 1.0, True
                else:
                    expected_delta = min(day_index - last_seen, 28) / 28.0
                    expected_no_prior = False
                self.assertAlmostEqual(float(delta[day_index, feature]), expected_delta, places=6)
                self.assertEqual(bool(no_prior[day_index, feature]), expected_no_prior)
        self.assertTrue(torch.isfinite(sample.X_raw).all())
        self.assertTrue(torch.isfinite(sample.X_personal_deviation).all())
        self.assertLessEqual(float(sample.X_raw.abs().max()), 5.0)
        self.assertLessEqual(float(sample.X_personal_deviation.abs().max()), 5.0)

    def test_grouped_stratified_splitter_never_separates_participant(self):
        # Small in-memory fixture only; no records are added to CES files.
        records = []
        for participant in range(24):
            score = (participant % 4) * 3
            records.extend([{"uid": f"p{participant}", "phq4_score": score}] * 3)
        labels = pd.DataFrame(records)
        folds = repeated_participant_stratified_folds(labels, n_splits=4, seeds=(7, 11))
        for seed in (7, 11):
            repeated = [fold for fold in folds if fold.seed == seed]
            self.assertEqual(len(repeated), 4)
            held_out = []
            for fold in repeated:
                self.assertTrue(set(fold.train_participants).isdisjoint(fold.test_participants))
                held_out.extend(fold.test_participants)
            self.assertCountEqual(held_out, labels.uid.unique().tolist())

    def test_fsa_adapter_is_small_and_support_query_purge_is_chronological(self):
        adapter_model = AdaptedPatchedTAST(adapter_kind="film")
        self.assertLessEqual(sum(p.numel() for p in adapter_model.adapter.parameters()), 100)
        dates = pd.date_range("2024-01-01", periods=80, freq="D")
        meta = pd.DataFrame({"uid": ["person-a"] * len(dates), "survey_day": dates, "eligible": True})
        indices = np.arange(len(meta))
        support, query = support_query_indices(meta, indices, 3, purge_days=28)
        self.assertEqual(len(support), 3)
        self.assertGreaterEqual(pd.Timestamp(meta.loc[query[0], "survey_day"]),
                                pd.Timestamp(meta.loc[support[-1], "survey_day"]) + pd.Timedelta(days=28))


if __name__ == "__main__":
    unittest.main()
