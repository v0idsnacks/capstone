"""Causal raw-daily and personal-baseline CES feature construction.

This module constructs descriptive feature matrices only. It never fits a model,
selects features using labels, or creates train/validation/test partitions.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable
import warnings

import numpy as np
import pandas as pd

from .protocol import assert_window_dates

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "CES_DATASET"
OUT = ROOT / "results" / "ces_v3"
WINDOW_DAYS = 28
MIN_BASELINE_DAYS = 14
DEVIATION_STATS = (
    "robust_z_mean", "slope_per_day", "window_sd", "mean_squared_successive_difference",
    "recent7_minus_prior21_robust_z", "weekday_minus_weekend_robust_z",
    "baseline_percentile_rank",
)


@dataclass
class FeatureBuildResult:
    metadata: pd.DataFrame
    blocks: dict[str, np.ndarray]
    columns: dict[str, list[str]]


def _dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype("Int64").astype(str), format="%Y%m%d", errors="coerce").dt.normalize()


def _longest_true_run(mask: np.ndarray) -> int:
    longest = current = 0
    for value in mask:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _window_statistics(window: np.ndarray, baseline: np.ndarray, weekday_mask: np.ndarray):
    """Return raw, deviation, static-baseline, and missingness vectors for one label row."""
    n_features = window.shape[1]
    observed = np.isfinite(window)
    counts = observed.sum(axis=0)
    safe = np.where(observed, window, 0.0).astype(np.float64, copy=False)
    sums = safe.sum(axis=0)
    raw = np.divide(sums, counts, out=np.full(n_features, np.nan), where=counts > 0)
    missing_fraction = 1.0 - counts / float(WINDOW_DAYS)
    current_run = np.zeros(n_features, dtype=np.int16)
    longest_missing = np.zeros(n_features, dtype=np.int16)
    for missing_day in ~observed:
        current_run = np.where(missing_day, current_run + 1, 0)
        longest_missing = np.maximum(longest_missing, current_run)
    missingness = np.concatenate([missing_fraction, longest_missing]).astype(np.float32)

    baseline_observed = np.isfinite(baseline)
    base_counts = baseline_observed.sum(axis=0)
    with warnings.catch_warnings():
        # Entirely unavailable sensor channels are expected for some platforms.
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        med = np.nanmedian(baseline, axis=0) if len(baseline) else np.full(n_features, np.nan)
        abs_dev = np.abs(baseline - med) if len(baseline) else baseline
        mad = np.nanmedian(abs_dev, axis=0) if len(baseline) else np.full(n_features, np.nan)
    enough_baseline = base_counts >= MIN_BASELINE_DAYS
    med[~enough_baseline] = np.nan
    mad[~enough_baseline] = np.nan
    robust_scale = 1.4826 * mad
    robust_scale = np.where(np.isfinite(robust_scale) & (robust_scale > 0), robust_scale, 1.0)

    means = raw
    robust_z_mean = np.clip((means - med) / robust_scale, -10.0, 10.0)
    robust_z_mean[~enough_baseline] = np.nan

    # Vectorized per-channel sufficient statistics over the 28 daily positions.
    n = counts.astype(np.float64)
    positions = np.arange(WINDOW_DAYS, dtype=np.float64)[:, None]
    sum_x = (observed * positions).sum(axis=0)
    sum_x2 = (observed * positions * positions).sum(axis=0)
    sum_y2 = (safe * safe).sum(axis=0)
    sum_xy = (safe * positions).sum(axis=0)
    slope_denom = sum_x2 - np.divide(sum_x * sum_x, n, out=np.zeros(n_features), where=n > 0)
    slope_num = sum_xy - np.divide(sum_x * sums, n, out=np.zeros(n_features), where=n > 0)
    slope = np.divide(slope_num, slope_denom, out=np.full(n_features, np.nan), where=slope_denom > 0)
    variance = np.divide(sum_y2, n, out=np.full(n_features, np.nan), where=n > 0) - raw * raw
    window_sd = np.sqrt(np.maximum(variance, 0.0))

    adjacent = observed[1:] & observed[:-1]
    diffs = np.where(adjacent, window[1:] - window[:-1], 0.0)
    adjacent_count = adjacent.sum(axis=0)
    mssd = np.divide((diffs * diffs).sum(axis=0), adjacent_count,
                     out=np.full(n_features, np.nan), where=adjacent_count > 0)

    recent_count = observed[21:].sum(axis=0)
    prior_count = observed[:21].sum(axis=0)
    recent_mean = np.divide(np.where(observed[21:], window[21:], 0.0).sum(axis=0), recent_count,
                            out=np.full(n_features, np.nan), where=recent_count > 0)
    prior_mean = np.divide(np.where(observed[:21], window[:21], 0.0).sum(axis=0), prior_count,
                           out=np.full(n_features, np.nan), where=prior_count > 0)
    recent_contrast = (recent_mean - prior_mean) / robust_scale

    weekday_mask = np.asarray(weekday_mask, dtype=bool)
    weekday_observed = observed[weekday_mask]
    weekend_observed = observed[~weekday_mask]
    weekday_count = weekday_observed.sum(axis=0)
    weekend_count = weekend_observed.sum(axis=0)
    weekday_mean = np.divide(np.where(weekday_observed, window[weekday_mask], 0.0).sum(axis=0), weekday_count,
                             out=np.full(n_features, np.nan), where=weekday_count > 0)
    weekend_mean = np.divide(np.where(weekend_observed, window[~weekday_mask], 0.0).sum(axis=0), weekend_count,
                             out=np.full(n_features, np.nan), where=weekend_count > 0)
    weekend_contrast = (weekday_mean - weekend_mean) / robust_scale

    base_valid = np.isfinite(baseline)
    percentile_count = (base_valid & (baseline <= means[None, :])).sum(axis=0)
    percentile = np.divide(percentile_count, base_counts, out=np.full(n_features, np.nan), where=base_counts > 0)
    for stats in (slope, window_sd, mssd, recent_contrast, weekend_contrast, percentile):
        stats[counts == 0] = np.nan
    recent_contrast[(recent_count == 0) | (prior_count == 0)] = np.nan
    weekend_contrast[(weekday_count == 0) | (weekend_count == 0)] = np.nan
    recent_contrast[~enough_baseline] = np.nan
    weekend_contrast[~enough_baseline] = np.nan
    percentile[~enough_baseline] = np.nan

    deviation = np.stack([robust_z_mean, slope, window_sd, mssd, recent_contrast, weekend_contrast, percentile], axis=1).reshape(-1).astype(np.float32)
    static = np.concatenate([med, mad]).astype(np.float32)
    return raw.astype(np.float32), deviation, static, missingness


def _column_names(features: list[str]) -> dict[str, list[str]]:
    raw = list(features)
    deviation = [f"{feature}__{stat}" for feature in features for stat in DEVIATION_STATS]
    missing = [f"{feature}__missing_fraction" for feature in features] + [f"{feature}__longest_missing_run" for feature in features]
    static = [f"{feature}__baseline_median" for feature in features] + [f"{feature}__baseline_mad" for feature in features]
    return {
        "raw_daily_v3": raw,
        "deviation": deviation,
        "deviation+missingness": deviation + missing,
        "static_baseline_only": static,
        "missingness_only": missing,
    }


def build_feature_blocks(
    data_dir: Path = DATA,
    manifest_path: Path = OUT / "raw_daily_v3_manifest.json",
    participant_ids: Iterable[str] | None = None,
    last_n_per_participant: int | None = None,
) -> FeatureBuildResult:
    """Build frozen feature blocks from original local CES rows.

    `participant_ids` and `last_n_per_participant` support focused audits/tests;
    neither option changes feature definitions. Returned rows include cold-start
    and no-history cases with their metadata so downstream code can apply the
    preregistered eligibility rule without losing reconciliation information.
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    feature_rows = manifest["features"]
    feature_names = [row["name"] for row in feature_rows]
    if len(feature_names) != 88 or len(set(feature_names)) != 88:
        raise ValueError("raw_daily_v3 manifest must contain exactly 88 unique features")
    participant_filter = None if participant_ids is None else set(participant_ids)

    sensing_names = [row["name"] for row in feature_rows if row["source"].endswith("sensing.csv")]
    step_names = [row["name"] for row in feature_rows if row["source"].endswith("steps.csv")]
    sensing = pd.read_csv(data_dir / "Sensing" / "sensing.csv", usecols=["uid", "day"] + sensing_names, low_memory=False)
    steps = pd.read_csv(data_dir / "Sensing" / "steps.csv", usecols=["uid", "day"] + step_names, low_memory=False)
    sensing["date"] = _dates(sensing["day"])
    steps["date"] = _dates(steps["day"])
    if sensing.duplicated(["uid", "date"]).any() or steps.duplicated(["uid", "date"]).any():
        raise ValueError("duplicate participant/day in CES sensing source")
    daily = sensing[["uid", "date"] + sensing_names].merge(
        steps[["uid", "date"] + step_names], on=["uid", "date"], how="outer", validate="one_to_one"
    )
    daily = daily.sort_values(["uid", "date"], kind="stable")
    for name in feature_names:
        daily[name] = pd.to_numeric(daily[name], errors="coerce")

    ema = pd.read_csv(data_dir / "EMA" / "general_ema.csv", usecols=["uid", "day", "phq4_score"], low_memory=False)
    ema["date"] = _dates(ema["day"])
    labels = ema.loc[ema["phq4_score"].notna() & ema["date"].notna(), ["uid", "date", "phq4_score"]].copy()
    labels["phq4_score"] = pd.to_numeric(labels["phq4_score"], errors="coerce")
    labels = labels.dropna(subset=["phq4_score"]).sort_values(["uid", "date"], kind="stable")
    if participant_filter is not None:
        labels = labels[labels["uid"].isin(participant_filter)]
        daily = daily[daily["uid"].isin(participant_filter)]
    if last_n_per_participant is not None:
        labels = labels.groupby("uid", group_keys=False).tail(last_n_per_participant)
    labels = labels.reset_index(drop=True)

    names = _column_names(feature_names)
    n_rows, n_features = len(labels), len(feature_names)
    raw_block = np.full((n_rows, n_features), np.nan, dtype=np.float32)
    deviation_block = np.full((n_rows, n_features * len(DEVIATION_STATS)), np.nan, dtype=np.float32)
    static_block = np.full((n_rows, n_features * 2), np.nan, dtype=np.float32)
    missing_block = np.full((n_rows, n_features * 2), np.nan, dtype=np.float32)
    metadata_rows = []
    daily_groups = {uid: group.reset_index(drop=True) for uid, group in daily.groupby("uid", sort=False)}
    sensing_date_groups = {
        uid: pd.DatetimeIndex(group["date"].dropna().unique()).sort_values()
        for uid, group in sensing.groupby("uid", sort=False)
        if participant_filter is None or uid in participant_filter
    }
    grouped_label_indices = labels.groupby("uid", sort=False).indices
    for uid, row_indices in grouped_label_indices.items():
        group = daily_groups.get(uid)
        if group is None:
            person_dates = pd.DatetimeIndex([])
            values = np.empty((0, n_features), dtype=np.float32)
        else:
            person_dates = pd.DatetimeIndex(group["date"])
            values = group[feature_names].to_numpy(dtype=np.float32, na_value=np.nan)
        day_lookup = {pd.Timestamp(d).normalize(): i for i, d in enumerate(person_dates)}
        date_ns = person_dates.values.astype("datetime64[ns]").astype(np.int64)
        for i in row_indices:
            survey_day = pd.Timestamp(labels.at[i, "date"]).normalize()
            history_dates = pd.date_range(survey_day - pd.Timedelta(days=28), survey_day - pd.Timedelta(days=1), freq="D")
            history_indices = [day_lookup[d] for d in history_dates if d in day_lookup]
            history_observed_dates = person_dates.take(history_indices)
            baseline_cutoff = survey_day - pd.Timedelta(days=29)
            baseline_end = int(np.searchsorted(date_ns, baseline_cutoff.value, side="right"))
            baseline_indices = np.arange(baseline_end, dtype=np.int64)
            baseline_dates = person_dates.take(baseline_indices)
            assert_window_dates(survey_day, history_observed_dates, baseline_dates)

            window = np.full((WINDOW_DAYS, n_features), np.nan, dtype=np.float32)
            for day_position, day in enumerate(history_dates):
                source_index = day_lookup.get(day)
                if source_index is not None:
                    window[day_position] = values[source_index]
            baseline = values[baseline_indices] if len(baseline_indices) else np.empty((0, n_features), dtype=np.float32)
            # For the channel-level day-of-week contrast, align to actual calendar weekdays.
            weekday_mask = np.array([day.weekday() < 5 for day in history_dates], dtype=bool)
            raw, deviation, static, missingness = _window_statistics(
                window, baseline, weekday_mask
            )
            raw_block[i] = raw
            deviation_block[i] = deviation
            static_block[i] = static
            missing_block[i] = missingness
            history_count = len(history_indices)
            # Keep the preregistered window-level cold-start gate tied to daily
            # sensing.csv coverage (the 87-channel daily table); step-only days
            # remain valid values for the step channel but do not mask broad-sensor cold start.
            sensing_dates = sensing_date_groups.get(uid, pd.DatetimeIndex([]))
            baseline_count = int(sensing_dates.searchsorted(baseline_cutoff, side="right"))
            valid_history_count = int(np.isfinite(window).any(axis=1).sum())
            metadata_rows.append({
                "row_index": int(i), "uid": uid, "survey_day": survey_day,
                "phq4_score": float(labels.at[i, "phq4_score"]),
                "history_day_count": int(history_count), "history_valid_day_count": valid_history_count,
                "baseline_day_count": int(baseline_count), "baseline_union_day_count": int(len(baseline_indices)),
                "history_min_day": history_observed_dates.min() if history_count else pd.NaT,
                "history_max_day": history_observed_dates.max() if history_count else pd.NaT,
                "baseline_max_day": baseline_dates.max() if len(baseline_dates) else pd.NaT,
                "no_prior_history": valid_history_count == 0,
                "cold_start": baseline_count < MIN_BASELINE_DAYS,
                "eligible": valid_history_count > 0 and baseline_count >= MIN_BASELINE_DAYS,
            })

    metadata = pd.DataFrame(metadata_rows).sort_values("row_index").reset_index(drop=True)
    blocks = {
        "raw_daily_v3": raw_block,
        "deviation": deviation_block,
        "deviation+missingness": np.concatenate([deviation_block, missing_block], axis=1),
        "static_baseline_only": static_block,
        "missingness_only": missing_block,
    }
    return FeatureBuildResult(metadata=metadata, blocks=blocks, columns=names)


def summarize_build(result: FeatureBuildResult) -> dict:
    """Return row counts and matrix shapes without exposing model metrics."""
    m = result.metadata
    return {
        "status": "features built only; no model, split, or test fold",
        "rows": int(len(m)),
        "participants": int(m["uid"].nunique()) if len(m) else 0,
        "cold_start_rows_baseline_lt14": int(m["cold_start"].sum()) if len(m) else 0,
        "cold_start_participants": int(m.loc[m["cold_start"], "uid"].nunique()) if len(m) else 0,
        "no_prior_history_rows": int(m["no_prior_history"].sum()) if len(m) else 0,
        "no_prior_history_participants": int(m.loc[m["no_prior_history"], "uid"].nunique()) if len(m) else 0,
        "eligible_rows": int(m["eligible"].sum()) if len(m) else 0,
        "eligible_participants": int(m.loc[m["eligible"], "uid"].nunique()) if len(m) else 0,
        "median_history_days": float(m["history_day_count"].median()) if len(m) else None,
        "median_sensing_baseline_days": float(m["baseline_day_count"].median()) if len(m) else None,
        "block_shapes": {name: list(matrix.shape) for name, matrix in result.blocks.items()},
        "block_feature_counts": {name: int(matrix.shape[1]) for name, matrix in result.blocks.items()},
    }


if __name__ == "__main__":
    result = build_feature_blocks()
    summary = summarize_build(result)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase1_feature_shapes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
