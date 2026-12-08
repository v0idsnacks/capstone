"""Descriptive, label-independent feature audit and label-count audit for local CES."""
from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .protocol import assert_window_dates

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "CES_DATASET"
OUT = ROOT / "results" / "ces_v3"
MANIFEST = OUT / "raw_daily_v3_manifest.json"


def _dates(series):
    return pd.to_datetime(series.astype("Int64").astype(str), format="%Y%m%d", errors="coerce").dt.normalize()


def run_audit(data_dir: Path = DATA, out_dir: Path = OUT) -> dict:
    manifest = json.loads((out_dir / "raw_daily_v3_manifest.json").read_text(encoding="utf-8"))
    feature_rows = manifest["features"]
    daily = pd.read_csv(data_dir / "Sensing" / "sensing.csv", low_memory=False)
    steps = pd.read_csv(data_dir / "Sensing" / "steps.csv", low_memory=False)
    ema = pd.read_csv(data_dir / "EMA" / "general_ema.csv", low_memory=False)
    feature_names = [r["name"] for r in feature_rows]
    # Ensure the frozen schema still maps uniquely to the unchanged source tables.
    assert len(feature_names) == 88 and len(set(feature_names)) == 88
    assert all(r["name"] in (daily.columns if r["source"].endswith("sensing.csv") else steps.columns) for r in feature_rows)
    assert not daily.duplicated(["uid", "day"]).any(), "duplicate uid/day in sensing"
    assert not steps.duplicated(["uid", "day"]).any(), "duplicate uid/day in steps"
    daily["date"] = _dates(daily["day"])
    steps["date"] = _dates(steps["day"])
    ema["date"] = _dates(ema["day"])
    assert ema["phq4_score"].between(0, 12).loc[ema["phq4_score"].notna()].all()

    # Feature coverage uses the union of daily sensing and steps dates. There are
    # valid step-only dates, so a left join would silently discard CES observations.
    feat = daily[["uid", "date"] + [n for n in feature_names if n in daily.columns]].copy()
    step_feature = next(r["name"] for r in feature_rows if r["source"].endswith("steps.csv"))
    feat = feat.merge(steps[["uid", "date", step_feature]], on=["uid", "date"], how="outer", validate="one_to_one")
    feature_day_mask = feat[feature_names].notna().any(axis=1)
    feature_days = {
        uid: pd.DatetimeIndex(sorted(g.loc[feature_day_mask.loc[g.index], "date"].dropna().unique()))
        for uid, g in feat.groupby("uid", sort=False)
    }
    sensing_keys = pd.MultiIndex.from_frame(daily[["uid", "day"]])
    step_keys = pd.MultiIndex.from_frame(steps[["uid", "day"]])
    steps_only_rows = int((~step_keys.isin(sensing_keys)).sum())
    audit_features = []
    for name in feature_names:
        x = pd.to_numeric(feat[name], errors="coerce")
        groups = pd.DataFrame({"uid": feat["uid"], "x": x}).dropna()
        if len(groups) and groups["uid"].nunique() > 1:
            means = groups.groupby("uid")["x"].mean()
            between = float(means.var(ddof=0))
            total = float(groups["x"].var(ddof=0))
            variance_fraction = between / total if total > 0 else None
        else:
            variance_fraction = None
        audit_features.append({
            "feature": name,
            "source": next(r["source"] for r in feature_rows if r["name"] == name),
            "nonmissing_rows": int(x.notna().sum()),
            "row_coverage": float(x.notna().mean()),
            "participants_with_value": int(feat.loc[x.notna(), "uid"].nunique()),
            "between_participant_variance_fraction": variance_fraction,
        })

    # Labels are only used after feature selection is frozen, for outcome and lag audits.
    labels = ema.loc[ema["phq4_score"].notna(), ["uid", "date", "phq4_score"]].copy()
    labels["phq4_score"] = pd.to_numeric(labels["phq4_score"], errors="coerce")
    labels = labels.dropna(subset=["date", "phq4_score"])
    labels["class4"] = pd.cut(labels["phq4_score"], [-0.1, 3, 6, 9, 12], labels=[0, 1, 2, 3]).astype(int)
    labels["ge3"] = (labels["phq4_score"] >= 3).astype(int)
    labels["ge6"] = (labels["phq4_score"] >= 6).astype(int)
    # Daily sensing rows are the available day count; no imputation or synthetic dates.
    sensing_days = {uid: pd.DatetimeIndex(sorted(s.dropna().unique())) for uid, s in daily.groupby("uid")["date"]}
    participant_meta = daily.groupby("uid")["is_ios"].agg(lambda s: int(s.mode().iloc[0]) if len(s.mode()) else None).to_dict()
    counts = {}
    for label_name in ("class4", "ge3", "ge6"):
        g = labels.groupby(label_name).agg(windows=("uid", "size"), participants=("uid", "nunique"))
        counts[label_name] = {str(k): {"windows": int(v.windows), "participants": int(v.participants)} for k, v in g.iterrows()}

    per_participant = labels.groupby("uid").size()
    survey_lags = labels.sort_values(["uid", "date"]).groupby("uid")
    lag_same_date = []
    lag_total = []
    valid_prior_days = []
    baseline_days_n = []
    window_audit_rows = []
    windows_by_os = {"iOS": 0, "Android": 0, "unknown": 0}
    participants_by_os = {"iOS": set(), "Android": set(), "unknown": set()}
    cold_start = 0
    same_day_sensing_available = 0
    future_sensing_days_available = 0
    for row in labels.itertuples(index=False):
        available = sensing_days.get(row.uid, pd.DatetimeIndex([]))
        t = row.date
        lo = t - pd.Timedelta(days=28)
        baseline_end = t - pd.Timedelta(days=29)
        # Search sorted dates to avoid rescanning each participant's timeline per survey.
        left = available.searchsorted(lo, side="left")
        right = available.searchsorted(t, side="left")
        baseline_end_i = available.searchsorted(baseline_end, side="right")
        window_dates = available[left:right]
        baseline_dates = available[:baseline_end_i]
        assert_window_dates(t, window_dates, baseline_dates)
        available_features = feature_days.get(row.uid, pd.DatetimeIndex([]))
        feature_left = available_features.searchsorted(lo, side="left")
        feature_right = available_features.searchsorted(t, side="left")
        same_day_sensing_available += int(t in available)
        future_sensing_days_available += int(len(available) - available.searchsorted(t, side="right"))
        valid_prior_days.append(right - left)
        baseline_days_n.append(baseline_end_i)
        window_audit_rows.append((row.uid, float(row.phq4_score), right - left, baseline_end_i, feature_right - feature_left))
        if baseline_end_i < 14:
            cold_start += 1
        os = "iOS" if participant_meta.get(row.uid) == 1 else "Android" if participant_meta.get(row.uid) == 0 else "unknown"
        windows_by_os[os] += 1
        participants_by_os[os].add(row.uid)
    for _, group in survey_lags:
        group = group.sort_values("date")
        consecutive = group["date"].diff().dt.days.eq(1)
        prev = group["phq4_score"].shift()
        eligible = consecutive & prev.notna()
        if eligible.any():
            lag_total.extend(zip(prev[eligible].tolist(), group.loc[eligible, "phq4_score"].tolist()))
            lag_same_date.extend((group.loc[eligible, "class4"].to_numpy() == group["class4"].shift().loc[eligible].to_numpy()).tolist())
    lag_corr = float(pd.Series([a for a, _ in lag_total]).corr(pd.Series([b for _, b in lag_total]))) if len(lag_total) > 1 else None
    window_audit = pd.DataFrame(window_audit_rows, columns=["uid", "phq4_score", "prior_days", "baseline_days", "prior_feature_days"])
    window_audit["ge3"] = window_audit["phq4_score"].ge(3)
    window_audit["no_prior_sensing_history"] = window_audit["prior_days"].eq(0)
    window_audit["no_prior_history"] = window_audit["prior_feature_days"].eq(0)
    window_audit["cold_start"] = window_audit["baseline_days"].lt(14)
    window_audit["cold_start_with_history"] = window_audit["cold_start"] & ~window_audit["no_prior_history"]
    window_audit["feature_eligible"] = ~window_audit["cold_start"] & ~window_audit["no_prior_history"]

    def row_group(mask):
        group = window_audit.loc[mask]
        return {"rows": int(len(group)), "participants": int(group["uid"].nunique()),
                "positive_ge3_rows": int(group["ge3"].sum()),
                "positive_rate_ge3": float(group["ge3"].mean()) if len(group) else None}

    # One-way random-effects ICC(1,1), with the standard unequal-group-size k0 correction.
    groups = labels.groupby("uid")["phq4_score"]
    group_sizes = groups.size().to_numpy(dtype=float)
    group_means = groups.mean().to_numpy(dtype=float)
    grand_mean = float(labels["phq4_score"].mean())
    ss_between = float(np.sum(group_sizes * (group_means - grand_mean) ** 2))
    ss_within = float(sum(((g - g.mean()) ** 2).sum() for _, g in groups))
    n_people = int(len(group_sizes))
    n_labels = int(len(labels))
    ms_between = ss_between / (n_people - 1)
    ms_within = ss_within / (n_labels - n_people)
    k0 = (n_labels - float(np.sum(group_sizes ** 2)) / n_labels) / (n_people - 1)
    icc1 = (ms_between - ms_within) / (ms_between + (k0 - 1) * ms_within)

    # Explicit consecutive-calendar-day agreement for the frozen binary outcomes.
    lag_ge3 = []
    lag_ge6 = []
    for _, group in survey_lags:
        group = group.sort_values("date")
        consecutive = group["date"].diff().dt.days.eq(1)
        if consecutive.any():
            prev_score = group["phq4_score"].shift()
            current_score = group["phq4_score"]
            for cut, target in ((3, lag_ge3), (6, lag_ge6)):
                valid = consecutive & prev_score.notna()
                target.extend(((prev_score[valid] >= cut).to_numpy() == (current_score[valid] >= cut).to_numpy()).tolist())

    missing_label_rows = ema["phq4_score"].isna()
    row_reconciliation = {
        "source_general_ema_rows": {"rows": int(len(ema)), "participants": int(ema["uid"].nunique())},
        "rows_without_phq4_score": {"rows": int(missing_label_rows.sum()), "participants": int(ema.loc[missing_label_rows, "uid"].nunique())},
        "phq4_labeled_survey_rows": {"rows": int(len(labels)), "participants": int(labels["uid"].nunique())},
        "no_prior_28_day_sensing_rows_legacy_feature_source": row_group(window_audit["no_prior_sensing_history"]),
        "rows_with_at_least_one_prior_28_day_sensing_day_legacy_feature_source": row_group(~window_audit["no_prior_sensing_history"]),
        "no_prior_28_day_observed_feature_rows_v3_sensing_plus_steps": row_group(window_audit["no_prior_history"]),
        "step_only_daily_rows_preserved_by_v3_outer_join": steps_only_rows,
        "cold_start_lt14_baseline_days_all_rows": row_group(window_audit["cold_start"]),
        "cold_start_lt14_baseline_days_with_prior_history": row_group(window_audit["cold_start_with_history"]),
        "feature_eligible_rows_prior_history_and_at_least14_baseline_days": row_group(window_audit["feature_eligible"]),
        "baseline_ge14_but_no_prior_history_rows": row_group((~window_audit["cold_start"]) & window_audit["no_prior_history"]),
        "earlier_logged_windows": 35291,
        "difference_from_current_phq4_rows": int(len(labels) - 35291),
        "difference_observed_as_no_prior_28_day_sensing_rows": int(window_audit["no_prior_sensing_history"].sum()),
        "legacy_reason_status": "The 57-row difference exactly matches current PHQ-4 rows with zero sensing.csv days in [t-28,t-1]. The old runner is unavailable, so this is an arithmetic/data audit match, not verified old-code behavior. V3 preserves step-only dates by outer-joining steps.csv; these can supply prior history for some of those rows.",
    }
    # Mutually exclusive accounting uses the frozen primary eligibility rule.
    # Reason flags are reported separately because 'no sensing' can overlap
    # cold-start and because step-only dates can provide feature history.
    exclusive = pd.Series("other", index=window_audit.index)
    exclusive[window_audit["feature_eligible"]] = "eligible"
    exclusive[(exclusive == "other") & window_audit["cold_start"]] = "cold_start"
    no_observed_gap = (exclusive == "other") & window_audit["prior_feature_days"].eq(0)
    exclusive[no_observed_gap] = "no_observed_history"
    window_audit["exclusive_bucket"] = exclusive
    exclusive_table = {}
    for bucket in ("eligible", "cold_start", "no_observed_history", "other"):
        group = window_audit.loc[exclusive == bucket]
        exclusive_table[bucket] = {
            "rows": int(len(group)), "participants": int(group["uid"].nunique()),
            "positive_ge3_rows": int(group["ge3"].sum()),
            "positive_rate_ge3": float(group["ge3"].mean()) if len(group) else None,
        }
    reason_no_sensing = window_audit["prior_days"].eq(0)
    row_reconciliation["exclusive_exclusion_table"] = exclusive_table
    row_reconciliation["exclusive_total_rows"] = int(sum(x["rows"] for x in exclusive_table.values()))
    row_reconciliation["overlapping_reason_no_sensing_prior_28_days"] = row_group(reason_no_sensing)
    row_reconciliation["overlap_breakdown_no_sensing_by_exclusive_bucket"] = {
        bucket: int(((exclusive == bucket) & reason_no_sensing).sum())
        for bucket in exclusive_table
    }
    row_reconciliation["valid_day_definition"] = (
        "For the 14-day cold-start gate, a valid day is a participant/date row in sensing.csv at or before t-29; "
        "step-only dates from steps.csv are excluded from this broad continuity count. Step-only dates remain available "
        "for the step feature and its feature-specific baseline support."
    )
    output = {
        "audit_status": "complete; descriptive only; no model or test fold run",
        "python": sys.version.split()[0],
        "environment": {
            "pytorch_installed": importlib.util.find_spec("torch") is not None,
            "numpy_installed": importlib.util.find_spec("numpy") is not None,
            "pandas_installed": importlib.util.find_spec("pandas") is not None,
            "scikit_learn_installed": importlib.util.find_spec("sklearn") is not None,
            "scipy_installed": importlib.util.find_spec("scipy") is not None,
        },
        "data_rows": {"sensing": int(len(daily)), "steps": int(len(steps)), "labeled_ema_rows": int(len(labels))},
        "participants": {"sensing": int(daily.uid.nunique()), "labeled": int(labels.uid.nunique())},
        "feature_count": len(feature_names),
        "feature_availability": {"All": sum(r["availability"] == "All" for r in feature_rows), "Android only": sum(r["availability"] == "Android only" for r in feature_rows), "iOS only": sum(r["availability"] == "iOS only" for r in feature_rows)},
        "outcome_counts": counts,
        "binary_class_participant_counts": {name: {klass: val["participants"] for klass, val in counts[name].items()} for name in ("ge3", "ge6")},
        "row_to_window_reconciliation": row_reconciliation,
        "phq4_label_icc1_1": {"estimate": float(icc1), "method": "one-way random-effects ICC(1,1), unequal participant group-size correction", "participants": n_people, "labeled_rows": n_labels},
        "labeled_windows_per_participant": {"min": int(per_participant.min()), "median": float(per_participant.median()), "mean": float(per_participant.mean()), "max": int(per_participant.max())},
        "prior_sensing_days_per_labeled_window": {"median": float(np.median(valid_prior_days)), "mean": float(np.mean(valid_prior_days)), "windows_with_14_or_more": int(np.sum(np.asarray(valid_prior_days) >= 14))},
        "baseline_sensing_days_by_t_minus_29": {"median": float(np.median(baseline_days_n)), "windows_with_fewer_than_14": cold_start},
        "leakage_audit": {"survey_windows_with_same_day_sensing_present_but_excluded": same_day_sensing_available, "future_sensing_days_present_but_excluded_across_survey_windows": future_sensing_days_available, "window_rule": "only dates t-28 through t-1; baseline ends at t-29"},
        "platform_counts": {k: {"windows": windows_by_os[k], "participants": len(participants_by_os[k])} for k in windows_by_os},
        "consecutive_daily_survey_pairs": len(lag_total),
        "lag1_phq4_score_correlation": lag_corr,
        "lag1_four_class_agreement": float(np.mean(lag_same_date)) if lag_same_date else None,
        "lag1_binary_survey_agreement": {"ge3": float(np.mean(lag_ge3)) if lag_ge3 else None, "ge6": float(np.mean(lag_ge6)) if lag_ge6 else None, "consecutive_pairs": int(len(lag_ge3))},
        "feature_audit": audit_features,
        "notes": ["Outcome counts are descriptive; they did not determine the feature list.", "Coverage statistics are for audit only, not feature filtering.", "Feature coverage and v3 history use the union of sensing.csv and steps.csv daily rows; window-level cold-start days count sensing.csv rows for continuity with the frozen Phase 0 audit.", "No model or split was run."],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase0_audit.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(audit_features).to_csv(out_dir / "raw_daily_v3_coverage.csv", index=False)
    return output


if __name__ == "__main__":
    print(json.dumps(run_audit(), indent=2))
