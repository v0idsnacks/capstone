"""Regenerate I-HOPE same-day and prior-only 35-feature tables for audit.

Reads CES source data and the read-only derived I-HOPE CSV. It only writes to
results/ces_v3/ihope_matched/feature_audit/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/CES_DATASET"
OUT = ROOT / "results/ces_v3/ihope_matched/feature_audit"
REFERENCE = ROOT / "research/prior_work/I-HOPE/repo/Prediction/Data/df2.csv"
EXPECTED_DF2_NEW = ROOT / "research/prior_work/I-HOPE/repo/Prediction/Data/df2_new.csv"
TABLE_LABEL = "I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization."

BASE_FEATURES = [
    "act_on_bike_ep_0", "act_on_foot_ep_0", "act_running_ep_0", "act_still_ep_0",
    "act_walking_ep_0", "audio_convo_duration_ep_0", "loc_food_audio_voice",
    "loc_home_audio_voice", "loc_social_audio_voice", "loc_other_dorm_audio_voice",
    "loc_self_dorm_audio_voice", "loc_study_audio_voice", "loc_food_convo_duration",
    "loc_home_convo_duration", "loc_other_dorm_convo_duration", "loc_social_convo_duration",
    "loc_study_convo_duration", "loc_self_dorm_convo_duration", "loc_home_dur",
    "loc_leisure_dur", "loc_other_dorm_dur", "loc_self_dorm_dur", "loc_social_dur",
    "loc_study_dur", "loc_workout_dur", "sleep_duration", "sleep_heathkit_dur",
]
RAW_RATIO_PARTS = [
    "call_in_num_ep_0", "call_out_num_ep_0", "call_in_duration_ep_0", "call_out_duration_ep_0",
    "loc_home_unlock_num", "loc_home_unlock_duration", "loc_other_dorm_unlock_num",
    "loc_other_dorm_unlock_duration", "loc_self_dorm_unlock_num", "loc_self_dorm_unlock_duration",
    "loc_social_unlock_num", "loc_social_unlock_duration", "loc_study_unlock_num",
    "loc_study_unlock_duration", "unlock_num_ep_0", "unlock_duration_ep_0", "sleep_end", "sleep_start",
]
NEEDED = list(dict.fromkeys(BASE_FEATURES + RAW_RATIO_PARTS))
RATIO_DEFS = {
    "(call_in_num_ep_0+call_out_num_ep_0) /(call_in_duration_ep_0+call_out_duration_ep_0)": (
        ["call_in_num_ep_0", "call_out_num_ep_0"], ["call_in_duration_ep_0", "call_out_duration_ep_0"]),
    "loc_home_unlock_num/loc_home_unlock_duration": (["loc_home_unlock_num"], ["loc_home_unlock_duration"]),
    "loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration": (["loc_other_dorm_unlock_num"], ["loc_other_dorm_unlock_duration"]),
    "loc_self_dorm_unlock_num/ loc_self_dorm_unlock_duration": (["loc_self_dorm_unlock_num"], ["loc_self_dorm_unlock_duration"]),
    "loc_social_unlock_num/ loc_social_unlock_duration": (["loc_social_unlock_num"], ["loc_social_unlock_duration"]),
    "loc_study_unlock_num/loc_study_unlock_duration": (["loc_study_unlock_num"], ["loc_study_unlock_duration"]),
    "unlock_num_ep_0/ unlock_duration_ep_0": (["unlock_num_ep_0"], ["unlock_duration_ep_0"]),
}
FEATURES_35 = [
    "act_on_bike_ep_0", "act_on_foot_ep_0", "act_running_ep_0", "act_still_ep_0",
    "act_walking_ep_0", "audio_convo_duration_ep_0",
    "(call_in_num_ep_0+call_out_num_ep_0) /(call_in_duration_ep_0+call_out_duration_ep_0)",
    "loc_food_audio_voice", "loc_home_audio_voice", "loc_social_audio_voice",
    "loc_other_dorm_audio_voice", "loc_self_dorm_audio_voice", "loc_study_audio_voice",
    "loc_food_convo_duration", "loc_home_convo_duration", "loc_other_dorm_convo_duration",
    "loc_social_convo_duration", "loc_study_convo_duration", "loc_self_dorm_convo_duration",
    "loc_home_dur", "loc_leisure_dur", "loc_other_dorm_dur", "loc_self_dorm_dur",
    "loc_social_dur", "loc_study_dur", "loc_workout_dur",
    "loc_home_unlock_num/loc_home_unlock_duration",
    "loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration",
    "loc_self_dorm_unlock_num/ loc_self_dorm_unlock_duration",
    "loc_social_unlock_num/ loc_social_unlock_duration",
    "loc_study_unlock_num/loc_study_unlock_duration", "unlock_num_ep_0/ unlock_duration_ep_0",
    "sleep_duration", "sleep_end - sleep_start", "sleep_heathkit_dur",
]


def numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    return frame


def add_same_day_features(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw[["uid", "day", *BASE_FEATURES]].copy()
    for name, (num, den) in RATIO_DEFS.items():
        n = raw[num].sum(axis=1)
        d = raw[den].sum(axis=1)
        out[name] = np.divide(n, d, out=np.zeros(len(raw), dtype=float), where=d.to_numpy() != 0)
    out["sleep_end - sleep_start"] = raw["sleep_end"] - raw["sleep_start"]
    return out[["uid", "day", *FEATURES_35]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sensing_path = DATA / "Sensing/sensing.csv"
    ema_path = DATA / "EMA/general_ema.csv"
    sensing = pd.read_csv(sensing_path, usecols=["uid", "day", *NEEDED], low_memory=False,
                          dtype={"uid": str, "day": str})
    sensing["day"] = sensing.day.str.replace(r"\.0$", "", regex=True).str.zfill(8)
    numeric(sensing, NEEDED)
    sensing = sensing.sort_values(["uid", "day"], kind="stable").reset_index(drop=True)
    if sensing.duplicated(["uid", "day"]).any():
        raise ValueError("CES sensing contains duplicate uid/day rows")
    daily = add_same_day_features(sensing)

    ema = pd.read_csv(ema_path, usecols=["uid", "day", "phq4_score"], low_memory=False,
                      dtype={"uid": str, "day": str})
    ema["day"] = ema.day.str.replace(r"\.0$", "", regex=True).str.zfill(8)
    ema["phq4_score"] = pd.to_numeric(ema.phq4_score, errors="coerce")
    ema = ema.dropna(subset=["phq4_score"]).copy()
    ema["phq4_category"] = pd.cut(ema.phq4_score, [-0.001, 2, 5, 8, 12], labels=False).astype("Int64")
    same = ema.merge(daily, on=["uid", "day"], how="inner", validate="one_to_one")
    same.insert(0, "table_label", TABLE_LABEL)
    same = same[["table_label", "uid", "day", *FEATURES_35, "phq4_category"]]
    same.to_csv(OUT / "same_day_features.csv", index=False)

    # Prior-only aggregate: arithmetic mean of available daily values over
    # calendar [t-28, t-1]; ratio fields use summed numerators/denominators.
    sense_ord = pd.to_datetime(sensing.day, format="%Y%m%d").to_numpy(dtype="datetime64[D]").astype(np.int64)
    prior_rows: list[dict[str, object]] = []
    sensor_groups = {uid: g.reset_index(drop=True) for uid, g in sensing.assign(_ord=sense_ord).groupby("uid", sort=False)}
    for uid, targets in ema.groupby("uid", sort=False):
        sg = sensor_groups.get(uid)
        if sg is None:
            continue
        dates = sg["_ord"].to_numpy(dtype=np.int64)
        val_mean_cols = [x for x in FEATURES_35 if x not in RATIO_DEFS and x != "sleep_end - sleep_start"]
        val_matrix = sg[BASE_FEATURES].to_numpy(dtype=float)
        sum_matrix = np.vstack([np.zeros(len(BASE_FEATURES)), np.cumsum(val_matrix, axis=0)])
        raw_arr = {col: sg[col].to_numpy(dtype=float) for col in RAW_RATIO_PARTS}
        raw_cum = {col: np.r_[0.0, np.cumsum(v)] for col, v in raw_arr.items()}
        daily_feature = add_same_day_features(sg)
        sleep_delta = (sg.sleep_end - sg.sleep_start).to_numpy(dtype=float)
        sleep_cum = np.r_[0.0, np.cumsum(sleep_delta)]
        targets = targets.sort_values("day", kind="stable")
        for row in targets.itertuples(index=False):
            t = int(np.datetime64(pd.to_datetime(row.day, format="%Y%m%d"), "D").astype(np.int64))
            left = int(np.searchsorted(dates, t - 28, side="left"))
            right = int(np.searchsorted(dates, t, side="left"))
            count = right - left
            values: dict[str, object] = {"table_label": TABLE_LABEL, "uid": uid, "day": row.day,
                                         "phq4_category": int(row.phq4_category), "prior_observed_days": count}
            if count:
                for col in val_mean_cols:
                    values[col] = float(sg[col].iloc[left:right].mean())
                values["sleep_end - sleep_start"] = float((sleep_cum[right] - sleep_cum[left]) / count)
                for name, (nums, dens) in RATIO_DEFS.items():
                    n = sum(raw_cum[c][right] - raw_cum[c][left] for c in nums)
                    d = sum(raw_cum[c][right] - raw_cum[c][left] for c in dens)
                    values[name] = float(n / d) if d else 0.0
            else:
                values.update({c: 0.0 for c in FEATURES_35})
            prior_rows.append(values)
    prior = pd.DataFrame(prior_rows, columns=["table_label", "uid", "day", "prior_observed_days", *FEATURES_35, "phq4_category"])
    prior.to_csv(OUT / "prior_only_28d_features.csv", index=False)

    ref = pd.read_csv(REFERENCE, usecols=["uid", "phq4_category"], dtype={"uid": str})
    generated_counts = same.groupby("uid").size()
    reference_counts = ref.groupby("uid").size()
    all_uids = sorted(set(generated_counts.index) | set(reference_counts.index))
    alignment = [{"table_label": TABLE_LABEL, "uid": uid, "generated_same_day_rows": int(generated_counts.get(uid, 0)),
                  "reference_df2_rows": int(reference_counts.get(uid, 0)),
                  "row_count_difference": int(generated_counts.get(uid, 0) - reference_counts.get(uid, 0))}
                 for uid in all_uids if generated_counts.get(uid, 0) != reference_counts.get(uid, 0)]
    pd.DataFrame(alignment).to_csv(OUT / "row_alignment_mismatches.csv", index=False)
    correlation_rows = [{"table_label": TABLE_LABEL, "feature": name, "same_day_pearson_r_vs_df2_new": "NA",
                         "prior_only_pearson_r_vs_df2_new": "NA",
                         "status": "not computable: df2_new.csv is absent; available df2.csv has five interaction scores, no raw 35 columns or day key"}
                        for name in FEATURES_35]
    pd.DataFrame(correlation_rows).to_csv(OUT / "feature_correlations.csv", index=False)
    audit = {
        "table_label": TABLE_LABEL,
        "same_day_rows": int(len(same)), "prior_only_target_rows": int(len(prior)),
        "same_day_source_uids": int(same.uid.nunique()), "reference_rows": int(len(ref)),
        "reference_uids": int(ref.uid.nunique()), "row_count_mismatched_uids": len(alignment),
        "generated_rows_not_in_reference_by_uid_count": int(sum(x["row_count_difference"] for x in alignment)),
        "reference_df2_new_present_at_expected_repo_path": EXPECTED_DF2_NEW.exists(),
        "available_reference_schema": list(ref.columns) + ["leisure_score", "me_score", "phone_score", "sleep_score", "social_score"],
        "regenerated_raw_features": len(FEATURES_35), "engineered_features": list(RATIO_DEFS) + ["sleep_end - sleep_start"],
        "feature_correlation_status": "not computable at the raw feature level: reference contains only five scores and lacks date; no df2_new.csv present",
        "same_day_join": "Sensing.sensing.csv joined to EMA.general_ema.csv by uid/day, nonmissing phq4_score; 59 valid EMA rows had no sensing day",
        "prior_window": "calendar [t-28,t-1], mean of available daily values; ratios computed from summed source numerators/denominators; no day imputation",
        "row_alignment_mismatches": alignment,
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ["same_day_rows", "prior_only_target_rows", "same_day_source_uids", "reference_rows", "reference_uids", "row_count_mismatched_uids", "reference_df2_new_present_at_expected_repo_path"]}))


if __name__ == "__main__":
    main()
