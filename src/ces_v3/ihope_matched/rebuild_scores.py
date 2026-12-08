"""Rebuild I-HOPE Stage 1 interaction scores from same-day CES daily sensing.

Uses the read-only regenerated 35-feature daily table and the NumPy RF helper
from run_ihope.py. Student importance artifacts are checkpointed for resumption.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_ihope import TABLE_LABEL, numpy_rf_importances


ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "results/ces_v3/ihope_matched/feature_audit/same_day_features.csv"
OUT = ROOT / "results/ces_v3/ihope_matched/regenerated"
STUDENTS = OUT / "rf_by_student"
N_TREES = 100  # sklearn RandomForestRegressor default in the notebook
SEED = 42

MAPS = {
    "leisure": ["act_on_bike_ep_0", "act_on_foot_ep_0", "act_running_ep_0", "act_walking_ep_0",
        "audio_convo_duration_ep_0", "(call_in_num_ep_0+call_out_num_ep_0) /(call_in_duration_ep_0+call_out_duration_ep_0)",
        "loc_social_audio_voice", "loc_other_dorm_audio_voice", "loc_other_dorm_convo_duration",
        "loc_social_convo_duration", "loc_leisure_dur", "loc_workout_dur",
        "loc_home_unlock_num/loc_home_unlock_duration", "loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration"],
    "me": ["act_on_bike_ep_0", "act_on_foot_ep_0", "act_running_ep_0", "act_still_ep_0", "act_walking_ep_0",
        "loc_home_audio_voice", "loc_self_dorm_audio_voice", "loc_study_audio_voice", "loc_home_convo_duration",
        "loc_study_convo_duration", "loc_self_dorm_convo_duration", "loc_self_dorm_dur", "loc_study_dur",
        "loc_workout_dur", "loc_home_unlock_num/loc_home_unlock_duration",
        "loc_self_dorm_unlock_num/ loc_self_dorm_unlock_duration", "loc_study_unlock_num/loc_study_unlock_duration"],
    "phone": ["audio_convo_duration_ep_0", "(call_in_num_ep_0+call_out_num_ep_0) /(call_in_duration_ep_0+call_out_duration_ep_0)",
        "loc_home_audio_voice", "loc_social_audio_voice", "loc_self_dorm_audio_voice", "loc_home_convo_duration",
        "loc_self_dorm_convo_duration", "loc_home_unlock_num/loc_home_unlock_duration",
        "loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration", "loc_self_dorm_unlock_num/ loc_self_dorm_unlock_duration",
        "loc_social_unlock_num/ loc_social_unlock_duration", "loc_study_unlock_num/loc_study_unlock_duration",
        "unlock_num_ep_0/ unlock_duration_ep_0"],
    "sleep": ["loc_self_dorm_dur", "sleep_duration", "sleep_end - sleep_start", "sleep_heathkit_dur"],
    "social": ["act_on_foot_ep_0", "act_walking_ep_0", "audio_convo_duration_ep_0", "loc_food_audio_voice",
        "loc_social_audio_voice", "loc_other_dorm_audio_voice", "loc_study_audio_voice", "loc_food_convo_duration",
        "loc_other_dorm_convo_duration", "loc_social_convo_duration", "loc_study_convo_duration", "loc_leisure_dur",
        "loc_other_dorm_dur", "loc_social_dur", "loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration",
        "loc_social_unlock_num/ loc_social_unlock_duration"],
}
SCORE_COLUMNS = ["leisure_score", "me_score", "phone_score", "sleep_score", "social_score"]
UNION_FEATURES = list(dict.fromkeys(sum(MAPS.values(), [])))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    STUDENTS.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(INPUT, low_memory=False)
    frame = frame[["uid", "day", *UNION_FEATURES, "phq4_category"]]
    frame["uid"] = frame.uid.astype(str)
    # Zero-fill mirrors the preparation notebook (including engineered inputs).
    for col in set(sum(MAPS.values(), [])):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    frame["phq4_category"] = pd.to_numeric(frame.phq4_category, errors="raise").astype(int)
    digest = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    records: dict[str, dict] = {}
    groups = list(frame.groupby("uid", sort=False))
    for i, (uid, group) in enumerate(groups, 1):
        uid = str(uid)
        artifact = STUDENTS / f"{uid}.json"
        if artifact.exists():
            old = json.loads(artifact.read_text(encoding="utf-8"))
            if old.get("input_sha256") == digest and old.get("uid") == uid:
                records[uid] = old
                continue
        per_student = {"table_label": TABLE_LABEL, "uid": uid, "input_sha256": digest,
                       "n_rows": int(len(group)), "labels": {}}
        for label, cols in MAPS.items():
            X = group[cols].to_numpy(dtype=np.float64, copy=True)
            mean = X.mean(axis=0)
            scale = X.std(axis=0, ddof=0)
            scale[scale == 0] = 1.0
            Z = (X - mean) / scale
            # Notebook threshold: StandardScaler values > 0, strictly.
            initial = (Z > 0).sum(axis=1).astype(np.int16)
            importance = numpy_rf_importances(Z, initial, n_estimators=N_TREES, seed=SEED)
            per_student["labels"][label] = {
                "features": cols,
                "within_uid_mean_thresholds": mean.astype(float).tolist(),
                "initial_hand_score": initial.astype(int).tolist(),
                "rf_importances": importance.astype(float).tolist(),
            }
        artifact.write_text(json.dumps(per_student, separators=(",", ":")), encoding="utf-8")
        records[uid] = per_student
        if i % 10 == 0 or i == len(groups):
            (OUT / "rf_progress.json").write_text(json.dumps({
                "table_label": TABLE_LABEL, "input_sha256": digest,
                "completed_students": i, "total_students": len(groups),
            }, indent=2), encoding="utf-8")
            print(f"completed RF importances {i}/{len(groups)}", flush=True)

    # NWFI in executable code: per-feature RF importances averaged over UIDs.
    nwfi: dict[str, dict[str, float]] = {}
    for label, cols in MAPS.items():
        per_feature = {c: [] for c in cols}
        for uid, _group in groups:
            arr = records[str(uid)]["labels"][label]["rf_importances"]
            for c, val in zip(cols, arr):
                per_feature[c].append(float(val))
        nwfi[label] = {c: float(np.mean(vals)) for c, vals in per_feature.items()}

    all_features = UNION_FEATURES
    raw = frame[all_features].to_numpy(dtype=np.float64)
    minimum = raw.min(axis=0)
    maximum = raw.max(axis=0)
    denom = maximum - minimum
    denom[denom == 0] = 1.0  # sklearn MinMaxScaler constant-feature behavior
    scaled = (raw - minimum) / denom
    score_values = {}
    for label, score_col in zip(MAPS, SCORE_COLUMNS):
        cols = MAPS[label]
        indices = [all_features.index(c) for c in cols]
        weights = np.asarray([nwfi[label][c] for c in cols], dtype=np.float64)
        score_values[score_col] = scaled[:, indices] @ weights
    score_frame = pd.DataFrame({"table_label": TABLE_LABEL, "uid": frame.uid, "day": frame.day})
    for col in SCORE_COLUMNS:
        score_frame[col] = score_values[col]
    score_frame["phq4_category"] = frame.phq4_category
    score_frame.to_csv(OUT / "regenerated_scores.csv", index=False)
    weight_rows = []
    for label, weights in nwfi.items():
        for feature, value in weights.items():
            weight_rows.append({"table_label": TABLE_LABEL, "interaction_label": label,
                                "feature": feature, "nwfi": value})
    pd.DataFrame(weight_rows).to_csv(OUT / "nwfi_weights.csv", index=False)
    metadata = {
        "table_label": TABLE_LABEL, "input": str(INPUT.relative_to(ROOT)), "input_sha256": digest,
        "n_rows": int(len(frame)), "n_uids": len(groups), "rf_estimators": N_TREES,
        "rf_seed_per_student_and_label": SEED,
        "rf_note": "NumPy CART-bootstrap Random Forest; importance values are approximate and not bit-identical to sklearn.",
        "thresholds": "within-UID full-series mean (StandardScaler fit on all that UID's rows); score increments when z>0",
        "nwfi": "mean per-student RF impurity feature_importances_ by feature within each interaction label",
        "scoring": "global MinMaxScaler fitted over all rows and union of mapped features; score=sum(NWFI*scaled feature), no post-score normalization",
        "weights": nwfi,
        "minmax_min": {c: float(v) for c, v in zip(all_features, minimum)},
        "minmax_max": {c: float(v) for c, v in zip(all_features, maximum)},
    }
    (OUT / "score_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(score_frame), "uids": len(groups),
                      "qualifying_uids_ge160": int((frame.groupby("uid").size() >= 160).sum()),
                      "qualifying_rows": int(frame.groupby("uid").size()[frame.groupby("uid").size() >= 160].sum()),
                      "input_sha256": digest}))


if __name__ == "__main__":
    main()
