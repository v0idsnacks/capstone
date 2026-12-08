"""Version B: fold-local I-HOPE scores from strictly prior-only 28-day inputs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from rebuild_scores import MAPS, SCORE_COLUMNS, UNION_FEATURES
from regen_features_audit import FEATURES_35
from run_ihope import (
    FOLDS, FOLD_SEED, LABEL, MIN_ROWS, TABLE_LABEL as _OLD_LABEL,
    kfold_indices, metrics, numpy_rf_importances, run_fold,
)


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/ces_v3/ihope_matched"
VERSION_A = BASE / "regenerated"
SCORES_A = VERSION_A / "regenerated_scores.csv"
A_MLP = VERSION_A / "mlp"
PRIOR = BASE / "feature_audit/prior_only_28d_features.csv"
OUT = BASE / "version_b"
RF_CACHE = OUT / "fold_rf"
STUDENT_OUT = OUT / "students"
LABEL_TEXT = "regenerated pipeline; not verified identical to I-HOPE's precomputed scores; I-HOPE protocol reproduction; NOT unseen-participant generalization."
N_TREES = 100
SEED = 42
BOOTSTRAPS = 1000


def sha_inputs() -> str:
    h = hashlib.sha256()
    for p in (SCORES_A, PRIOR):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def paired_inputs() -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[tuple[np.ndarray, np.ndarray]]], dict[str, dict]]:
    a = pd.read_csv(SCORES_A, dtype={"uid": str, "day": str}, low_memory=False)
    p = pd.read_csv(PRIOR, dtype={"uid": str, "day": str}, low_memory=False)
    a["day"] = a.day.str.replace(r"\.0$", "", regex=True).str.zfill(8)
    p["day"] = p.day.str.replace(r"\.0$", "", regex=True).str.zfill(8)
    if a.duplicated(["uid", "day"]).any() or p.duplicated(["uid", "day"]).any():
        raise ValueError("Duplicate uid/day target rows prevent exact A/B pairing")
    eligible = sorted(x.stem for x in (A_MLP / "students").glob("*.json"))
    a = a[a.uid.isin(eligible)].copy()
    p = p[p.uid.isin(eligible)].copy()
    if len(a) != 26876:
        raise ValueError(f"Unexpected regenerated Version A row count: {len(a)}")
    raw: dict[str, np.ndarray] = {}
    y: dict[str, np.ndarray] = {}
    a_groups: dict[str, pd.DataFrame] = {}
    for uid in eligible:
        ga = a[a.uid == uid].reset_index(drop=True)
        gp = p[p.uid == uid]
        if len(ga) < MIN_ROWS:
            raise ValueError(f"Version A participant {uid} below the frozen eligibility filter")
        prior_by_day = gp.set_index("day")
        if not prior_by_day.index.is_unique:
            raise ValueError(f"Duplicate prior-only uid/day rows for {uid}")
        if not ga.day.isin(prior_by_day.index).all():
            missing = ga.loc[~ga.day.isin(prior_by_day.index), "day"].head(3).tolist()
            raise ValueError(f"Prior-only rows missing for {uid}: {missing}")
        aligned = prior_by_day.loc[ga.day]
        yy = ga.phq4_category.to_numpy(dtype=np.int64)
        yy_prior = aligned.phq4_category.to_numpy(dtype=np.int64)
        if not np.array_equal(yy, yy_prior):
            raise ValueError(f"Label mismatch for {uid}")
        raw[uid] = aligned[FEATURES_35].to_numpy(dtype=np.float64)
        y[uid] = yy
        a_groups[uid] = ga
    if sum(map(len, y.values())) != 26876:
        raise ValueError("The 121 participants do not contain the frozen 26,876 rows")

    folds: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    a_results: dict[str, dict] = {}
    for uid in eligible:
        split = kfold_indices(len(y[uid]))
        old = json.loads((A_MLP / "students" / f"{uid}.json").read_text(encoding="utf-8"))
        if len(old["folds"]) != FOLDS:
            raise ValueError(f"Version A fold count differs for {uid}")
        for fi, (tr, va) in enumerate(split):
            if old["folds"][fi]["row_indices"] != va.tolist():
                raise ValueError(f"Version A fold assignment mismatch for {uid}, fold {fi + 1}")
            if old["folds"][fi]["y_true"] != y[uid][va].tolist():
                raise ValueError(f"Version A fold labels mismatch for {uid}, fold {fi + 1}")
        folds[uid] = split
        a_results[uid] = old
    return eligible, raw, y, folds, a_results


def fold_training_stats(fold: int, eligible: list[str], raw: dict[str, np.ndarray],
                        y: dict[str, np.ndarray], folds: dict[str, list[tuple[np.ndarray, np.ndarray]]],
                        input_hash: str) -> dict[str, Any]:
    cache_dir = RF_CACHE / f"fold_{fold + 1:02d}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_indices = {uid: folds[uid][fold][0] for uid in eligible}
    train_all = np.concatenate([raw[uid][train_indices[uid]] for uid in eligible], axis=0)
    thresholds = train_all.mean(axis=0)
    minima = train_all.min(axis=0)
    maxima = train_all.max(axis=0)
    scales = maxima - minima
    scales[scales == 0] = 1.0

    for ix, uid in enumerate(eligible, 1):
        path = cache_dir / f"{uid}.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("input_sha256") == input_hash and cached.get("n_train") == len(train_indices[uid]):
                continue
        tr = train_indices[uid]
        labels: dict[str, dict[str, list[float]]] = {}
        for label, cols in MAPS.items():
            ci = [FEATURES_35.index(c) for c in cols]
            X = raw[uid][tr][:, ci]
            init = (X > thresholds[ci]).sum(axis=1).astype(np.int16)
            mu = X.mean(axis=0)
            sd = X.std(axis=0, ddof=0)
            sd[sd == 0] = 1.0
            Z = (X - mu) / sd
            imp = numpy_rf_importances(Z, init, n_estimators=N_TREES, seed=SEED)
            labels[label] = {"features": cols, "importances": imp.astype(float).tolist()}
        save_json(path, {"table_label": LABEL_TEXT, "input_sha256": input_hash,
                         "uid": uid, "fold": fold + 1, "n_train": int(len(tr)),
                         "train_row_indices": tr.tolist(), "labels": labels})
        if ix % 20 == 0 or ix == len(eligible):
            save_json(OUT / "rf_progress.json", {"table_label": LABEL_TEXT,
                "input_sha256": input_hash, "fold": fold + 1,
                "completed_participants_in_fold": ix, "total_participants": len(eligible)})

    nwfi: dict[str, dict[str, float]] = {}
    for label, cols in MAPS.items():
        arrays = [json.loads((cache_dir / f"{uid}.json").read_text(encoding="utf-8"))["labels"][label]["importances"]
                  for uid in eligible]
        means = np.mean(np.asarray(arrays, dtype=float), axis=0)
        nwfi[label] = {c: float(w) for c, w in zip(cols, means)}
    stats = {"table_label": LABEL_TEXT, "input_sha256": input_hash, "fold": fold + 1,
             "outer_training_rows": int(len(train_all)), "outer_training_participants": len(eligible),
             "threshold_population_means": {c: float(v) for c, v in zip(FEATURES_35, thresholds)},
             "minmax_min": {c: float(v) for c, v in zip(FEATURES_35, minima)},
             "minmax_max": {c: float(v) for c, v in zip(FEATURES_35, maxima)},
             "nwfi": nwfi, "rf_estimators": N_TREES}
    save_json(OUT / f"fold_{fold + 1:02d}_stats.json", stats)
    return stats


def score_matrix(X: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    mins = np.asarray([stats["minmax_min"][c] for c in FEATURES_35])
    maxs = np.asarray([stats["minmax_max"][c] for c in FEATURES_35])
    scale = maxs - mins
    scale[scale == 0] = 1.0
    scaled = (X - mins) / scale
    out = {}
    for label, score_col in zip(MAPS, SCORE_COLUMNS):
        ci = [FEATURES_35.index(c) for c in MAPS[label]]
        w = np.asarray([stats["nwfi"][label][c] for c in MAPS[label]], dtype=float)
        out[score_col] = scaled[:, ci] @ w
    # Match Stage R's classifier input column order.
    return np.column_stack([out[c] for c in ("phone_score", "sleep_score", "leisure_score", "social_score", "me_score")])


def metrics_from_students(per_uid: dict[str, dict]) -> tuple[np.ndarray, dict[str, Any]]:
    cm = np.zeros((4, 4), dtype=np.int64)
    for d in per_uid.values():
        cm += np.asarray(d["metrics_all_folds"]["confusion_matrix"], dtype=np.int64)
    return cm, metrics(cm)


def bootstrap_ci(a_cm: dict[str, np.ndarray], b_cm: dict[str, np.ndarray], seed: int = 42) -> dict[str, Any]:
    uids = sorted(a_cm)
    rng = np.random.RandomState(seed)
    n = len(uids)
    draws = {k: [] for k in ("a_accuracy", "b_accuracy", "a_balanced_accuracy", "b_balanced_accuracy",
                             "accuracy_a_minus_b", "balanced_accuracy_a_minus_b")}
    for _ in range(BOOTSTRAPS):
        pick = rng.randint(0, n, size=n)
        ca = sum((a_cm[uids[i]] for i in pick), np.zeros((4, 4), dtype=np.int64))
        cb = sum((b_cm[uids[i]] for i in pick), np.zeros((4, 4), dtype=np.int64))
        ma, mb = metrics(ca), metrics(cb)
        draws["a_accuracy"].append(ma["accuracy"])
        draws["b_accuracy"].append(mb["accuracy"])
        draws["a_balanced_accuracy"].append(ma["balanced_accuracy"])
        draws["b_balanced_accuracy"].append(mb["balanced_accuracy"])
        draws["accuracy_a_minus_b"].append(ma["accuracy"] - mb["accuracy"])
        draws["balanced_accuracy_a_minus_b"].append(ma["balanced_accuracy"] - mb["balanced_accuracy"])
    return {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] for k, v in draws.items()}


def main() -> None:
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    STUDENT_OUT.mkdir(parents=True, exist_ok=True)
    RF_CACHE.mkdir(parents=True, exist_ok=True)
    eligible, raw, y, folds, a_results = paired_inputs()
    ihash = sha_inputs()

    stats_by_fold = []
    for fold in range(FOLDS):
        stats_path = OUT / f"fold_{fold + 1:02d}_stats.json"
        if stats_path.exists():
            st = json.loads(stats_path.read_text(encoding="utf-8"))
            if st.get("input_sha256") == ihash:
                stats_by_fold.append(st)
                continue
        stats_by_fold.append(fold_training_stats(fold, eligible, raw, y, folds, ihash))

    b_results: dict[str, dict] = {}
    for ix, uid in enumerate(eligible, 1):
        path = STUDENT_OUT / f"{uid}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("input_sha256") == ihash and len(old.get("folds", [])) == FOLDS:
                b_results[uid] = old
                continue
        folds_out = []
        for fold in range(FOLDS):
            tr, va = folds[uid][fold]
            Xscores = score_matrix(raw[uid], stats_by_fold[fold])
            one = run_fold(uid, fold + 1, Xscores, y[uid], tr, va)
            folds_out.append(one)
        all_true = np.concatenate([np.asarray(f["y_true"], dtype=int) for f in folds_out])
        all_pred = np.concatenate([np.asarray(f["y_pred"], dtype=int) for f in folds_out])
        d = {"table_label": LABEL_TEXT, "input_sha256": ihash, "uid": uid,
             "n_rows": int(len(y[uid])), "metrics_all_folds": metrics(_cm(all_true, all_pred)),
             "notebook_best_fold_accuracy": float(max(f["checkpoint_validation_accuracy"] for f in folds_out)),
             "folds": folds_out}
        save_json(path, d)
        b_results[uid] = d
        if ix % 10 == 0 or ix == len(eligible):
            save_json(OUT / "per_student_progress.json", {
                "table_label": LABEL_TEXT, "input_sha256": ihash,
                "completed_students": ix, "total_students": len(eligible)})
            print(f"completed Version B students {ix}/{len(eligible)}", flush=True)

    a_cm_by_uid = {u: np.asarray(a_results[u]["metrics_all_folds"]["confusion_matrix"], dtype=np.int64)
                   for u in eligible}
    b_cm_by_uid = {u: np.asarray(b_results[u]["metrics_all_folds"]["confusion_matrix"], dtype=np.int64)
                   for u in eligible}
    _, metric_a = metrics_from_students({u: a_results[u] for u in eligible})
    _, metric_b = metrics_from_students(b_results)
    ci = bootstrap_ci(a_cm_by_uid, b_cm_by_uid)
    best_a = float(np.mean([a_results[u]["notebook_best_fold_accuracy"] for u in eligible]))
    best_b = float(np.mean([b_results[u]["notebook_best_fold_accuracy"] for u in eligible]))
    diff = {"accuracy": metric_a["accuracy"] - metric_b["accuracy"],
            "balanced_accuracy": metric_a["balanced_accuracy"] - metric_b["balanced_accuracy"]}
    tripwire = metric_b["accuracy"] > 0.97 or abs(metric_a["accuracy"] - metric_b["accuracy"]) <= 0.005
    summary = {
        "table_label": LABEL_TEXT, "status": "TRIPWIRE: audit required before reporting" if tripwire else "complete",
        "protocol": "Version B; same regenerated Version A rows/folds; prior-only [t-28,t-1]; fold-local population thresholds, NWFI, and MinMax scaling",
        "n_students": len(eligible), "n_rows": int(sum(len(v) for v in y.values())),
        "bootstrap": {"cluster": "participant", "replicates": BOOTSTRAPS, "seed": 42, "ci": "percentile 95%"},
        "version_a": {"metrics": metric_a, "best_fold_mean": best_a,
                      "accuracy_ci": ci["a_accuracy"], "balanced_accuracy_ci": ci["a_balanced_accuracy"]},
        "version_b": {"metrics": metric_b, "best_fold_mean": best_b,
                      "accuracy_ci": ci["b_accuracy"], "balanced_accuracy_ci": ci["b_balanced_accuracy"]},
        "paired_difference_a_minus_b": {"point": diff,
            "accuracy_ci": ci["accuracy_a_minus_b"], "balanced_accuracy_ci": ci["balanced_accuracy_a_minus_b"]},
        "tripwire_fired": tripwire,
    }
    save_json(OUT / "summary.json", summary)
    rows = []
    for version, m, bmean, aci, bci in [
        ("Version A", metric_a, best_a, ci["a_accuracy"], ci["a_balanced_accuracy"]),
        ("Version B", metric_b, best_b, ci["b_accuracy"], ci["b_balanced_accuracy"])]:
        rows.append({"table_label": LABEL_TEXT, "result": version,
            "pooled_accuracy": m["accuracy"], "accuracy_ci95": aci,
            "majority_accuracy": m["majority_class_accuracy"],
            "balanced_accuracy": m["balanced_accuracy"], "balanced_accuracy_ci95": bci,
            "macro_f1": m["macro_f1"], "per_class_recall": m["per_class_recall"],
            "class_counts": m["class_counts"], "best_fold_mean_secondary": bmean})
    rows.append({"table_label": LABEL_TEXT, "result": "A minus B (paired)",
        "pooled_accuracy": diff["accuracy"], "accuracy_ci95": ci["accuracy_a_minus_b"],
        "majority_accuracy": "NA", "balanced_accuracy": diff["balanced_accuracy"],
        "balanced_accuracy_ci95": ci["balanced_accuracy_a_minus_b"], "macro_f1": "NA",
        "per_class_recall": "NA", "class_counts": "NA", "best_fold_mean_secondary": "NA"})
    write_csv(OUT / "comparison.csv", rows)
    if tripwire:
        audit = {
            "table_label": LABEL_TEXT, "tripwire": summary["status"],
            "accuracy_a": metric_a["accuracy"], "accuracy_b": metric_b["accuracy"],
            "accuracy_difference_abs": abs(metric_a["accuracy"] - metric_b["accuracy"]),
            "rows_and_folds_gate": "passed before training: same uid/day keys, labels, and every A test-fold row index",
            "prior_window_gate": "B consumed the previously generated [t-28,t-1] table; its manifest records means over observed days and sum-ratios",
            "fold_statistics": [f"fold_{k + 1:02d}_stats.json" for k in range(FOLDS)],
            "audit_required": "review training-only thresholds, MinMax extrema, RF cache training indices, and prior-window provenance before sharing ordinary results",
        }
        save_json(OUT / "tripwire_audit_required.json", audit)
        print(json.dumps({"status": summary["status"], "accuracy_a": metric_a["accuracy"],
                          "accuracy_b": metric_b["accuracy"], "abs_difference": abs(diff["accuracy"])}))
    else:
        print(json.dumps({"status": "complete", "accuracy_a": metric_a["accuracy"],
                          "accuracy_b": metric_b["accuracy"], "balanced_accuracy_b": metric_b["balanced_accuracy"],
                          "best_fold_mean_a": best_a, "best_fold_mean_b": best_b}))


def _cm(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (y.astype(int), pred.astype(int)), 1)
    return cm


if __name__ == "__main__":
    main()
