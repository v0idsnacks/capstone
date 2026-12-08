"""Run Stage R's per-student MLP on NumPy-RF regenerated I-HOPE scores."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from run_ihope import (
    FEATURES, LABEL, MIN_ROWS, OUT as STAGE_R_OUT, TABLE_LABEL,
    kfold_indices, metrics, process_student, read_table,
)


ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "results/ces_v3/ihope_matched/regenerated/regenerated_scores.csv"
OUT = ROOT / "results/ces_v3/ihope_matched/regenerated/mlp"
STUDENTS = OUT / "students"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def main() -> None:
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    STUDENTS.mkdir(parents=True, exist_ok=True)
    groups, digest = read_table(INPUT)
    eligible = sorted([(uid, X, y) for uid, (X, y) in groups.items() if len(y) >= MIN_ROWS], key=lambda z: z[0])
    rows = []
    for i, (uid, X, y) in enumerate(eligible, 1):
        result = process_student(uid, X, y, digest, STUDENTS / f"{uid}.json")
        m = result["metrics_all_folds"]
        rows.append({"table_label": TABLE_LABEL, "uid": uid, "n_rows": len(y),
                     "accuracy": m["accuracy"], "majority_class_accuracy": m["majority_class_accuracy"],
                     "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
                     "per_class_recall": m["per_class_recall"], "class_counts": m["class_counts"],
                     "notebook_best_fold_accuracy": result["notebook_best_fold_accuracy"]})
        (OUT / "per_student_progress.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        if i % 10 == 0 or i == len(eligible):
            print(f"completed regenerated-score MLP {i}/{len(eligible)}", flush=True)

    pooled_cm = np.zeros((4, 4), dtype=np.int64)
    for uid, _, _ in eligible:
        result = json.loads((STUDENTS / f"{uid}.json").read_text(encoding="utf-8"))
        pooled_cm += np.asarray(result["metrics_all_folds"]["confusion_matrix"], dtype=np.int64)
    pooled = metrics(pooled_cm)
    stage_r = json.loads((STAGE_R_OUT / "summary.json").read_text(encoding="utf-8"))
    summary = {
        "table_label": TABLE_LABEL,
        "protocol": "Stage R shuffled within-student KFold(10, shuffle=True, random_state=42); same per-student MLP settings",
        "input_sha256": digest,
        "input_rows": int(sum(len(y) for _, (_, y) in groups.items())),
        "input_uids": len(groups), "eligible_students_ge160": len(eligible),
        "eligible_rows": int(sum(len(y) for _, _, y in eligible)),
        "pooled_all_folds": pooled,
        "notebook_mean_best_fold_per_student": float(np.mean([r["notebook_best_fold_accuracy"] for r in rows])),
        "stage_r_df2_reference": {
            "rows": 35116, "eligible_students": len(stage_r["per_student"]),
            "eligible_rows": sum(s["n_rows"] for s in stage_r["per_student"]),
            "pooled_accuracy": stage_r["pooled_all_rows_all_folds"]["accuracy"],
            "best_fold_mean": stage_r["notebook_mean_best_fold_per_student"],
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(OUT / "per_student_metrics.csv", rows)
    write_csv(OUT / "pooled_metrics.csv", [{"table_label": TABLE_LABEL, **pooled,
        "notebook_mean_best_fold_per_student": summary["notebook_mean_best_fold_per_student"]}])
    print(json.dumps({"eligible_students": len(eligible), "eligible_rows": summary["eligible_rows"],
                      "pooled_accuracy": pooled["accuracy"], "balanced_accuracy": pooled["balanced_accuracy"],
                      "best_fold_mean": summary["notebook_mean_best_fold_per_student"]}))


if __name__ == "__main__":
    main()
