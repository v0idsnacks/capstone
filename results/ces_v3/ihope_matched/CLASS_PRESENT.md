# Per-student metrics over present test classes

**I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.**

Primary pooled headline is unchanged: all-fold pooled accuracy **0.7838**, balanced accuracy **0.5876** (26,867 predictions). Present-class participant metrics aggregate each student's out-of-fold predictions, then calculate balanced accuracy and macro-F1 only over classes present in that student's held-out labels.

| Result (table label: I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.) | Students | Balanced accuracy | Macro-F1 | All 4 classes present |
|---|---:|---:|---:|---:|
| Mean per-student, classes present only | 121 | 0.4532 | 0.4546 | 55 of 121 |
| Pooled, all folds (primary headline; all 4 classes present) | 121 | 0.5876 | 0.6270 | Yes |

Full per-student values and present class IDs are in `per_student_present_class_metrics.csv`.
