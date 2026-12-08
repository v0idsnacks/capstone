# Stage R results

**I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.**

Version A used the checked-in, already-derived `df2.csv`, 121 students with at least 160 rows (26,867 rows total), shuffled within-student 10-fold CV (seed 42), and the notebook's best-validation-epoch checkpointing. The all-fold rows below give every observation one held-out prediction. Recalls and counts are class ordered 0 normal, 1 mild, 2 moderate, 3 severe.

| Result (table label: I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.) | Accuracy | Majority accuracy | Balanced accuracy | Macro-F1 | Per-class recall [0,1,2,3] | Class counts [0,1,2,3] |
|---|---:|---:|---:|---:|---|---|
| Pooled, all folds (26,867 rows) | 0.7838 | 0.6287 | 0.5876 | 0.6270 | [0.9245, 0.6136, 0.3395, 0.4726] | [16,891, 6,993, 1,944, 1,039] |
| Mean per student, all folds (121 students) | 0.7746 | 0.6940 | 0.3382 | 0.3386 | [0.7791, 0.4266, 0.1003, 0.0468] | mean [139.60, 57.79, 16.07, 8.59] |
| Notebook-style mean best fold per student | 0.8806 | — | — | — | — | — |
| Notebook reference supplied for comparison | 0.8783 | — | — | — | — | — |
| Paper reference supplied for comparison | 0.9100 | — | — | — | — | — |

The notebook-style mean is 0.0023 above 0.8783. This small gap is consistent with the port differences: PyTorch rather than TensorFlow, a fixed per-student/fold model seed absent from the notebook, and using the checked-in derived `df2.csv` because the notebook's original `df2_new.csv` path is unavailable. Thus this is a close protocol reproduction, not a bit-exact rerun. Best-fold selection also produces an accuracy about 0.0968 above the pooled all-fold accuracy, as expected from selecting each student's maximum validation fold.

Per-student all-fold metrics, recalls, class counts, and notebook-style best-fold accuracy are in `per_student_metrics.csv`. Fold predictions and probabilities are retained in `students/<uid>.json`; the run can resume from those files. Run settings and input hash are in `run_manifest.json`.
