# Version B regenerated I-HOPE baseline

**Label for this table: regenerated pipeline; not verified identical to I-HOPE's precomputed scores; I-HOPE protocol reproduction; NOT unseen-participant generalization.**

Version B uses the 121 regenerated-Version-A students, the identical 26,876 `uid/day` rows and shuffled within-student 10-fold assignments. For each fold, thresholds, per-student RF importances/NWFI, and global MinMax extrema were fitted from outer-training rows only. Stage 1 classifier scores use sensing from `[t-28,t-1]`: arithmetic mean per ordinary daily feature over observed rows, sum(numerators)/sum(denominators) for ratio features (zero for zero denominator), and arithmetic mean for the daily sleep difference. No observed days yields zero. The per-student MLP, initialization seeds, and checkpoint rule are unchanged from regenerated Version A. Primary values pool the held-out predictions from all ten folds; best-fold mean is secondary.

| Result (label above) | Pooled accuracy (95% cluster CI) | Majority accuracy | Balanced accuracy (95% cluster CI) | Macro-F1 | Per-class recall [0 normal, 1 mild, 2 moderate, 3 severe] | Class counts [0,1,2,3] | Best-fold mean (secondary) |
|---|---:|---:|---:|---:|---|---|---:|
| Version A: regenerated scores, same-day | 0.7840 [0.7596, 0.8086] | 0.6286 | 0.5911 [0.5106, 0.6382] | 0.6287 | [0.9221, 0.6194, 0.3333, 0.4894] | [16,895, 6,997, 1,944, 1,040] | 0.8820 |
| Version B: fold-local scores, prior-only | 0.8336 [0.8137, 0.8530] | 0.6286 | 0.6766 [0.6174, 0.7149] | 0.7115 | [0.9428, 0.7120, 0.4408, 0.6106] | [16,895, 6,997, 1,944, 1,040] | 0.9200 |
| Paired difference, A minus B | -0.0496 [-0.0594, -0.0406] | — | -0.0855 [-0.1131, -0.0671] | — | — | — | — |

CIs use 1,000 participant-cluster resamples with replacement (seed 42), retaining all rows per sampled participant. Paired differences use identical participant resamples. Version B is 0.0496 above Version A in pooled accuracy, so the near-equality tripwire (absolute difference ≤0.005) did not fire; B is also below the 0.97 accuracy tripwire. No audit tripwire fired.

Per-student and per-fold results are in `students/<uid>.json`; fold-specific training statistics and RF artifacts are in `fold_XX_stats.json` and `fold_rf/`. The run is resumable by rerunning `src/ces_v3/ihope_matched/run_version_b.py` against the unchanged inputs.
