# Stage I preregistration (amended before Version B run)

**Label every Stage I table:** “regenerated pipeline; not verified identical to I-HOPE's precomputed scores; I-HOPE protocol reproduction; NOT unseen-participant generalization.” Keep these results separate from Stage R and unseen-participant CES v3 results.

## Baseline and population

“I-HOPE original” for Stage I is the five-score pipeline regenerated from raw CES in commit `364f7c0`; it is not the read-only `df2.csv` Stage R run. Stage R will never be pooled with Stage I. All Stage I comparisons use the same 121 regenerated-pipeline participants, the same 26,876 target rows, and the same per-student `KFold(10, shuffle=True, random_state=42)` validation folds as regenerated Version A. Lock rows by `uid, day`; stop without running if the row keys or fold memberships do not match exactly.

## Version B baseline (the only run authorized in the current step)

Use the regenerated Version A per-student MLP and fold assignments. Change only:

1. For each fold, compute the population mean threshold for each mapped feature from the outer-training rows pooled across the fixed 121 students. For every row, initialize each interaction score by counting mapped feature values strictly above these training-only thresholds. Fit a 100-tree NumPy RF regressor per student and interaction label on that student's outer-training rows to predict the initialized score. Average feature importances across students to obtain fold-specific NWFI weights. Fit each fold's global MinMax scaler on the union of mapped features in outer-training rows only. Apply these fixed fold statistics to that fold's held-out rows; never use held-out features or labels to estimate thresholds, RF weights, or scaling extrema.
2. Replace same-day sensing with calendar history `[t-28,t-1]`. Aggregate each ordinary raw feature as the arithmetic mean over observed daily rows in that window. Recompute every ratio from the sum of its numerator columns divided by the sum of its denominator columns over those same daily rows (zero if the summed denominator is zero). Aggregate `sleep_end - sleep_start` as the arithmetic mean of daily differences. If no sensing days are observed, set the feature values to zero. This is the aggregation already used for `prior_only_28d_features.csv`.
3. Report the single out-of-fold prediction for every row across all ten folds; do not select or average best folds for primary metrics.

Keep the regenerated Version A MLP architecture, optimizer, learning rate, batch size, 50 epochs, fold assignment, and notebook-style best-validation-epoch checkpoint behavior unchanged. Version B has no model or score tuning.

## Outcomes and inference

Primary metrics are all-fold pooled accuracy and balanced accuracy. Report 95% participant-cluster-bootstrap CIs from 1,000 resamples with replacement, seed 42. Keep all rows for a sampled participant together; calculate each metric from the pooled confusion counts. For the paired difference A minus B, use the same sampled participant IDs in each replicate. Report majority accuracy, macro-F1, per-class recall, class counts, and the notebook-style best-fold mean as secondary metrics; the best-fold mean is secondary only.

Version A values are frozen from the regenerated raw-CES results at commit `364f7c0`. Do not recompute or pool them with Stage R. Compare only rows and fold memberships that match exactly.

## Fixed later improvement list (not run in this step)

The only preregistered improvements remain: (1) raw 35 features plus causal personal-deviation features; (2) compact four-class TAST on prior-only windows; (3) equal-probability averaging of improvements 1, 2, and the regenerated original model. These are not part of the current Version B run.

## Stop rules

Stop and audit before reporting if Version B pooled accuracy is above 0.97, or if Version B accuracy is within 0.005 of Version A despite removal of same-day features. Also stop if exact row or fold identity fails. Do not run Version C or any improvement in the current step.
