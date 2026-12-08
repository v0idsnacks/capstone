# Stage I preregistration (fixed before any Stage I run)

**All result tables must be labeled:** “I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.” These results remain separate from unseen-participant CES v3 tables.

No Stage I model has been run. Stage I execution is gated on resolving the row/date mapping described in `feature_audit/AUDIT.md` so the Stage R and regenerated feature rows can use identical targets and folds. This preregistration does not authorize execution by itself.

## Confirmatory question and outcomes

Compare the frozen Stage R I-HOPE reproduction with the following fixed improvements on the same Stage R participants and the same outer test observations wherever a one-to-one `uid/day` mapping is available. The primary outcomes are all-fold pooled accuracy and balanced accuracy. For every candidate and protocol, report the point estimate, participant-cluster-bootstrap 95% CI, and paired difference from the original I-HOPE protocol. The Stage R Version A result is the primary anchor; under Versions B and C, also report paired differences against the original I-HOPE model run under that same protocol. The notebook-style mean best-fold accuracy is secondary only.

Bootstrap: 10,000 participant-level resamples with replacement, seed 42. Resample participant IDs, carry all that participant's held-out rows together, pool the confusion counts per replicate, then calculate accuracy and balanced accuracy. Use percentile 2.5th and 97.5th bounds. For paired differences, use the same sampled IDs for both methods in each replicate.

## Fixed evaluation protocols

- **Version A:** Stage R protocol: globally prepared thresholds/scaling/RF score weights before CV, same-day sensing, and shuffled within-person 10-fold KFold with seed 42. Stage R stored OOF predictions are the original-model anchor. Candidate models use the same outer fold assignments and choose checkpoints only from a 20% inner validation subset drawn from outer-training rows (seed 42); the outer test fold is never used for stopping.
- **Version B:** thresholds, scaling, and RF weights are fitted from each outer-training fold only; sensing for target day `t` is restricted to `[t-28,t-1]`; shuffled within-person 10-fold KFold seed 42. Checkpoints use a 20% inner validation subset of outer training only (seed 42).
- **Version C:** within each of the same Stage R participants, order target days chronologically; the first 70% of distinct target days are the training period, the final 30% are test, and the 28 calendar days before the test start are purged from training. All preprocessing and checkpoint selection use training days only; use a 20% latest-in-training validation block, with the same 28-day gap before it. No test-period labels are used for selection.

The participant set is fixed to the 121 Stage R participants with at least 160 Stage R rows. A run may proceed only if row/date identity can be established and the same participant test observations can be represented in each comparison. If any required participant cannot be mapped, report the matched subset and stop for approval before changing the preregistered population or folds.

## Fixed improvement list (three; no post-result additions or tuning)

1. **35 raw features + causal personal deviations.** Replace the five hand scores with the 35 notebook features plus 35 deviation channels. Under A, use same-day value `x_t` and its deviation from the median of observed days `[t-28,t-1]`, divided by that window's MAD (floor scale at 1; require 7 observed prior days, otherwise deviation is 0). Under B/C, aggregate only the 28 daily rows `[t-28,t-1]`: arithmetic mean of each raw feature and arithmetic mean of each day’s deviation from the median/MAD of earlier observed days within that same 28-day window; require 7 earlier observations, otherwise deviation is 0. MLP: 3×64 ReLU, 4-way softmax, Adam lr 0.01, cross-entropy, batch 8, max 50 epochs; retain the epoch with greatest inner-validation accuracy, earliest epoch wins ties.
2. **Compact four-class TAST on prior-only windows.** Input is 28×35 daily features from `[t-28,t-1]`, with the fixed value/observed/delta/no-prior channels used by the existing TAST implementation. Patch size 4, `d_model=48`, 2 Transformer encoder layers, 4 heads, feed-forward width 96, dropout 0.25, attention pooling, and a four-class softmax head. AdamW lr 0.001, weight decay 0.001, batch 128, max 30 epochs; stop after 6 epochs without improvement in inner-validation macro-F1 and restore the best epoch. Input scaling is fit on the outer-training fold. TAST remains prior-only under A as an explicit property of this candidate.
3. **Equal-probability ensemble.** Arithmetic mean of the four-class probabilities from improvement 1, improvement 2, and the original I-HOPE model; choose the predicted class by maximum mean probability. No ensemble weights or thresholds are learned.

All random splits and initialization seeds are fixed to 42 (per-participant/per-fold deterministic derivations for model initialization). No hyperparameter search, feature selection, threshold tuning, or candidate-list changes after any result is inspected. Use all outer test folds for primary pooled estimates; do not select the best fold for primary reporting.

## Required audit and stopping rule

If any Version B or C pooled accuracy exceeds 0.97, stop all runs and audit leakage before proceeding. Report accuracy, majority-class accuracy, balanced accuracy, macro-F1, per-class recall, and class counts for each model/protocol; the only confirmatory outcomes are pooled accuracy and balanced accuracy with the paired cluster-bootstrap intervals described above. Any protocol deviation or unresolved row mapping blocks Stage I execution and requires a new preregistration before results are examined.
