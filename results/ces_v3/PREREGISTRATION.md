# CES v3 preregistration

**Status:** Phase 0 approved. Phase 1 feature/tensor/splitter plumbing is preregistered; no v3 model has been trained and no evaluation fold has been run.
**Date:** 2026-12-08

## Phase 0 environment

Python 3.11.18; PyTorch 2.13.0+cu132; CUDA runtime 13.2; CUDA available with NVIDIA GeForce RTX 3050 Laptop GPU. NumPy and pandas are installed. scikit-learn and SciPy are not installed; Phase 0 uses neither.

## Scope and recovery decision

The workspace and `D:\Project` were searched read-only for `archives/CES_current_approach_2026-12-07.zip`, root Git history/stash/reflog, `src/ces_experiment.py`, and filename-pattern backups under `D:\Project`. None was found. The workspace initially had no root `.git`; the I-HOPE and GLOBEM clones are separate repositories and are not recovery sources. The user approved a new feature set named `raw_daily_v3`. The old 29-feature runner/manifest is lost; v3 will not call this set raw29 or claim an exact old-baseline comparison. Historical metrics are excluded from v3 result tables.

## Frozen tasks and labels

- **Primary:** binary outcome `PHQ-4 total >= 3`.
- **Secondary:** binary outcome `PHQ-4 total >= 6`.
- **Regression:** PHQ-4 total score; report Spearman correlation and MAE against a train-participant mean predictor.
- **Diagnostic only:** four classes 0-3, 4-6, 7-9, 10-12.
- Input history for survey day `t`: sensing dates in `[t-28, t-1]`; survey-day/future sensing are prohibited.
- Personal baseline uses only sensing dates `<= t-29`; at least 14 valid baseline days are required for a window to enter the primary deviation analysis. Fewer than 14 yields `cold_start`, excluded from primary and counted/reported separately.

### Source and meaning of PHQ-4 cutoffs

The PHQ-4 paper defines composite total-score bands as normal (0-2), mild (3-5), moderate (6-8), and severe (9-12): Kroenke et al., "An Ultra-Brief Screening Scale for Anxiety and Depression: The PHQ-4," *Psychosomatics* 50(6), 613-621 (2009), [publisher DOI](https://doi.org/10.1016/S0033-3182(09)70864-3). Thus `>=3` means mild-or-higher and `>=6` means moderate-or-higher PHQ-4 psychological distress. These are category-derived screening labels, not a clinical diagnosis or depression-specific PHQ-4 outcome; the PHQ-4 combines anxiety and depression items.

## Frozen feature set: `raw_daily_v3`

Construction is documentation/schema-only and was fixed without examining PHQ-4 labels or model results. Start with the Daily Data Dictionary in source row order; retain every variable with `Time Period = full day` that is present in `sensing.csv` or `steps.csv`; exclude `uid`, `day`, and static `is_ios`. This yields 88 ordered daily measures (87 from `sensing.csv`, 1 from `steps.csv`). The daily feature table is the outer join of those source tables on participant/date; step-only dates are retained for `step_ep_0`. No dataset-global coverage threshold is used. Platform availability is retained as dictionary metadata; missingness is modeled in its own block. Within each outer fold, detect and drop any constant or all-missing feature using outer-training participants only; apply that fold's retained feature columns to validation/test without inspecting their distributions or recomputing the drop rule there.

The ordered feature list follows. The machine-readable metadata and source table for each feature are in `raw_daily_v3_manifest.json`.

1. `act_in_vehicle_ep_0` | All; Sensing/sensing.csv
2. `act_on_bike_ep_0` | All; Sensing/sensing.csv
3. `act_on_foot_ep_0` | Android only; Sensing/sensing.csv
4. `act_running_ep_0` | iOS only; Sensing/sensing.csv
5. `act_still_ep_0` | All; Sensing/sensing.csv
6. `act_walking_ep_0` | iOS only; Sensing/sensing.csv
7. `audio_amp_mean_ep_0` | Android only; Sensing/sensing.csv
8. `audio_amp_std_ep_0` | Android only; Sensing/sensing.csv
9. `audio_convo_duration_ep_0` | Android only; Sensing/sensing.csv
10. `audio_convo_num_ep_0` | Android only; Sensing/sensing.csv
11. `audio_voice_ep_0` | Android only; Sensing/sensing.csv
12. `call_in_duration_ep_0` | Android only; Sensing/sensing.csv
13. `call_in_num_ep_0` | Android only; Sensing/sensing.csv
14. `call_miss_num_ep_0` | Android only; Sensing/sensing.csv
15. `call_out_duration_ep_0` | Android only; Sensing/sensing.csv
16. `call_out_num_ep_0` | Android only; Sensing/sensing.csv
17. `light_mean_ep_0` | Android only; Sensing/sensing.csv
18. `light_std_ep_0` | Android only; Sensing/sensing.csv
19. `loc_dist_ep_0` | All; Sensing/sensing.csv
20. `loc_visit_num_ep_0` | All; Sensing/sensing.csv
21. `loc_food_audio_amp` | Android only; Sensing/sensing.csv
22. `loc_home_audio_amp` | Android only; Sensing/sensing.csv
23. `loc_social_audio_amp` | Android only; Sensing/sensing.csv
24. `loc_other_dorm_audio_amp` | Android only; Sensing/sensing.csv
25. `loc_self_dorm_audio_amp` | Android only; Sensing/sensing.csv
26. `loc_study_audio_amp` | Android only; Sensing/sensing.csv
27. `loc_food_audio_voice` | Android only; Sensing/sensing.csv
28. `loc_home_audio_voice` | Android only; Sensing/sensing.csv
29. `loc_social_audio_voice` | Android only; Sensing/sensing.csv
30. `loc_other_dorm_audio_voice` | Android only; Sensing/sensing.csv
31. `loc_self_dorm_audio_voice` | Android only; Sensing/sensing.csv
32. `loc_study_audio_voice` | Android only; Sensing/sensing.csv
33. `loc_food_convo_duration` | Android only; Sensing/sensing.csv
34. `loc_home_convo_duration` | Android only; Sensing/sensing.csv
35. `loc_other_dorm_convo_duration` | Android only; Sensing/sensing.csv
36. `loc_social_convo_duration` | Android only; Sensing/sensing.csv
37. `loc_study_convo_duration` | Android only; Sensing/sensing.csv
38. `loc_self_dorm_convo_duration` | Android only; Sensing/sensing.csv
39. `loc_food_convo_num` | Android only; Sensing/sensing.csv
40. `loc_other_dorm_convo_num` | Android only; Sensing/sensing.csv
41. `loc_self_dorm_convo_num` | Android only; Sensing/sensing.csv
42. `loc_social_convo_num` | Android only; Sensing/sensing.csv
43. `loc_study_convo_num` | Android only; Sensing/sensing.csv
44. `loc_home_convo_num` | Android only; Sensing/sensing.csv
45. `loc_food_dur` | All; Sensing/sensing.csv
46. `loc_health_dur` | All; Sensing/sensing.csv
47. `loc_home_dur` | All; Sensing/sensing.csv
48. `loc_leisure_dur` | All; Sensing/sensing.csv
49. `loc_other_dorm_dur` | All; Sensing/sensing.csv
50. `loc_self_dorm_dur` | All; Sensing/sensing.csv
51. `loc_social_dur` | All; Sensing/sensing.csv
52. `loc_study_dur` | All; Sensing/sensing.csv
53. `loc_workout_dur` | All; Sensing/sensing.csv
54. `loc_worship_dur` | All; Sensing/sensing.csv
55. `loc_food_still` | All; Sensing/sensing.csv
56. `loc_home_still` | All; Sensing/sensing.csv
57. `loc_other_dorm_still` | All; Sensing/sensing.csv
58. `loc_self_dorm_still` | All; Sensing/sensing.csv
59. `loc_social_still` | All; Sensing/sensing.csv
60. `loc_study_still` | All; Sensing/sensing.csv
61. `loc_food_unlock_duration` | All; Sensing/sensing.csv
62. `loc_home_unlock_duration` | All; Sensing/sensing.csv
63. `loc_other_dorm_unlock_duration` | All; Sensing/sensing.csv
64. `loc_self_dorm_unlock_duration` | All; Sensing/sensing.csv
65. `loc_social_unlock_duration` | All; Sensing/sensing.csv
66. `loc_study_unlock_duration` | All; Sensing/sensing.csv
67. `loc_food_unlock_num` | All; Sensing/sensing.csv
68. `loc_home_unlock_num` | All; Sensing/sensing.csv
69. `loc_other_dorm_unlock_num` | All; Sensing/sensing.csv
70. `loc_self_dorm_unlock_num` | All; Sensing/sensing.csv
71. `loc_social_unlock_num` | All; Sensing/sensing.csv
72. `loc_study_unlock_num` | All; Sensing/sensing.csv
73. `loc_max_dis_from_campus_ep_0` | All; Sensing/sensing.csv
74. `other_playing_duration_ep_0` | iOS only; Sensing/sensing.csv
75. `other_playing_num_ep_0` | iOS only; Sensing/sensing.csv
76. `quality_activity` | All; Sensing/sensing.csv
77. `quality_audio` | Android only; Sensing/sensing.csv
78. `quality_light` | Android only; Sensing/sensing.csv
79. `quality_loc` | All; Sensing/sensing.csv
80. `sleep_duration` | All; Sensing/sensing.csv
81. `sleep_end` | All; Sensing/sensing.csv
82. `sleep_start` | All; Sensing/sensing.csv
83. `sms_in_num_ep_0` | Android only; Sensing/sensing.csv
84. `sms_out_num_ep_0` | Android only; Sensing/sensing.csv
85. `unlock_duration_ep_0` | All; Sensing/sensing.csv
86. `unlock_num_ep_0` | All; Sensing/sensing.csv
87. `sleep_heathkit_dur` | iOS only; Sensing/sensing.csv
88. `step_ep_0` | iOS only; Sensing/steps.csv

## Frozen feature blocks

- `raw_daily_v3`: 28-day mean per raw_daily_v3 channel; missingness excluded from this block.
- `deviation`: for each channel, personal-baseline robust-z of 28-day mean; linear slope; SD; mean squared successive difference over adjacent valid calendar days; recent-7 minus prior-21 mean in personal-z units; weekday-minus-weekend mean in personal-z units; empirical within-person percentile rank of window mean against baseline values.
- Personal baseline per channel: median and MAD from valid daily values at dates `<= t-29`; require at least 14 valid days for that channel. Robust scale is `1.4826*MAD`; when MAD is zero, use a fixed 1-unit denominator in the feature's documented units and clip robust z at [-10,10]. No label or held-out data are used.
- The window-level `cold_start` flag preserves the Phase 0 definition: fewer than 14 dated rows in `sensing.csv` at or before `t-29`. Step-only dates remain available to the step channel and are included in feature-specific baseline values, but do not count toward this broad-sensing cold-start gate. Each channel's own baseline support is separately determined from its valid observations.
- **Valid-day definition for the 14-day baseline gate:** a valid day is a participant/date row present in `sensing.csv` at or before `t-29`; step-only dates present only in `steps.csv` do not count toward the broad continuity gate. Step-only dates remain available to `step_ep_0` and can count toward that channel's own valid baseline observations.
- `deviation+missingness`: deviation plus per-channel fraction missing and longest consecutive missing-day run in the 28-day window.
- `static_baseline_only`: for each target survey at date `t`, per-channel personal median and MAD computed only from that participant's valid sensing observations dated `<= t-29`. No values dated t-28 or later may contribute; this is a causal pre-window baseline control.
- `missingness_only`: per-channel fraction missing and longest consecutive missing-day run in the 28-day window.
- Drop `is_ios` from all model inputs; retain it for participant/platform auditing and per-OS metrics.

## Sequence tensors (Phase 1 implementation; not trained)

Each survey window is a 28 x 88 sequence for days `t-28` through `t-1`. `M` marks observed raw daily values. `Delta[d,f]` is the elapsed calendar-day gap since the most recent valid value for feature `f` at or before sequence day `d`, capped at 28 and divided by 28. Before the first valid value in a window it is 1.0. `no_prior[d,f]` is true until a valid value has appeared in that window. Neither tensor uses the survey day or a later day.

`X_raw` uses a training-participant-only per-feature median center and `(p95-p5)` scale, fitted from daily observations belonging only to outer-training participants; zero/nonfinite scales fall back to 1. Transform as `(value - median)/(p95-p5)`, clip to [-5,5], and fill missing values with 0 while preserving `M`. `X_personal_deviation` uses each participant's per-feature median and raw MAD from that participant's days `<=t-29`; it requires at least 14 valid values for that feature, uses a 1-unit fallback for zero MAD, clips to [-5,5], and fills missing/unavailable transformed values with 0. The `no_prior` tensor records prefix history; cold-start windows with fewer than 14 `sensing.csv` baseline days are excluded from primary analysis.

## Metrics and decision rules

- Primary metrics: AUROC and balanced accuracy. Also report sensitivity, specificity, accuracy, macro-F1, and AUPRC.
- Thresholds are selected on inner-validation participants to maximize balanced accuracy; freeze them before outer-test evaluation.
- Fit Platt calibration, feature scaling, imputation, feature handling, and all hyperparameters using outer-training/inner-validation participants only.
- Include majority, stratified-random, L2/elastic-net logistic, ridge regression, and <=32-unit regularized MLP models. TAST/iTransformer-TAST are comparison-only if a CES-safe implementation can be recovered/ported into v3; they are not imported from I-HOPE/GLOBEM.
- Mild/none class weighting only. Per-window training weight is `1 / number of retained training windows for that participant`. Training stride 7 days is primary; stride 1 is an ablation.

## Evaluation plan (pre-registered; not yet run)

- Generalization: participant-level stratification by each participant's maximum PHQ-4 category; 5 outer folds repeated for seeds 0,1,2,3,4 (25 outer evaluations). Participants never cross train/validation/test within a repeat.
- Inner validation: hold out about 20% of outer-training participants for early stopping, calibration, threshold, and hyperparameter choices.
- Controls on identical folds: static-baseline-only, missingness-only, and at least 100 training-participant label-permutation null repeats for the primary model. Permute participant label trajectories among training participants within training-window-count quartiles; resample donor trajectories by normalized time rank to each recipients' length. Never permute or inspect outer-test labels for training.
- Uncertainty: participant-cluster bootstrap with 1000 resamples over pooled out-of-fold predictions for 95% intervals; report fold/repeat mean and SD; paired participant-bootstrap model differences.
- Report each fold's class counts in windows and participants, test participant count, and per-OS metrics.
- Stop and audit before reporting if any model reaches BA > 0.65 or AUROC > 0.70.

## TAST-GRL hypotheses for CES (pre-registered; no models trained)

GLOBEM evaluated domain-adversarial learning (DANN) for longitudinal sensing generalization. The CES `TAST-GRL` name below denotes our proposed combination of a temporal-attention encoder with a gradient-reversal domain head; it is not a claim that GLOBEM reported this exact model. GLOBEM metrics and sample results must never be placed in CES result tables. The domain label remains undecided until the project owner reviews `domain_options.json`.

- **H1:** TAST using personal-deviation sequences (`TAST-dev`) will outperform TAST using raw sequences (`TAST-raw`) on the primary PHQ-4 >=3 task.
- **H2:** TAST-raw will outperform regularized logistic regression on the same raw_daily_v3 channel set and identical outer folds; logistic regression uses the frozen 28-day per-channel mean representation.
- **H3:** TAST-GRL will outperform the same TAST model without GRL on identical folds, conditional on an approved domain definition. Do not run this comparison until the domain is approved.
- **H4:** TAST with observed mask M, elapsed-time tensor Delta, and no_prior will outperform the same TAST model using values X only.
- Test each hypothesis using paired participant-cluster bootstrap differences on identical folds, resampling participants with all their out-of-fold windows together. Use 1,000 bootstrap replicates and report 95% intervals for AUROC differences; balanced-accuracy differences are secondary. No fold may use a participant in both training and held-out sets.

Fixed TAST defaults: standard sinusoidal positional encoding, temporal patch size P=4 days, d_model=48, 2 encoder layers, dropout=0.25, Time2Vec disabled, and weight decay=1e-3. The small inner-validation grid is Time2Vec {off,on}, P in {1,4,7} days, and weight decay in {1e-4, 1e-3, 1e-2}; all other listed defaults remain fixed. Configuration selection uses inner-validation participants only. Outer-test results must not be inspected to select a configuration, threshold, feature handling, or stopping point.

The proposed adversarial/domain-generalization motivation is informed by the GLOBEM paper's DANN experiments, not by transferring any GLOBEM results: Xu et al., "GLOBEM: Cross-Dataset Generalization of Longitudinal Human Behavior Modeling," IMWUT 6(4), 2022, [DOI](https://doi.org/10.1145/3569485).

The CES dictionaries contain no explicit cohort, term, wave, or year field. `is_ios` is the fallback domain option, but 14 participants have both platform values in their sensing history (all CES sensing participants: 185 iOS-only, 21 Android-only, 14 mixed; PHQ-4-labeled participants: 184, 20, 14). The domain rule is intentionally pending project-owner approval; do not train/evaluate GRL until approved.

## Personalization track (separate; not unseen-participant generalization)

For each held-out participant, sort surveys chronologically. Adaptation set is the first k labeled windows for k in {0,3,5,10,20}; purge at least 28 days so adaptation/test sensing windows do not overlap. Compare global/no-adaptation, per-person intercept recalibration, last-layer fine-tuning regularized toward global weights, last-label persistence, and personal running-mean label. Report qualifying participant counts and participant-bootstrap learning curves. Label all such results `within-person, chronological; not comparable to unseen-participant generalization`.

### Phase 4b: Few-Shot Adapted TAST (FSA-TAST)

This addendum is frozen before any Phase 4b held-out/test-fold run. All Phase 4b results belong only under `results/ces_v3/personalization/` and every table/figure must carry the label **within-person, chronological, NOT comparable to unseen-participant generalization**. Do not compare with I-HOPE's 91% result except in the separate matched-protocol comparison track.

- **Input/model:** compact patched TAST using the personal-deviation sequence plus observed mask `M` and causal elapsed-time tensor `Delta`; defaults are the fixed TAST defaults above (sinusoidal positional encoding, P=4, d_model=48, 2 layers, dropout=0.25). The adapter is per person, FiLM scale/shift or an additive bias, and has at most 100 trainable parameters. The adapter starts from identity/zero and is the only parameter updated during personalization. Global encoder/classifier parameters stay frozen at adaptation and scoring.
- **Episodic meta-training:** one training-fold participant per episode. Within that participant, support labels are chronologically earlier than query labels; purge at least 28 calendar days after the last support survey before query windows begin. Sensor windows for query remain strictly prior to their own survey day. Episodes use training-fold participants only. Inner-validation participants alone select inner update steps, adapter parameterization/size, and inner/outer learning rates. The preregistered search is inner steps `{1,3,5}`, adapter `{bias (48 params), FiLM (96 params)}`, and learning rates `{1e-4,1e-3}`; no outer-test data or metrics may choose configurations.
- **Outer evaluation:** use the identical participant-disjoint outer folds and seed as the primary generalization protocol. For each held-out participant, adapt from the first `k` eligible chronological support labels for `k in {0,3,5,10,20}`; then score every eligible later window after purging at least 28 calendar days after the final support survey. At k=0, use the global initialization without adaptation. Count and report participants qualifying at each k and the scored windows/participants. A participant qualifies only when they have k support labels and at least one post-purge scored window.
- **Required identical-fold baselines:** global model with inner-fitted global threshold plus participant intercept recalibration on the same k support labels; last-label persistence; personal running-mean label; L2 logistic regression with participant intercept recalibration; and the same transformer trained without episodic meta-training, with the same adapter update rule. Last-label and running-mean controls use only support labels; no later held-out labels are accessed.
- **H5:** FSA-TAST improves AUROC over global plus participant-intercept recalibration at `k >= 5`. Primary comparison is k=5, paired at participant level on identical eligible held-out participants/folds. Use 1,000 paired participant-cluster bootstrap resamples and report the AUROC-difference 95% interval and whether it excludes zero. Also report the k=10 and k=20 learning-curve points; state clearly whether H5 holds.
- **Uncertainty and reporting:** plot/report AUROC and balanced accuracy by k with participant-cluster bootstrap 95% intervals; use the same resampled participants for each method when calculating paired differences. Report participant and scored-window counts at every k, and retain fold-level results. Do not pool windows as independent bootstrap units.

No Phase 4b model may be trained on an outer-test participant's labels beyond the explicitly defined k support labels. Query labels are for scoring only. The adaptation support and evaluation windows must be chronological, with a 28-day purge to prevent overlap of sensing history. This is a within-person personalization experiment and cannot support claims about unseen-participant generalization.

## Historical context and limitations

The old `src/ces_experiment.py`, exact 29-feature manifest, `results/`, and archive were not recoverable from the workspace or available root Git history. Earlier logged numbers may appear only as historical context in the final report, with an explicit statement that the runner was lost and the feature/protocol comparison is not exact. They must not appear in v3 result tables. Raw CES data remain read-only. This dataset has few minority-class participants, changing OS values for 14 participants, noisy self-report labels, one college-student population, and an effective sample size closer to participants than windows. The planned study is exploratory.

## Phase gate

Phase 0 audit and protocol assertions are recorded in `phase0_audit.json`, `raw_daily_v3_coverage.csv`, and `tests/test_no_leak.py`. Phase 1 may implement causal feature/tensor construction and participant splitter code and run leak tests only. It may not train a model, select an outer-test fold, choose a domain, or report predictive performance. Same-day sensing can exist in the source data and is explicitly excluded by the frozen window rule.
