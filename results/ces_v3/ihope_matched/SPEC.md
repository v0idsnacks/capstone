# I-HOPE protocol specification

**Scope label for every result table in this directory:** “I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.”

Source inspected: read-only `research/prior_work/I-HOPE/repo/DataPrep/Ihope_dataprep.ipynb`, `Prediction/Code/ihope_pred_kfold copy.ipynb`, and the checked-in derived CSVs. The requested prediction notebook reads `df2_new.csv` and `DF_Scores_Imp.csv` from author-specific absolute paths. The repository includes `df2.csv` with the same seven-column schema and `DF_Scores_Imp.csv`; exact file identity with the unavailable `df2_new.csv` cannot be established from code alone.

## Stage 1: raw sensing features and five scores

The preparation code drops rows missing `phq4_score`, maps the score to four labels, selects 49 columns (`uid`, `is_ios`, `day`, 45 raw sensing features, and target), fills missing values with zero, engineers ratios/difference, then retains 35 sensing features plus `uid` and target (37 columns total). This is a per-row daily table. The selected 35 features, in output order, are:

1. `act_on_bike_ep_0`
2. `act_on_foot_ep_0`
3. `act_running_ep_0`
4. `act_still_ep_0`
5. `act_walking_ep_0`
6. `audio_convo_duration_ep_0`
7. `(call_in_num_ep_0+call_out_num_ep_0) /(call_in_duration_ep_0+call_out_duration_ep_0)`
8. `loc_food_audio_voice`
9. `loc_home_audio_voice`
10. `loc_social_audio_voice`
11. `loc_other_dorm_audio_voice`
12. `loc_self_dorm_audio_voice`
13. `loc_study_audio_voice`
14. `loc_food_convo_duration`
15. `loc_home_convo_duration`
16. `loc_other_dorm_convo_duration`
17. `loc_social_convo_duration`
18. `loc_study_convo_duration`
19. `loc_self_dorm_convo_duration`
20. `loc_home_dur`
21. `loc_leisure_dur`
22. `loc_other_dorm_dur`
23. `loc_self_dorm_dur`
24. `loc_social_dur`
25. `loc_study_dur`
26. `loc_workout_dur`
27. `loc_home_unlock_num/loc_home_unlock_duration`
28. `loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration`
29. `loc_self_dorm_unlock_num/ loc_self_dorm_unlock_duration`
30. `loc_social_unlock_num/ loc_social_unlock_duration`
31. `loc_study_unlock_num/loc_study_unlock_duration`
32. `unlock_num_ep_0/ unlock_duration_ep_0`
33. `sleep_duration`
34. `sleep_end - sleep_start`
35. `sleep_heathkit_dur`

The eight engineered fields are: total incoming+outgoing call count divided by total call duration; unlock count divided by unlock duration separately for home, other dorm, self dorm, social, and study; `sleep_end - sleep_start`; and total unlock count divided by total unlock duration. `safe_division` returns zero for a zero denominator. The difference is literal subtraction; there is no overnight wrap handling. Nulls are filled with 0 before engineering (including sleep fields), and no later imputation is shown.

Label IDs used by the code are 0 Leisure, 1 Me Time, 2 Phone Time, 3 Sleep, 4 Social Time. The five hand-score feature mappings are:

- **Leisure (14):** `act_on_bike_ep_0`, `act_on_foot_ep_0`, `act_running_ep_0`, `act_walking_ep_0`, `audio_convo_duration_ep_0`, call count/duration ratio, `loc_social_audio_voice`, `loc_other_dorm_audio_voice`, `loc_other_dorm_convo_duration`, `loc_social_convo_duration`, `loc_leisure_dur`, `loc_workout_dur`, home unlock ratio, other-dorm unlock ratio.
- **Me Time (17):** all five activity fields (`act_on_bike_ep_0`, `act_on_foot_ep_0`, `act_running_ep_0`, `act_still_ep_0`, `act_walking_ep_0`); `loc_home_audio_voice`, `loc_self_dorm_audio_voice`, `loc_study_audio_voice`; `loc_home_convo_duration`, `loc_study_convo_duration`, `loc_self_dorm_convo_duration`; `loc_self_dorm_dur`, `loc_study_dur`, `loc_workout_dur`; home, self-dorm, and study unlock ratios.
- **Phone Time (13):** `audio_convo_duration_ep_0`, call count/duration ratio; `loc_home_audio_voice`, `loc_social_audio_voice`, `loc_self_dorm_audio_voice`; `loc_home_convo_duration`, `loc_self_dorm_convo_duration`; home, other-dorm, self-dorm, social, and study unlock ratios; overall unlock ratio.
- **Sleep (4):** `loc_self_dorm_dur`, `sleep_duration`, `sleep_end - sleep_start`, `sleep_heathkit_dur`.
- **Social Time (16):** `act_on_foot_ep_0`, `act_walking_ep_0`, `audio_convo_duration_ep_0`; `loc_food_audio_voice`, `loc_social_audio_voice`, `loc_other_dorm_audio_voice`, `loc_study_audio_voice`; `loc_food_convo_duration`, `loc_other_dorm_convo_duration`, `loc_social_convo_duration`, `loc_study_convo_duration`; `loc_leisure_dur`, `loc_other_dorm_dur`, `loc_social_dur`; other-dorm and social unlock ratios.

For each student and interaction label, code fits `StandardScaler` on that student's full time series of mapped raw features, then counts standardized values strictly greater than zero per row. The actual hand-score thresholds are therefore each student's full-series feature means; they are not population-level means. A `RandomForestRegressor(random_state=42)` with its default 100 trees is fit per student and label to predict that hand score from the same standardized mapped features. The code averages each feature's per-student RF impurity importance across students in that label; this is the code's NWFI-like weighting step (the notebook does not name a variable `NWFI`). It then fits one `MinMaxScaler` over all rows and all features in the union of the five mappings and computes each score as `sum(mean_RF_importance * globally_minmax_scaled_raw_feature)`. No additional normalization of the weighted score is performed.

The data-preparation notebook loads author-local `data_with_exclusion.csv`, drops rows with missing PHQ-4, and then retains row-wise daily sensing with the PHQ-4 category. The exclusion file and its filtering rule are not in the public repo. In this reproduction we join CES daily sensing and general EMA by exact `uid, day`, yielding 35,289 same-day rows; the source prep file itself is already joined and does not show the join code. The prediction notebook does no date alignment.

The regenerated same-day table has 35,289 rows; the checked-in `df2.csv` has 35,116, a difference of 173 rows. Seven UIDs have different row counts (three appear only in the regenerated join; four shared UIDs differ by 1–3 rows). The exact mismatches are recorded in `feature_audit/row_alignment_mismatches.csv`. Of the shared differences, 9 rows are in the 121 participants meeting the 160-row filter.

## Stage 2: classifier in the named notebook

PHQ-4 categories are 0 for raw scores 0–2 (normal), 1 for 3–5 (mild), 2 for 6–8 (moderate), and 3 for 9–12 (severe); rows with missing raw PHQ-4 are removed before categorization. The classifier input is exactly `phone_score`, `sleep_score`, `leisure_score`, `social_score`, `me_score`; target is `phq4_category`, one-hot encoded to four classes. The training target is PHQ-4 class, **not** an interaction score and not the Random Forest output.

For each UID with at least 160 rows, the notebook runs `KFold(10, shuffle=True, random_state=42)` over that UID's row order (not stratified). For each fold, a five-feature `StandardScaler` is fit on training rows and then applied to validation rows. Thus classifier scaling is inside the split; the upstream within-person thresholds, population RF weights, and global MinMax scaling used to create the five scores were fit before CV and use all available rows. The model is an MLP with three 64-unit ReLU hidden layers followed by a 4-unit softmax, Adam learning rate 0.01, categorical cross-entropy, 50 epochs, batch size 8. Each fold saves/restores its epoch with highest validation accuracy. The reported notebook number chooses the best validation fold for each student, then averages those student accuracies; this is not an all-fold mean. The notebook's own output cell includes `results_df['Test_Accuracy'].mean()` but the stored notebook output does not expose a numeric value here.

## Code/paper and source differences

- **Threshold population:** paper Algorithm 1 describes population-mean thresholds. Code instead standardizes each student's complete series per mapped feature and tests `z > 0`, giving a full-series **within-student** mean threshold. The input to those thresholds includes all dates for that student before CV.
- **RF weights/NWFI:** the paper describes RF-derived normalized feature importance (NWFI). Code fits one default 100-tree RF regressor per student/label to predict the initial hand score, then takes an arithmetic mean of feature importances across students. It globally MinMax-scales raw values and takes a weighted sum. No separate post-sum score normalization appears in code. The exact operational code is followed here; the NumPy RF is not bit-identical to sklearn.
- **Feature construction:** the paper describes contextual unlock count/usage-duration ratios and combined incoming/outgoing call count/duration. Code explicitly creates six unlock ratios (home, other dorm, self dorm, social, study, and overall), one combined call ratio, and also `sleep_end - sleep_start`. The sleep difference is not a ratio and code does no overnight wrap correction. Zero denominators return 0.
- **Sleep mapping/scoring:** paper Algorithms 1–2 describe Sleep using sleep duration, own-dorm duration, stillness duration, and home conversation detection; the described conversation rule increments for values below the population mean. The executable mapping instead uses `loc_self_dorm_dur`, `sleep_duration`, `sleep_end - sleep_start`, and `sleep_heathkit_dur`, and applies the same `z > 0` rule to all four. Thus the latter two features and the inverse conversation rule in the paper are absent from executable scoring.
- **Feature mappings:** the paper gives semantic summaries for the five interaction labels; code uses the exact hard-coded lists in the prep notebook (listed above), including overlap between labels. Those lists are the implementation followed here.
- **CV/evaluation:** the paper reports a five-fold evaluation and 91% accuracy. The named prediction notebook instead uses shuffled within-UID 10-fold `KFold`, selects each student's highest validation-accuracy fold, then averages those maxima (not an all-fold pooled metric). It filters at 160 rows per student. This is known leakage-prone and does not estimate chronological or unseen-participant performance.
- **Data file/alignment:** paper describes the CES EMA as weekly; code's author-local prepared input is a row-wise daily merged table with no explicit join or lag logic. We use exact same-day `uid, day` matching because that is the daily row pairing available in CES, not prior-only windows. The author's `data_with_exclusion.csv`, `df2_new.csv`, and the notebook's absolute CSV paths are absent; the checked-in `df2.csv` is a precomputed seven-column score table with no dates. Thus its row exclusions and exact row alignment cannot be reproduced from the public repo.
- **Unused RF snippet:** the prep notebook later fits a different RF predicting PHQ-4 from the five scores for `DF_Scores_Imp.csv`; this output is not used by the named prediction notebook. The operative Stage 1 RF target is the initial interaction hand score.
- **PyTorch port:** notebook classifier is TensorFlow/Keras; this reproduction uses PyTorch with the same widths, Adam learning rate, batch size, epochs, and validation checkpoint rule. A deterministic per-student/fold seed is added because the notebook has no model seed; model weights and results are therefore not bit-identical.

## Reproduction implementation constraint

The reproduction implementation uses NumPy/PyTorch and no sklearn. Its NumPy bootstrap CART forest uses 100 trees, squared-error splits, and total impurity-reduction importances; it is an approximation and is not bit-identical to sklearn's `RandomForestRegressor`. It regenerates the scores rather than loading the checked-in scores. No table in this directory is part of the unseen-participant CES v3 results.
