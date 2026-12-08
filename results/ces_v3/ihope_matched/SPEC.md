# I-HOPE protocol specification

**Scope label for every result table in this directory:** “I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.”

Source inspected: read-only `research/prior_work/I-HOPE/repo/DataPrep/Ihope_dataprep.ipynb`, `Prediction/Code/ihope_pred_kfold copy.ipynb`, and the checked-in derived CSVs. The requested prediction notebook reads `df2_new.csv` and `DF_Scores_Imp.csv` from author-specific absolute paths. The repository includes `df2.csv` with the same seven-column schema and `DF_Scores_Imp.csv`; exact file identity with the unavailable `df2_new.csv` cannot be established from code alone.

## Stage 1: raw sensing features and five scores

The preparation code drops rows missing `phq4_score`, maps the score to four labels, selects 45 columns including identifiers/metadata/target, fills missing values with zero, engineers ratios/difference, then retains 35 sensing features plus `uid` and target. This is a per-row daily table. The selected 35 features, in output order, are:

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

For each student and interaction label, the code standardizes the mapped raw features using that student's full time series, and counts how many standardized values are strictly greater than zero per row. This produces the hand score (the population-mean threshold is each feature's within-student mean). A `RandomForestRegressor(random_state=42)` is fit per student to predict that hand score from the same standardized mapped features. Per-student feature importances are averaged across students to make population-level feature weights. A single `MinMaxScaler` is fit over all rows and the union of these raw features; each of the five scores is a weighted sum of the scaled raw values using its label-specific population-mean weights.

The prepared `df2` contains only `uid`, the five scores, and `phq4_category`; it has no date column. Preparation starts from a daily `data_with_exclusion.csv` and keeps row-wise same-day features, but the join/alignment with questionnaires cannot be verified from this repository because the source file is absent. No explicit date alignment is performed in the prediction notebook.

## Stage 2: classifier in the named notebook

PHQ-4 categories are 0 for raw scores 0–2 (normal), 1 for 3–5 (mild), 2 for 6–8 (moderate), and 3 for 9–12 (severe); rows with missing raw PHQ-4 are removed before categorization. The classifier input is exactly `phone_score`, `sleep_score`, `leisure_score`, `social_score`, `me_score`; target is `phq4_category`, one-hot encoded to four classes. The training target is PHQ-4 class, **not** an interaction score and not the Random Forest output.

For each UID with at least 160 rows, the notebook runs `KFold(10, shuffle=True, random_state=42)` over that UID's row order (not stratified). For each fold, a five-feature `StandardScaler` is fit on training rows and then applied to validation rows. Thus classifier scaling is inside the split; the upstream within-person thresholds, population RF weights, and global MinMax scaling used to create the five scores were fit before CV and use all available rows. The model is an MLP with three 64-unit ReLU hidden layers followed by a 4-unit softmax, Adam learning rate 0.01, categorical cross-entropy, 50 epochs, batch size 8. Each fold saves/restores its epoch with highest validation accuracy. The reported notebook number chooses the best validation fold for each student, then averages those student accuracies; this is not an all-fold mean. The notebook's own output cell includes `results_df['Test_Accuracy'].mean()` but the stored notebook output does not expose a numeric value here.

## Code/paper and source discrepancies

- The prediction notebook's train/validation scaler is fold-local; the upstream score construction is global and leakage-prone. A description that implies all preprocessing is fold-local would disagree with the code.
- The prediction notebook uses shuffled, within-person random folds and selects each student's best validation fold. Its result is not a chronological or unseen-participant estimate. The task's cited paper value (0.91) and notebook target/reference (0.8783) differ by 0.0317; no paper PDF is included in the repository for further code-to-paper reconciliation.
- The prep notebook contains a later RF snippet predicting PHQ-4 from the five scores, but it does not feed the named prediction notebook. The operative RFs are upstream per-student regressors trained to predict hand scores.
- The named prediction notebook's CSV paths are unavailable machine-specific paths; the reproduction can only use the checked-in derived CSV artifact unless the original `df2_new.csv` is supplied.

## Reproduction implementation constraint

The requested reproduction implementation will use NumPy/PyTorch and no sklearn. Any NumPy Random Forest implementation used for upstream importances is an approximation and is not bit-identical to sklearn's `RandomForestRegressor`; exact scores cannot be claimed from that replacement without regenerating and comparing the upstream artifacts. No table in this directory is part of the unseen-participant CES v3 results.
