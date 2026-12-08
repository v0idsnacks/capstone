# Feature regeneration and alignment audit

**I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.**

Generated the notebook's 35 daily features from `data/CES_DATASET/Sensing/sensing.csv`, joining nonmissing PHQ-4 rows from `EMA/general_ema.csv` on `uid, day`. All source columns required for the 35 features and ratio numerators/denominators are present. Also generated a causal table with calendar windows `[t-28,t-1]`: means over observed daily values, with ratios computed from summed numerators and denominators. Files are `same_day_features.csv` and `prior_only_28d_features.csv`.

The exact comparison requested could not be completed. The notebook's `df2_new.csv` is not present in this workspace. The read-only repository contains `df2.csv`, which has only five interaction scores plus `uid` and `phq4_category`; it has no raw 35-feature columns or date key. Therefore per-feature raw correlations are undefined for **all 35 regenerated features**, rather than evidence that any particular feature's numeric values disagree. The results include a 35-row `feature_correlations.csv` recording this.

There is also a row-count mismatch: the same-day sensing/EMA join has 35,289 rows across 218 UIDs; `df2.csv` has 35,116 rows across 215 UIDs. Seven UIDs have differing counts: three appear only in the regenerated join and four common UIDs have 1–3 excess rows each (173 excess rows total by UID counts). The original `data_with_exclusion.csv` referenced by the preparation notebook is absent, and `df2.csv` has no dates, so the excluded rows cannot be identified or mapped. `row_alignment_mismatches.csv` lists the affected UIDs and counts.

The regenerated derived fields are the seven paper/code ratio features (call count/duration; five contextual unlock count/duration ratios; overall unlock count/duration) and the code's `sleep_end - sleep_start`. Code uses zero when a ratio denominator is zero. Numeric correlation against `df2.csv` scores would compare different feature levels and would not validate raw-feature reproduction.
