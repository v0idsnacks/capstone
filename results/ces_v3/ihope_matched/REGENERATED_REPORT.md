# Regenerated I-HOPE pipeline results

**I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.**

The same-day reconstruction yields **35,289 rows across 218 students**. Applying the notebook's ≥160-row filter leaves **121 students and 26,876 rows**. The Stage R `df2.csv` run had 121 students and 26,867 eligible rows.

| Result (table label: I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization.) | Rows | Accuracy | Majority accuracy | Balanced accuracy | Macro-F1 | Per-class recall [0,1,2,3] | Class counts [0,1,2,3] | Notebook-style best-fold mean |
|---|---:|---:|---:|---:|---:|---|---|---:|
| Stage R (`df2.csv`) | 26,867 | 0.7838 | 0.6287 | 0.5876 | 0.6270 | [0.9245, 0.6136, 0.3395, 0.4726] | [16,891, 6,993, 1,944, 1,039] | 0.8806 |
| Regenerated same-day scores | 26,876 | 0.7840 | 0.6286 | 0.5911 | 0.6287 | [0.9221, 0.6194, 0.3333, 0.4894] | [16,895, 6,997, 1,944, 1,040] | 0.8820 |

The regenerated results are close to Stage R: pooled accuracy is **+0.0002** and best-fold mean is **+0.0014**. Nothing was tuned to reach these values. Per-class order is 0 normal, 1 mild, 2 moderate, 3 severe.

Row counts differ by 173. Seven UIDs have differing counts (regenerated / `df2.csv`): `0ba15aa0582c5e825710d42fe3eb231d` 208/205; `169d3212668c4eed434dafd32e33c946` 322/319; `7d2c632a05bbb03ca97555d61be83c41` 385/383; `8617ddac1f48b148e3683738519b2e7a` 154/0; `ad15fc229da933fbf1fc0f92fc9b55a3` 1/0; `d1075cae00d6198eb840ad42a2df742c` 252/251; `ea716dd032aaa0dcf8bfa36b1811917f` 9/0. The three UIDs present only in the regenerated join are below 160 rows; the four shared mismatches add 9 eligible rows.

Stage 1 followed the prep notebook's within-student full-series thresholds, per-student RF importances averaged into NWFI weights, global MinMax scaling, and weighted sums. The RF is NumPy CART/bootstrap and not bit-identical to sklearn; the MLP is the Stage R PyTorch port. See `SPEC.md` for the implementation/paper differences and `regenerated/score_manifest.json` for the weights and scaling extrema.
