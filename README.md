# I-HOPE CES reproduction — latest result

**regenerated pipeline; not verified identical to I-HOPE's precomputed scores; I-HOPE protocol reproduction; NOT unseen-participant generalization.**

## Latest comparison: regenerated Version A vs Version B

Version B uses fold-local thresholds, scaling, and Random Forest feature weights, with sensing aggregated from prior-only `[t-28, t-1]` windows. Both versions use the same 121 participants, 26,876 target rows, shuffled within-participant 10-fold assignments, and per-student MLP. Primary metrics pool all held-out folds. Confidence intervals use 1,000 participant-cluster bootstrap resamples.

| Result (label above) | Pooled accuracy (95% CI) | Majority accuracy | Balanced accuracy (95% CI) | Macro-F1 | Per-class recall [normal, mild, moderate, severe] | Counts [normal, mild, moderate, severe] | Best-fold mean, secondary |
|---|---:|---:|---:|---:|---|---|---:|
| Version A: regenerated same-day | 0.7840 [0.7596, 0.8086] | 0.6286 | 0.5911 [0.5106, 0.6382] | 0.6287 | [0.9221, 0.6194, 0.3333, 0.4894] | [16,895, 6,997, 1,944, 1,040] | 0.8820 |
| Version B: fold-local, prior-only | 0.8336 [0.8137, 0.8530] | 0.6286 | 0.6766 [0.6174, 0.7149] | 0.7115 | [0.9428, 0.7120, 0.4408, 0.6106] | [16,895, 6,997, 1,944, 1,040] | 0.9200 |
| Paired change, B minus A | +0.0496 [+0.0406, +0.0594] | — | +0.0855 [+0.0671, +0.1131] | — | — | — | — |

Version B improved pooled accuracy by **4.96 percentage points** and balanced accuracy by **8.55 points** on identical rows and folds. Neither tripwire fired. Best-fold mean is secondary; it is not the primary estimate.

## Scope and reproducibility

Stage R's `df2.csv` result is separate and is not pooled with this comparison. The public `df2_new.csv` was unavailable, so these regenerated scores have not been verified as identical to I-HOPE's precomputed scores. The NumPy Random Forest is an approximation and is not bit-identical to sklearn's implementation. This evaluates a known leakage-prone I-HOPE protocol; it is not unseen-participant generalization.

Run the resumable Version B pipeline from the repository root with:

```powershell
python src/ces_v3/ihope_matched/run_version_b.py
```

## Detailed artifacts

- [Version B report and comparison](results/ces_v3/ihope_matched/version_b/REPORT.md)
- [Version B summary metrics and confidence intervals](results/ces_v3/ihope_matched/version_b/summary.json)
- [Per-student comparison table](results/ces_v3/ihope_matched/version_b/comparison.csv)
- [Fold-local training statistics and resumable per-student predictions](results/ces_v3/ihope_matched/version_b/)
- [Protocol details and code/paper differences](results/ces_v3/ihope_matched/SPEC.md)
- [Locked progress record](results/ces_v3/ihope_matched/LOCKED_PROGRESS.md)
