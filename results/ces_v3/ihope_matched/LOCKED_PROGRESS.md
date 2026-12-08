# Locked progress: regenerated I-HOPE Version B

**regenerated pipeline; not verified identical to I-HOPE's precomputed scores; I-HOPE protocol reproduction; NOT unseen-participant generalization.**

Version B is complete and frozen at implementation/results commit `6181128` (preregistration amended first in `0bd19a3`). The run used 121 participants, 26,876 identical rows, and identical shuffled within-participant folds to regenerated Version A. Stage R `df2.csv` results were kept separate.

| Comparison | Pooled accuracy | Balanced accuracy | Best-fold mean, secondary |
|---|---:|---:|---:|
| Regenerated Version A, same-day | 0.7840 | 0.5911 | 0.8820 |
| Version B, fold-local and prior-only | 0.8336 | 0.6766 | 0.9200 |
| B minus A | +0.0496 | +0.0855 | +0.0380 |

Thus Version B improved pooled accuracy by 4.96 percentage points and balanced accuracy by 8.55 points on the same rows and folds. Its 1,000-resample participant-cluster 95% CIs were [0.8137, 0.8530] for accuracy and [0.6174, 0.7149] for balanced accuracy. Neither Version B tripwire fired. The full metric table and resumable outputs are in `version_b/`; the run script is `src/ces_v3/ihope_matched/run_version_b.py`. No Version C or improvements were run.

The committed branch is pushed to `https://github.com/v0idsnacks/capstone.git`; local `main` tracks `origin/main`.
