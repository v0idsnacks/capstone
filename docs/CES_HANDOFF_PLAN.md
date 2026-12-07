# CES v3 handoff

**Updated:** 2026-12-08
**Phase:** 0 complete; waiting for project review before Phase 1.

## Research scope

The project remains passive smartphone sensing for depression-related mental-health prediction using the local CES dataset. `raw_daily_v3` is a new, documentation-defined feature set because the old runner and exact 29-feature manifest could not be recovered. The v3 feature set must not be described as raw29 or as an exact reproduction of the lost runner.

## Phase 0 completed

- Searched the workspace and `D:\Project` read-only for the requested archive, old runner, and backups. No root Git history existed at search time. No old runner or exact feature manifest was found.
- Froze the ordered `raw_daily_v3` features from the CES daily data dictionary before model/test-fold work. Selection uses `Time Period = full day` and source-table presence only; no labels, outcome counts, or model results determined inclusion.
- Audited the local schema and PHQ-4 rows. The audit reports raw sensing coverage and outcome composition; those statistics are descriptive and are not feature filters.
- Added date-window and participant-split assertions and unit tests for survey-day/future exclusion, the t-29 baseline cutoff, and disjoint participants.
- No CES model was trained, and no outer/test split was run.
- Environment check: Python 3.11.18; PyTorch 2.13.0+cu132; CUDA 13.2 is available on the RTX 3050 Laptop GPU; NumPy/pandas are installed; scikit-learn/SciPy are absent.

## Review gate

Review `results/ces_v3/PREREGISTRATION.md`, `results/ces_v3/raw_daily_v3_manifest.json`, and `results/ces_v3/phase0_audit.json`. Phase 1 (model implementation/evaluation) is not authorized until the project owner reviews and approves this Phase 0 record.

## Limitations to carry forward

- The old runner and its exact 29-feature manifest were lost/unavailable, so any historical result comparison is not exact and belongs only in historical discussion, never in v3 result tables.
- The CES survey labels are self-reported and repeated daily rows from the same participant are dependent; the effective sample size is closer to participant count than window count.
- The 88 dictionary-defined features include platform-specific channels and substantial missingness. Coverage figures are descriptive only; any future data-driven filtering must be learned within outer-training participants.
- This phase checks protocol plumbing and describes the data. It establishes no predictive performance or superiority over prior research.
