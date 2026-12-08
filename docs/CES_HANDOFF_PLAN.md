# CES v3 handoff

**Updated:** 2026-12-08
**Phase:** Phase 0 approved; Phase 1 feature/tensor/splitter plumbing complete, awaiting review before any model training.

## Research scope

The project remains passive smartphone sensing for depression-related mental-health prediction using the local CES dataset. `raw_daily_v3` is a new, documentation-defined feature set because the old runner and exact 29-feature manifest could not be recovered. The v3 feature set must not be described as raw29 or as an exact reproduction of the lost runner.

## Phase 0 completed

- Searched the workspace and `D:\Project` read-only for the requested archive, old runner, and backups. No root Git history existed at search time. No old runner or exact feature manifest was found.
- Froze the ordered `raw_daily_v3` features from the CES daily data dictionary before model/test-fold work. Selection uses `Time Period = full day` and source-table presence only; no labels, outcome counts, or model results determined inclusion.
- Audited the local schema and PHQ-4 rows. The audit reports raw sensing coverage and outcome composition; those statistics are descriptive and are not feature filters.
- Added date-window and participant-split assertions and unit tests for survey-day/future exclusion, the t-29 baseline cutoff, and disjoint participants.
- No CES model was trained, and no outer/test split was run.
- Environment check: Python 3.11.18; PyTorch 2.13.0+cu132; CUDA 13.2 is available on the RTX 3050 Laptop GPU; NumPy/pandas are installed; scikit-learn/SciPy are absent.

## Phase 1 additions completed

- Daily sequence construction outer-joins `sensing.csv` and `steps.csv`; this preserves 8,081 step-only daily rows that a left join would drop.
- The GLOBEM-inspired GRL comparison remains a pre-registered CES hypothesis only. GLOBEM measurements are never CES results. The GRL domain is not selected; dictionary inspection found no cohort/term/wave/year field, and `is_ios` changes within 14 participants.
- Phase 1 is feature, tensor, splitter, and leakage-test plumbing only. No model training or outer/test evaluation is allowed before review.
- Full descriptive feature matrices and lazy tensor shape summaries are recorded in `results/ces_v3/phase1_feature_shapes.json` and `results/ces_v3/phase1_tensor_shapes.json`.
- `tests/test_no_leak.py` passes with real CES feature/tensor integration checks and in-memory splitter checks; no CES participant fold was generated.

## Review gate

Review `results/ces_v3/PREREGISTRATION.md`, `results/ces_v3/raw_daily_v3_manifest.json`, `results/ces_v3/phase0_audit.json`, `results/ces_v3/domain_options.json`, and the Phase 1 shape summaries. Stop here; model training, evaluation folds, and GRL domain selection await project-owner approval.

## Limitations to carry forward

- The old runner and its exact 29-feature manifest were lost/unavailable, so any historical result comparison is not exact and belongs only in historical discussion, never in v3 result tables.
- The CES survey labels are self-reported and repeated daily rows from the same participant are dependent; the effective sample size is closer to participant count than window count.
- The 88 dictionary-defined features include platform-specific channels and substantial missingness. Fourteen participants have both OS values in their sensing history; any OS domain definition must be approved before GRL evaluation. Coverage figures are descriptive only; any future data-driven filtering must be learned within outer-training participants.
- This phase checks protocol plumbing and describes the data. It establishes no predictive performance or superiority over prior research.
