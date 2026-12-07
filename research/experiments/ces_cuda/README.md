# CES CUDA experiment

This is a separate CUDA-enabled experiment using the local full CES sensing and
EMA release. It leaves the CES source files and both upstream repositories
unchanged.

## Protocol

- Outcome: four PHQ-4 ranges used in the I-HOPE paper (0-3, 4-6, 7-9, 10-12).
- Features: I-HOPE's 35 daily sensing features, including its engineered ratios.
- Inputs: the 28 calendar days strictly before each survey; survey-day and later
  sensing are excluded.
- Split: one 70/15/15 train/validation/test split by participant, seed 20261208.
  Model choice uses validation balanced accuracy; test participants are held out.
- CUDA model: small temporal Transformer candidate and a summary MLP control,
  trained on the RTX 3050 Laptop GPU. Training-only scaling and imputation; no
  synthetic samples.

## Result

The validation search selected a class-weighted summary MLP over the temporal
Transformer. On the held-out participants, the selected model's three-seed
ensemble scored 34.91% accuracy, 26.04% balanced accuracy, and 21.74% macro-F1.
The unweighted MLP control scored 69.20%, 25.48%, and 23.35%, respectively.
Class weighting therefore raised balanced accuracy by 0.56 percentage points,
while lowering accuracy by 34.30 points and macro-F1 by 1.61 points.

The test set's majority class alone has 71.37% accuracy. Neither learned model
beats that accuracy baseline, and the selected model does not improve the
published I-HOPE result. The paper's 91% is from personalized within-person
evaluation; it is not directly comparable to this participant-disjoint,
prior-only experiment. The reported run is an exploratory negative result, not
a reproduction or a superiority claim.

## Run

```powershell
.\.venv\Scripts\python.exe research\experiments\ces_cuda\ces_cuda_experiment.py --epochs 25 --patience 5 --batch-size 128 --seeds 42 101 202
```

Artifacts and metrics are in `artifacts/` and `results/`. The test prediction
file contains predictions only and does not include participant identifiers.

## CES self-supervised transfer follow-up

`ces_ssl_transfer.py` adds a second experiment. It pretrains the same compact
Transformer to reconstruct randomly masked observed sensor values, using
sensing from training participants only and no survey labels. It then fine-tunes
the encoder for PHQ-4. Its from-scratch control uses the same architecture,
features, participants, and supervised objective. The follow-up test participants
are disjoint from the immediately preceding CUDA pilot test group.

Validation selected the transfer model (balanced accuracy 0.3219 vs. 0.3104 for
scratch). On the held-out participants, transfer scored 38.07% accuracy, 27.89%
balanced accuracy, and 23.45% macro-F1; the from-scratch Transformer scored
42.81%, 27.35%, and 24.44%. Transfer gained only 0.54 percentage points in
balanced accuracy, while accuracy fell 4.74 points and macro-F1 fell 0.99 points.
This is a small exploratory result, not a 1% overall win or a direct comparison
with the paper's personalized 91% accuracy.

Results: `results/ssl_transfer/ces_ssl_transfer_results.json`.

Run:

```powershell
.\.venv\Scripts\python.exe research\experiments\ces_cuda\ces_ssl_transfer.py --pretrain-epochs 6 --finetune-epochs 12 --patience 4 --batch-size 128 --seeds 42 101 202
```
