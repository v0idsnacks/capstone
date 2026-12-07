"""CES-specific masked-sensing pretraining followed by PHQ-4 fine-tuning.

The self-supervised encoder sees sensing windows from training participants
only. Validation is used for epoch selection, and the test participants are
kept out of both pretraining and supervised fitting.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import ces_cuda_experiment as base


HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "ssl_transfer"
ARTIFACTS = HERE / "artifacts" / "ssl_transfer"
FRESH_SPLIT_SEED = 20261209


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Encoder(nn.Module):
    def __init__(self, n_features: int = 35, d_model: int = 64):
        super().__init__()
        self.projection = nn.Linear(n_features * 2, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position = nn.Parameter(torch.randn(1, base.HISTORY_DAYS + 1, d_model) * .02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=.15,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        seq = self.projection(torch.cat([values, masks], dim=-1))
        cls = self.cls.expand(len(seq), -1, -1)
        seq = torch.cat([cls, seq], dim=1) + self.position
        day_padding = masks.sum(dim=-1) == 0
        padding = torch.cat([torch.zeros((len(seq), 1), device=seq.device, dtype=torch.bool), day_padding], dim=1)
        return self.norm(self.layers(seq, src_key_padding_mask=padding))


class ReconstructionModel(nn.Module):
    def __init__(self, n_features: int = 35):
        super().__init__()
        self.encoder = Encoder(n_features)
        self.decoder = nn.Linear(64, n_features)

    def forward(self, values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(values, masks)[:, 1:]
        return self.decoder(hidden)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(len(base.FEATURES))
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(64, 4))

    def forward(self, summary: torch.Tensor, values: torch.Tensor,
                masks: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(values, masks)
        return self.head(hidden[:, 0])


def split_fresh(pids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, set[str]]:
    # Keep this follow-up's test participants disjoint from the immediately
    # preceding CUDA pilot test group.
    _, _, old_test = base.split_by_participant(pids)
    excluded = set(pids[old_test].tolist())
    eligible_users = np.asarray(sorted(set(np.unique(pids)) - excluded))
    rng = np.random.default_rng(FRESH_SPLIT_SEED)
    users = rng.permutation(eligible_users)
    n_test = max(1, round(len(users) * .15))
    n_val = max(1, round(len(users) * .15))
    test_users = set(users[:n_test])
    val_users = set(users[n_test:n_test + n_val])
    train_users = set(users[n_test + n_val:])
    train = np.flatnonzero(np.isin(pids, list(train_users)))
    val = np.flatnonzero(np.isin(pids, list(val_users)))
    test = np.flatnonzero(np.isin(pids, list(test_users)))
    return train, val, test, excluded


def make_ssl_loader(values: np.ndarray, masks: np.ndarray, batch: int,
                    shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(values), torch.from_numpy(masks))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle,
                      pin_memory=torch.cuda.is_available())


def pretrain(values: np.ndarray, masks: np.ndarray, device: torch.device,
             seed: int, epochs: int, batch: int) -> Encoder:
    set_seed(seed)
    model = ReconstructionModel(len(base.FEATURES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-4)
    loader = make_ssl_loader(values, masks, batch, True)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, entries = 0.0, 0
        for x, observed in loader:
            x = x.to(device, non_blocking=True)
            observed = observed.to(device, non_blocking=True)
            corruption = (torch.rand_like(x) < .20) & (observed > 0)
            # Mask a random subset of observed feature/day cells; never create
            # new observations and never expose PHQ-4 labels to pretraining.
            input_mask = observed.masked_fill(corruption, 0)
            input_values = x.masked_fill(corruption, 0)
            reconstructed = model(input_values, input_mask)
            denom = corruption.sum().clamp_min(1)
            loss = (((reconstructed - x) ** 2) * corruption).sum() / denom
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * int(denom)
            entries += int(denom)
        print(f"  SSL seed={seed} epoch={epoch}/{epochs} masked_MSE={loss_sum/max(1,entries):.5f}", flush=True)
    return model.encoder


def fit_classifier(kind: str, initial_encoder: Encoder | None,
                   train_data: tuple[np.ndarray, ...], val_data: tuple[np.ndarray, ...],
                   device: torch.device, epochs: int, patience: int,
                   batch: int, seed: int) -> tuple[Classifier, int, dict[str, Any]]:
    set_seed(seed)
    ts, tv, tm, ty = train_data
    vs, vv, vm, vy = val_data
    model = Classifier().to(device)
    if initial_encoder is not None:
        model.encoder.load_state_dict(initial_encoder.state_dict())
    train_loader = base.make_loader(ts, tv, tm, ty, batch, True)
    val_loader = base.make_loader(vs, vv, vm, vy, batch * 2, False)
    loss_weight = base.class_weights(ty, True, device)
    criterion = nn.CrossEntropyLoss(weight=loss_weight)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 1.5e-4},
        {"params": model.head.parameters(), "lr": 7e-4},
    ], weight_decay=2e-4)
    best_state, best_score, best_epoch, stale = None, -1.0, 1, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for summary, values, masks, y in train_loader:
            summary = summary.to(device, non_blocking=True)
            values = values.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(summary, values, masks), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        probs, yv = base.predict(model, val_loader, device, "transformer")
        score = base.metrics(yv, probs.argmax(axis=1))["balanced_accuracy"]
        print(f"  {kind} fine-tune epoch={epoch}/{epochs} val_BA={score:.4f}", flush=True)
        if score > best_score + 1e-5:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("No validation checkpoint was created")
    model.load_state_dict(best_state)
    probs, yv = base.predict(model, val_loader, device, "transformer")
    return model, best_epoch, base.metrics(yv, probs.argmax(axis=1))


def train_final(kind: str, train_data: tuple[np.ndarray, ...],
                test_data: tuple[np.ndarray, ...], device: torch.device,
                epochs: int, pretrain_epochs: int, batch: int,
                seeds: tuple[int, ...], ssl_values: np.ndarray | None,
                ssl_masks: np.ndarray | None) -> tuple[dict[str, Any], np.ndarray]:
    ts, tv, tm, ty = train_data
    xs, xv, xm, xy = test_data
    loader = base.make_loader(ts, tv, tm, ty, batch, True)
    test_loader = base.make_loader(xs, xv, xm, xy, batch * 2, False)
    weights = base.class_weights(ty, True, device)
    all_probs, individual = [], []
    for seed in seeds:
        if kind == "ssl_transfer":
            assert ssl_values is not None and ssl_masks is not None
            encoder = pretrain(ssl_values, ssl_masks, device, seed, pretrain_epochs, batch)
        else:
            encoder = None
        set_seed(seed)
        model = Classifier().to(device)
        if encoder is not None:
            model.encoder.load_state_dict(encoder.state_dict())
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": 1.5e-4},
            {"params": model.head.parameters(), "lr": 7e-4},
        ], weight_decay=2e-4)
        for _ in range(epochs):
            model.train()
            for summary, values, masks, y in loader:
                summary = summary.to(device, non_blocking=True)
                values = values.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(summary, values, masks), y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        probs, test_y = base.predict(model, test_loader, device, "transformer")
        all_probs.append(probs)
        individual.append(base.metrics(test_y, probs.argmax(axis=1)))
        print(f"  final {kind} seed={seed} test_acc={individual[-1]['accuracy']:.4f} "
              f"test_BA={individual[-1]['balanced_accuracy']:.4f}", flush=True)
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": kind, "state_dict": model.state_dict(), "seed": seed,
                    "features": list(base.FEATURES), "classes": list(base.CLASS_NAMES)},
                   ARTIFACTS / f"{kind}_seed{seed}.pt")
    mean_probs = np.mean(all_probs, axis=0)
    return {"individual_seed_metrics": individual,
            "ensemble_metrics": base.metrics(test_y, mean_probs.argmax(axis=1)),
            "epochs": epochs, "seeds": list(seeds)}, mean_probs


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    daily = base.load_daily()
    x, y, pids, _ = base.build_windows(daily)
    train_idx, val_idx, test_idx, prior_test_users = split_fresh(pids)
    print(f"Windows={len(y):,}; participants excluded from prior pilot test={len(prior_test_users)}; "
          f"new train/val/test participants="
          f"{len(np.unique(pids[train_idx]))}/{len(np.unique(pids[val_idx]))}/{len(np.unique(pids[test_idx]))}", flush=True)

    stats = base.fit_daily_scaler(x, train_idx)
    values, masks, summary = base.transform_windows(x, stats)
    summary_mean = summary[train_idx].mean(axis=0)
    summary_scale = summary[train_idx].std(axis=0)
    summary_scale[summary_scale < 1e-6] = 1
    summary = np.clip((summary - summary_mean) / summary_scale, -8, 8).astype(np.float32)

    def pack(idx: np.ndarray) -> tuple[np.ndarray, ...]:
        return summary[idx], values[idx], masks[idx], y[idx]

    train, val, test = pack(train_idx), pack(val_idx), pack(test_idx)
    ssl_encoder = pretrain(values[train_idx], masks[train_idx], device, 42,
                           args.pretrain_epochs, args.batch_size)
    _, scratch_epoch, scratch_val = fit_classifier(
        "scratch", None, train, val, device, args.finetune_epochs,
        args.patience, args.batch_size, 42)
    _, ssl_epoch, ssl_val = fit_classifier(
        "ssl_transfer", ssl_encoder, train, val, device, args.finetune_epochs,
        args.patience, args.batch_size, 42)
    selected = "ssl_transfer" if (ssl_val["balanced_accuracy"], ssl_val["macro_f1"]) > \
        (scratch_val["balanced_accuracy"], scratch_val["macro_f1"]) else "scratch"
    print(f"Validation selection: {selected}; scratch BA={scratch_val['balanced_accuracy']:.4f}; "
          f"SSL BA={ssl_val['balanced_accuracy']:.4f}", flush=True)

    # Refit train-only preprocessing on train+validation; test participants remain excluded.
    trainval_idx = np.concatenate([train_idx, val_idx])
    final_stats = base.fit_daily_scaler(x, trainval_idx)
    fvalues, fmasks, fsummary = base.transform_windows(x, final_stats)
    fmean, fscale = fsummary[trainval_idx].mean(axis=0), fsummary[trainval_idx].std(axis=0)
    fscale[fscale < 1e-6] = 1
    fsummary = np.clip((fsummary - fmean) / fscale, -8, 8).astype(np.float32)
    final_train = (fsummary[trainval_idx], fvalues[trainval_idx], fmasks[trainval_idx], y[trainval_idx])
    final_test = (fsummary[test_idx], fvalues[test_idx], fmasks[test_idx], y[test_idx])
    # Final self-supervised pretraining uses only the final training participants,
    # now including validation participants after all choices have been frozen.
    control, control_probs = train_final(
        "scratch", final_train, final_test, device, scratch_epoch,
        args.pretrain_epochs, args.batch_size, tuple(args.seeds), None, None)
    transfer, transfer_probs = train_final(
        "ssl_transfer", final_train, final_test, device, ssl_epoch,
        args.pretrain_epochs, args.batch_size, tuple(args.seeds),
        fvalues[trainval_idx], fmasks[trainval_idx])

    OUT.mkdir(parents=True, exist_ok=True)
    pred = transfer_probs.argmax(axis=1)
    import pandas as pd
    pd.DataFrame({"y_true": y[test_idx], "y_pred": pred,
                  **{f"prob_{base.CLASS_NAMES[c]}": transfer_probs[:, c]
                     for c in base.CLASSES}}).to_csv(OUT / "test_predictions.csv", index=False)
    report = {
        "experiment": "CES train-participant-only masked-sensing self-supervised pretraining, then PHQ-4 fine-tuning",
        "dataset": "local full CES release", "participants": int(len(np.unique(pids)),),
        "windows_total": int(len(y)), "features": list(base.FEATURES),
        "label_ranges": list(base.CLASS_NAMES), "history_days": base.HISTORY_DAYS,
        "survey_day_and_future_excluded": True,
        "split": "new 70/15/15 participant split seed 20261209; excludes 33 participants from immediately preceding CUDA pilot test group",
        "split_participants": {"train": int(len(np.unique(pids[train_idx])),),
                               "validation": int(len(np.unique(pids[val_idx])),),
                               "test": int(len(np.unique(pids[test_idx])),)},
        "test_class_counts": {base.CLASS_NAMES[c]: int(np.sum(y[test_idx] == c)) for c in base.CLASSES},
        "pretraining": {"task": "masked 20% reconstruction of observed daily feature cells",
                        "epochs": args.pretrain_epochs,
                        "allowed_data": "training participants' sensing only; no PHQ-4 labels used"},
        "validation": {"scratch_transformer": {"best_epoch": scratch_epoch, **scratch_val},
                       "ssl_transfer_transformer": {"best_epoch": ssl_epoch, **ssl_val},
                       "selected": selected},
        "test": {"scratch_transformer": control, "ssl_transfer_transformer": transfer,
                 "delta_ssl_minus_scratch": {
                     metric: float(transfer["ensemble_metrics"][metric] - control["ensemble_metrics"][metric])
                     for metric in ("accuracy", "balanced_accuracy", "macro_f1")}},
        "cuda": {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                 "runtime": torch.version.cuda},
        "limitations": [
            "One grouped holdout is exploratory; repeated grouped cross-validation is needed for a stable gain claim.",
            "This protocol differs from I-HOPE's published personalized within-person evaluation and does not support a direct 91% accuracy comparison.",
            "Self-supervised pretraining on CES may not help at this dataset size; the supervised-from-scratch Transformer is included as a control.",
        ],
    }
    (OUT / "ces_ssl_transfer_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(ARTIFACTS / "preprocessing.npz", low=final_stats[0], high=final_stats[1],
                        mean=final_stats[2], scale=final_stats[3],
                        summary_mean=fmean, summary_scale=fscale)
    print(json.dumps({"validation_selected": selected,
                      "scratch": control["ensemble_metrics"],
                      "ssl_transfer": transfer["ensemble_metrics"],
                      "delta": report["test"]["delta_ssl_minus_scratch"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
