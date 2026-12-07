"""GPU CES experiment: participant-disjoint, 28-day prior-only PHQ-4 prediction.

This is a fresh, isolated experiment inspired by I-HOPE's CES feature set. It
does not modify CES source data or the upstream I-HOPE/GLOBEM repositories.
The paper's 91% within-person result is not directly comparable to this
participant-disjoint forecasting-style evaluation.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[3]
CES = ROOT / "data" / "CES_DATASET"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ARTIFACTS = HERE / "artifacts"
HISTORY_DAYS = 28
SPLIT_SEED = 20261208
CLASSES = (0, 1, 2, 3)
CLASS_NAMES = ("Normal_0_3", "Mild_4_6", "Moderate_7_9", "Severe_10_12")

# 35 CES daily features used in I-HOPE, with its engineered ratios included.
FEATURES = (
    "act_on_bike_ep_0", "act_on_foot_ep_0", "act_running_ep_0", "act_still_ep_0",
    "act_walking_ep_0", "audio_convo_duration_ep_0", "call_ratio",
    "loc_food_audio_voice", "loc_home_audio_voice", "loc_social_audio_voice",
    "loc_other_dorm_audio_voice", "loc_self_dorm_audio_voice", "loc_study_audio_voice",
    "loc_food_convo_duration", "loc_home_convo_duration", "loc_other_dorm_convo_duration",
    "loc_social_convo_duration", "loc_study_convo_duration", "loc_self_dorm_convo_duration",
    "loc_home_dur", "loc_leisure_dur", "loc_other_dorm_dur", "loc_self_dorm_dur",
    "loc_social_dur", "loc_study_dur", "loc_workout_dur", "loc_home_unlock_ratio",
    "loc_other_dorm_unlock_ratio", "loc_self_dorm_unlock_ratio", "loc_social_unlock_ratio",
    "loc_study_unlock_ratio", "sleep_duration", "sleep_end_minus_start",
    "unlock_ratio", "sleep_heathkit_dur",
)

RAW_COLUMNS = tuple(dict.fromkeys((
    "uid", "day", *[f for f in FEATURES if f not in {
        "call_ratio", "loc_home_unlock_ratio", "loc_other_dorm_unlock_ratio",
        "loc_self_dorm_unlock_ratio", "loc_social_unlock_ratio",
        "loc_study_unlock_ratio", "sleep_end_minus_start", "unlock_ratio",
    }],
    "call_in_num_ep_0", "call_out_num_ep_0", "call_in_duration_ep_0", "call_out_duration_ep_0",
    "loc_home_unlock_num", "loc_home_unlock_duration",
    "loc_other_dorm_unlock_num", "loc_other_dorm_unlock_duration",
    "loc_self_dorm_unlock_num", "loc_self_dorm_unlock_duration",
    "loc_social_unlock_num", "loc_social_unlock_duration",
    "loc_study_unlock_num", "loc_study_unlock_duration",
    "sleep_end", "sleep_start", "unlock_num_ep_0", "unlock_duration_ep_0",
)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    return numerator.div(denominator.where(denominator > 0))


def phq4_class(score: float) -> int | None:
    if 0 <= score <= 3:
        return 0
    if 4 <= score <= 6:
        return 1
    if 7 <= score <= 9:
        return 2
    if 10 <= score <= 12:
        return 3
    return None


def load_daily() -> pd.DataFrame:
    path = CES / "Sensing" / "sensing.csv"
    header = pd.read_csv(path, nrows=0).columns
    missing = sorted(set(RAW_COLUMNS) - set(header))
    if missing:
        raise ValueError(f"CES daily sensing file is missing needed columns: {missing}")
    daily = pd.read_csv(path, usecols=list(RAW_COLUMNS), low_memory=False)
    daily["uid"] = daily["uid"].astype(str)
    daily["day"] = pd.to_datetime(daily["day"].astype(str), format="%Y%m%d", errors="coerce")
    daily = daily.dropna(subset=["uid", "day"]).sort_values(["uid", "day"])
    daily = daily.drop_duplicates(["uid", "day"], keep="last").copy()
    numeric = [c for c in daily.columns if c not in ("uid", "day")]
    daily[numeric] = daily[numeric].apply(pd.to_numeric, errors="coerce")
    daily["call_ratio"] = safe_ratio(
        daily["call_in_num_ep_0"] + daily["call_out_num_ep_0"],
        daily["call_in_duration_ep_0"] + daily["call_out_duration_ep_0"],
    )
    for place in ("home", "other_dorm", "self_dorm", "social", "study"):
        daily[f"loc_{place}_unlock_ratio"] = safe_ratio(
            daily[f"loc_{place}_unlock_num"], daily[f"loc_{place}_unlock_duration"])
    daily["sleep_end_minus_start"] = daily["sleep_end"] - daily["sleep_start"]
    daily["unlock_ratio"] = safe_ratio(daily["unlock_num_ep_0"], daily["unlock_duration_ep_0"])
    return daily[["uid", "day", *FEATURES]]


def build_windows(daily: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ema_path = CES / "EMA" / "general_ema.csv"
    ema = pd.read_csv(ema_path, usecols=["uid", "day", "phq4_score"], low_memory=False)
    ema["uid"] = ema["uid"].astype(str)
    ema["day"] = pd.to_datetime(ema["day"].astype(str), format="%Y%m%d", errors="coerce")
    ema["phq4_score"] = pd.to_numeric(ema["phq4_score"], errors="coerce")
    ema = ema.dropna(subset=["uid", "day", "phq4_score"]).sort_values(["uid", "day"])
    ema["label"] = ema["phq4_score"].map(phq4_class)
    ema = ema.dropna(subset=["label"]).drop_duplicates(["uid", "day"], keep="last")

    # Integer day keys make 28-day strictly-prior lookups quick and explicit.
    day_lookup: dict[str, dict[int, np.ndarray]] = {}
    for uid, frame in daily.groupby("uid", sort=False):
        days = frame["day"].to_numpy(dtype="datetime64[D]").astype(np.int64)
        values = frame[list(FEATURES)].to_numpy(dtype=np.float32)
        day_lookup[str(uid)] = {int(d): values[i] for i, d in enumerate(days)}

    xs: list[np.ndarray] = []
    ys: list[int] = []
    pids: list[str] = []
    survey_days: list[str] = []
    for row in ema.itertuples(index=False):
        table = day_lookup.get(str(row.uid))
        if not table:
            continue
        end_day = int(row.day.to_datetime64().astype("datetime64[D]").astype(np.int64))
        window = np.full((HISTORY_DAYS, len(FEATURES)), np.nan, dtype=np.float32)
        for offset, day_key in enumerate(range(end_day - HISTORY_DAYS, end_day)):
            value = table.get(day_key)
            if value is not None:
                window[offset] = value
        if np.isfinite(window).any():
            xs.append(window)
            ys.append(int(row.label))
            pids.append(str(row.uid))
            survey_days.append(str(row.day.date()))
    return (np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(pids),
            np.asarray(survey_days))


def split_by_participant(pids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    users = np.unique(pids)
    rng = np.random.default_rng(SPLIT_SEED)
    users = rng.permutation(users)
    n_test = max(1, round(len(users) * .15))
    n_val = max(1, round(len(users) * .15))
    test_users = set(users[:n_test])
    val_users = set(users[n_test:n_test + n_val])
    train_users = set(users[n_test + n_val:])
    tr = np.flatnonzero(np.isin(pids, list(train_users)))
    va = np.flatnonzero(np.isin(pids, list(val_users)))
    te = np.flatnonzero(np.isin(pids, list(test_users)))
    assert not (train_users & val_users or train_users & test_users or val_users & test_users)
    return tr, va, te


def fit_daily_scaler(x: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train = x[train_idx].reshape(-1, x.shape[-1])
    with np.errstate(all="ignore"):
        lo = np.nanquantile(train, .01, axis=0)
        hi = np.nanquantile(train, .99, axis=0)
        clipped = np.clip(train, lo, hi)
        mean = np.nanmean(clipped, axis=0)
        scale = np.nanstd(clipped, axis=0)
    lo[~np.isfinite(lo)] = 0
    hi[~np.isfinite(hi)] = 0
    mean[~np.isfinite(mean)] = 0
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1
    return lo.astype(np.float32), hi.astype(np.float32), mean.astype(np.float32), scale.astype(np.float32)


def transform_windows(x: np.ndarray, stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo, hi, mean, scale = stats
    mask = np.isfinite(x)
    z = np.clip((np.clip(x, lo, hi) - mean) / scale, -6, 6)
    z = np.where(mask, z, 0).astype(np.float32)
    # Mean, variability, and observed-day coverage retain both level and temporal stability.
    count = mask.sum(axis=1)
    avg = np.divide(np.where(mask, z, 0).sum(axis=1), count,
                    out=np.zeros((len(x), x.shape[-1]), dtype=np.float32), where=count > 0)
    sq = np.where(mask, (z - avg[:, None, :]) ** 2, 0).sum(axis=1)
    std = np.sqrt(np.divide(sq, count, out=np.zeros_like(avg), where=count > 0))
    coverage = mask.mean(axis=1).astype(np.float32)
    summary = np.concatenate([avg, std, coverage], axis=1).astype(np.float32)
    return z, mask.astype(np.float32), summary


class SummaryMLP(nn.Module):
    def __init__(self, input_size: int, dropout: float = .25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 4),
        )

    def forward(self, summary: torch.Tensor, values: torch.Tensor | None = None,
                masks: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(summary)


class TemporalTransformer(nn.Module):
    def __init__(self, n_features: int, d_model: int = 64, dropout: float = .2):
        super().__init__()
        self.projection = nn.Linear(n_features * 2, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position = nn.Parameter(torch.randn(1, HISTORY_DAYS + 1, d_model) * .02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 4))

    def forward(self, summary: torch.Tensor, values: torch.Tensor,
                masks: torch.Tensor) -> torch.Tensor:
        seq = self.projection(torch.cat([values, masks], dim=-1))
        cls = self.cls.expand(seq.shape[0], -1, -1)
        seq = torch.cat([cls, seq], dim=1) + self.position
        day_padding = masks.sum(dim=-1) == 0
        padding = torch.cat([torch.zeros((len(seq), 1), device=seq.device, dtype=torch.bool), day_padding], dim=1)
        encoded = self.encoder(seq, src_key_padding_mask=padding)
        return self.head(self.norm(encoded[:, 0]))


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    cm = np.zeros((4, 4), dtype=np.int64)
    for actual, guessed in zip(y, pred):
        cm[int(actual), int(guessed)] += 1
    support = cm.sum(axis=1)
    recall = np.divide(np.diag(cm), support, out=np.zeros(4, dtype=float), where=support > 0)
    precision = np.divide(np.diag(cm), cm.sum(axis=0), out=np.zeros(4, dtype=float), where=cm.sum(axis=0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4, dtype=float), where=(precision + recall) > 0)
    valid = support > 0
    return {
        "accuracy": float(np.trace(cm) / max(1, cm.sum())),
        "balanced_accuracy": float(recall[valid].mean()) if valid.any() else 0.0,
        "macro_f1": float(f1.mean()),
        "class_recall": {CLASS_NAMES[i]: float(recall[i]) for i in CLASSES},
        "class_support": {CLASS_NAMES[i]: int(support[i]) for i in CLASSES},
        "confusion_matrix": cm.tolist(),
    }


def class_weights(y: np.ndarray, enabled: bool, device: torch.device) -> torch.Tensor | None:
    if not enabled:
        return None
    counts = np.bincount(y, minlength=4).astype(np.float32)
    counts[counts == 0] = 1
    weights = len(y) / (4 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_loader(summary: np.ndarray, values: np.ndarray, masks: np.ndarray,
                y: np.ndarray, batch: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(summary), torch.from_numpy(values),
                       torch.from_numpy(masks), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, kind: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for summary, values, masks, y in loader:
        summary = summary.to(device, non_blocking=True)
        values = values.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(summary, values, masks) if kind == "transformer" else model(summary)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def fit_one(kind: str, weighted: bool, train_data: tuple[np.ndarray, ...],
            val_data: tuple[np.ndarray, ...], device: torch.device, epochs: int,
            patience: int, batch: int, seed: int) -> tuple[nn.Module, int, dict[str, Any]]:
    set_seed(seed)
    ts, tv, tm, ty = train_data
    vs, vv, vm, vy = val_data
    model: nn.Module = SummaryMLP(ts.shape[1]) if kind == "mlp" else TemporalTransformer(tv.shape[-1])
    model.to(device)
    loss_weights = class_weights(ty, weighted, device)
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
    train_loader = make_loader(ts, tv, tm, ty, batch, True)
    val_loader = make_loader(vs, vv, vm, vy, batch * 2, False)
    best_score = -1.0
    best_epoch = 1
    best_state = None
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for summary, values, masks, yb in train_loader:
            summary = summary.to(device, non_blocking=True)
            values = values.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(summary, values, masks) if kind == "transformer" else model(summary)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val_probs, val_y = predict(model, val_loader, device, kind)
        val_metrics = metrics(val_y, val_probs.argmax(axis=1))
        score = val_metrics["balanced_accuracy"]
        print(f"  {kind} weighted={weighted} epoch={epoch} val_BA={score:.4f} val_acc={val_metrics['accuracy']:.4f}", flush=True)
        if score > best_score + 1e-5:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Model training produced no validation checkpoint")
    model.load_state_dict(best_state)
    val_probs, val_y = predict(model, val_loader, device, kind)
    return model, best_epoch, metrics(val_y, val_probs.argmax(axis=1))


def ensemble_final(kind: str, weighted: bool, train_data: tuple[np.ndarray, ...],
                   test_data: tuple[np.ndarray, ...], device: torch.device,
                   epochs: int, batch: int, seeds: tuple[int, ...], save_models: bool) -> tuple[dict[str, Any], np.ndarray]:
    ts, tv, tm, ty = train_data
    xs, xv, xm, xy = test_data
    train_loader = make_loader(ts, tv, tm, ty, batch, True)
    test_loader = make_loader(xs, xv, xm, xy, batch * 2, False)
    weights = class_weights(ty, weighted, device)
    all_probs = []
    individual = []
    for seed in seeds:
        set_seed(seed)
        model: nn.Module = SummaryMLP(ts.shape[1]) if kind == "mlp" else TemporalTransformer(tv.shape[-1])
        model.to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
        for epoch in range(1, epochs + 1):
            model.train()
            for summary, values, masks, yb in train_loader:
                summary = summary.to(device, non_blocking=True)
                values = values.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(summary, values, masks) if kind == "transformer" else model(summary)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        probs, test_y = predict(model, test_loader, device, kind)
        all_probs.append(probs)
        individual.append(metrics(test_y, probs.argmax(axis=1)))
        print(f"  final {kind} seed={seed} test_acc={individual[-1]['accuracy']:.4f} test_BA={individual[-1]['balanced_accuracy']:.4f}", flush=True)
        if save_models:
            ARTIFACTS.mkdir(parents=True, exist_ok=True)
            torch.save({"kind": kind, "state_dict": model.state_dict(), "seed": seed,
                        "classes": list(CLASS_NAMES), "features": list(FEATURES)},
                       ARTIFACTS / f"{kind}_{'balanced' if weighted else 'unweighted'}_seed{seed}.pt")
    mean_probs = np.mean(all_probs, axis=0)
    return {"individual_seed_metrics": individual,
            "ensemble_metrics": metrics(test_y, mean_probs.argmax(axis=1)),
            "epochs": epochs, "seeds": list(seeds)}, mean_probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)}; VRAM total={torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB", flush=True)

    print("Loading CES daily sensing and EMA...", flush=True)
    daily = load_daily()
    x, y, pids, survey_days = build_windows(daily)
    train_idx, val_idx, test_idx = split_by_participant(pids)
    print(f"Built {len(y):,} windows from {len(np.unique(pids))} participants; train/val/test participants="
          f"{len(np.unique(pids[train_idx]))}/{len(np.unique(pids[val_idx]))}/{len(np.unique(pids[test_idx]))}", flush=True)

    scaler = fit_daily_scaler(x, train_idx)
    values, masks, summary = transform_windows(x, scaler)
    summary_mean = summary[train_idx].mean(axis=0)
    summary_scale = summary[train_idx].std(axis=0)
    summary_scale[summary_scale < 1e-6] = 1
    summary = np.clip((summary - summary_mean) / summary_scale, -8, 8).astype(np.float32)

    def pack(idx: np.ndarray) -> tuple[np.ndarray, ...]:
        return summary[idx], values[idx], masks[idx], y[idx]

    train_data, val_data, test_data = pack(train_idx), pack(val_idx), pack(test_idx)
    candidates = []
    for kind in ("mlp", "transformer"):
        for weighted in (False, True):
            print(f"\nValidation selection: {kind}, weighted={weighted}", flush=True)
            _, best_epoch, val_score = fit_one(kind, weighted, train_data, val_data, device,
                                               args.epochs, args.patience, args.batch_size, 42)
            candidates.append({"kind": kind, "weighted": weighted, "best_epoch": best_epoch,
                               "validation": val_score})
    chosen = max(candidates, key=lambda c: (c["validation"]["balanced_accuracy"],
                                             c["validation"]["macro_f1"]))
    print(f"\nChosen on validation only: {chosen['kind']} weighted={chosen['weighted']} "
          f"epoch={chosen['best_epoch']}; validation_BA={chosen['validation']['balanced_accuracy']:.4f}", flush=True)

    # After model selection, refit preprocessing and both selected/control models on train+validation.
    trainval_idx = np.concatenate([train_idx, val_idx])
    final_scaler = fit_daily_scaler(x, trainval_idx)
    final_values, final_masks, final_summary = transform_windows(x, final_scaler)
    final_summary_mean = final_summary[trainval_idx].mean(axis=0)
    final_summary_scale = final_summary[trainval_idx].std(axis=0)
    final_summary_scale[final_summary_scale < 1e-6] = 1
    final_summary = np.clip((final_summary - final_summary_mean) / final_summary_scale, -8, 8).astype(np.float32)
    final_train = (final_summary[trainval_idx], final_values[trainval_idx],
                   final_masks[trainval_idx], y[trainval_idx])
    final_test = (final_summary[test_idx], final_values[test_idx], final_masks[test_idx], y[test_idx])
    control_epochs = next(c["best_epoch"] for c in candidates if c["kind"] == "mlp" and not c["weighted"])
    control, control_probs = ensemble_final("mlp", False, final_train, final_test, device,
                                             control_epochs, args.batch_size, tuple(args.seeds), False)
    proposed, proposed_probs = ensemble_final(chosen["kind"], chosen["weighted"], final_train,
                                               final_test, device, chosen["best_epoch"],
                                               args.batch_size, tuple(args.seeds), True)

    # Save the fitted normalization parameters with the best-seed model artifacts.
    np.savez_compressed(ARTIFACTS / "preprocessing.npz", lo=final_scaler[0], hi=final_scaler[1],
                        mean=final_scaler[2], scale=final_scaler[3],
                        summary_mean=final_summary_mean, summary_scale=final_summary_scale)
    pred_path = RESULTS / "test_predictions.csv"
    RESULTS.mkdir(parents=True, exist_ok=True)
    prediction = proposed_probs.argmax(axis=1)
    pd.DataFrame({"y_true": y[test_idx], "y_pred": prediction,
                  **{f"prob_{CLASS_NAMES[c]}": proposed_probs[:, c] for c in CLASSES}}).to_csv(pred_path, index=False)

    test_users = np.unique(pids[test_idx])
    split_users = {"train": set(pids[train_idx]), "validation": set(pids[val_idx]),
                   "test": set(pids[test_idx])}
    report = {
        "experiment": "CES prior-only I-HOPE-feature temporal model with CUDA",
        "goal": "Explore improvements under a participant-disjoint evaluation; no guarantee of surpassing published I-HOPE result.",
        "dataset": "local full CES release",
        "published_protocol_match": False,
        "published_result_context": "I-HOPE reports 91% accuracy using personalized within-person evaluation; not a direct comparator to held-out-participant prior-only prediction.",
        "participants": int(len(np.unique(pids))), "windows": int(len(y)),
        "daily_feature_count": int(len(FEATURES)), "daily_feature_names": list(FEATURES),
        "label": {"0": "PHQ-4 0-3", "1": "PHQ-4 4-6", "2": "PHQ-4 7-9", "3": "PHQ-4 10-12"},
        "history_days": HISTORY_DAYS, "survey_day_and_future_excluded": True,
        "split": "single participant-disjoint train/validation/test split (70/15/15 by participants), seed 20261208; model selection on validation only",
        "split_participants": {k: int(len(v)) for k, v in split_users.items()},
        "split_windows": {"train": int(len(train_idx)), "validation": int(len(val_idx)), "test": int(len(test_idx))},
        "test_class_counts": {CLASS_NAMES[c]: int(np.sum(y[test_idx] == c)) for c in CLASSES},
        "selection_candidates": candidates,
        "selected_model": {"kind": chosen["kind"], "class_weighted": chosen["weighted"],
                           "epochs": chosen["best_epoch"], "selected_by": "validation balanced accuracy, then validation macro-F1"},
        "control_raw_feature_summary_mlp": control,
        "selected_candidate": proposed,
        "test_delta_vs_control": {m: float(proposed["ensemble_metrics"][m] - control["ensemble_metrics"][m])
                                  for m in ("accuracy", "balanced_accuracy", "macro_f1")},
        "cuda_device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__, "torch_cuda_runtime": torch.version.cuda,
        "preprocessing": "Train-only 1st/99th percentile clipping, mean/std scaling; missing feature indicators retained; MLP summaries use mean, standard deviation, and observation coverage; no synthetic records.",
        "input_alignment": "Daily CES sensing from [survey date - 28 days, survey date); the survey day and future are excluded.",
        "prediction_file": str(pred_path.relative_to(ROOT)),
        "limitations": [
            "The paper's published 91% accuracy uses personalized within-person evaluation and is not directly comparable to this unseen-participant protocol.",
            "A single grouped holdout is exploratory; repeated grouped cross-validation is needed for a stable improvement claim.",
            "PHQ-4 is a self-reported screening outcome and this model is not a clinical diagnosis.",
            "The RTX 3050 Laptop GPU has 4 GB VRAM; batch size was kept modest.",
        ],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ces_cuda_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nFINAL TEST SUMMARY", flush=True)
    print(json.dumps({"control": control["ensemble_metrics"],
                      "selected": proposed["ensemble_metrics"],
                      "delta": report["test_delta_vs_control"],
                      "test_participants": len(test_users)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
