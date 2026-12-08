"""Leakage-safe CES sequence tensors with fold-fitted preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable
import warnings

import numpy as np
import pandas as pd
import torch

from .features import DATA, OUT, MIN_BASELINE_DAYS, WINDOW_DAYS, _dates
from .protocol import assert_window_dates


@dataclass
class WindowTensor:
    """One labeled window; every field is created from dates strictly before survey_day."""
    X_raw: torch.Tensor
    X_personal_deviation: torch.Tensor
    M: torch.Tensor
    Delta: torch.Tensor
    no_prior: torch.Tensor
    baseline_valid: torch.Tensor
    uid: str
    survey_day: pd.Timestamp
    label: float
    window_days: pd.DatetimeIndex
    observed_history_dates: pd.DatetimeIndex
    baseline_dates: pd.DatetimeIndex
    cold_start: bool
    eligible: bool


class TrainOnlyRobustScaler:
    """Median/(p95-p5) scaler whose fit data are explicitly training participants."""

    def __init__(self):
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.training_participants_: frozenset[str] = frozenset()

    def fit(self, store: "CESWindowTensorDataset", training_participant_ids: Iterable[str]):
        train_ids = frozenset(str(uid) for uid in training_participant_ids)
        if not train_ids:
            raise ValueError("training participant IDs are required to fit scaling")
        unknown = train_ids - set(store.daily_by_uid)
        if unknown:
            raise ValueError(f"training IDs absent from sensing data: {len(unknown)}")
        chunks = [store.daily_by_uid[uid][1] for uid in train_ids if uid in store.daily_by_uid]
        chunks = [x for x in chunks if len(x)]
        if not chunks:
            raise ValueError("no daily feature rows for the requested training participants")
        values = np.concatenate(chunks, axis=0).astype(np.float64, copy=False)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            center = np.nanmedian(values, axis=0)
            p05 = np.nanpercentile(values, 5, axis=0)
            p95 = np.nanpercentile(values, 95, axis=0)
        center[~np.isfinite(center)] = 0.0
        scale = p95 - p05
        scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
        self.center_ = center.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        self.training_participants_ = train_ids
        return self

    def transform(self, values: np.ndarray, observed_mask: np.ndarray) -> torch.Tensor:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("fit the scaler on outer-training participants before transform")
        scaled = (values - self.center_[None, :]) / self.scale_[None, :]
        scaled = np.where(observed_mask, np.clip(scaled, -5.0, 5.0), 0.0)
        scaled[~np.isfinite(scaled)] = 0.0
        return torch.as_tensor(scaled, dtype=torch.float32)


class CESWindowTensorDataset:
    """Lazy per-window CES sequence builder; no fold or model is created here."""

    def __init__(
        self,
        data_dir: Path = DATA,
        manifest_path: Path = OUT / "raw_daily_v3_manifest.json",
        participant_ids: Iterable[str] | None = None,
    ):
        self.data_dir = Path(data_dir)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.feature_rows = manifest["features"]
        self.feature_names = [row["name"] for row in self.feature_rows]
        if len(self.feature_names) != 88:
            raise ValueError("raw_daily_v3 requires exactly 88 feature channels")
        self.participant_filter = None if participant_ids is None else set(map(str, participant_ids))

        sensing_names = [row["name"] for row in self.feature_rows if row["source"].endswith("sensing.csv")]
        step_names = [row["name"] for row in self.feature_rows if row["source"].endswith("steps.csv")]
        sensing = pd.read_csv(self.data_dir / "Sensing" / "sensing.csv", usecols=["uid", "day"] + sensing_names, low_memory=False)
        steps = pd.read_csv(self.data_dir / "Sensing" / "steps.csv", usecols=["uid", "day"] + step_names, low_memory=False)
        sensing["date"] = _dates(sensing["day"])
        steps["date"] = _dates(steps["day"])
        daily = sensing[["uid", "date"] + sensing_names].merge(
            steps[["uid", "date"] + step_names], on=["uid", "date"], how="outer", validate="one_to_one"
        ).sort_values(["uid", "date"], kind="stable")
        for name in self.feature_names:
            daily[name] = pd.to_numeric(daily[name], errors="coerce")
        if self.participant_filter is not None:
            daily = daily[daily["uid"].isin(self.participant_filter)]
            sensing = sensing[sensing["uid"].isin(self.participant_filter)]

        self.daily_by_uid: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] = {}
        for uid, group in daily.groupby("uid", sort=False):
            group = group.reset_index(drop=True)
            self.daily_by_uid[str(uid)] = (
                pd.DatetimeIndex(group["date"]),
                group[self.feature_names].to_numpy(dtype=np.float32, na_value=np.nan),
            )
        self.sensing_dates_by_uid = {
            str(uid): pd.DatetimeIndex(group["date"].dropna().unique()).sort_values()
            for uid, group in sensing.groupby("uid", sort=False)
        }
        ema = pd.read_csv(self.data_dir / "EMA" / "general_ema.csv", usecols=["uid", "day", "phq4_score"], low_memory=False)
        ema["date"] = _dates(ema["day"])
        labels = ema.loc[ema["phq4_score"].notna() & ema["date"].notna(), ["uid", "date", "phq4_score"]].copy()
        labels["phq4_score"] = pd.to_numeric(labels["phq4_score"], errors="coerce")
        labels = labels.dropna(subset=["phq4_score"])
        if self.participant_filter is not None:
            labels = labels[labels["uid"].isin(self.participant_filter)]
        self.labels = labels.sort_values(["uid", "date"], kind="stable").reset_index(drop=True)
        self.cold_start_mask = np.zeros(len(self.labels), dtype=bool)
        self.eligible_mask = np.zeros(len(self.labels), dtype=bool)
        self.no_prior_mask = np.zeros(len(self.labels), dtype=bool)
        for i, row in enumerate(self.labels.itertuples(index=False)):
            dates, values = self.daily_by_uid.get(str(row.uid), (pd.DatetimeIndex([]), np.empty((0, len(self.feature_names)))))
            t = pd.Timestamp(row.date).normalize()
            history = pd.date_range(t - pd.Timedelta(days=WINDOW_DAYS), t - pd.Timedelta(days=1), freq="D")
            hist_idx = np.flatnonzero((dates >= history[0]) & (dates < t))
            observed_days = np.isfinite(values[hist_idx]).any(axis=1) if len(hist_idx) else np.array([], dtype=bool)
            history_valid = int(observed_days.sum())
            base_cutoff = t - pd.Timedelta(days=29)
            sense_dates = self.sensing_dates_by_uid.get(str(row.uid), pd.DatetimeIndex([]))
            baseline_days = int(sense_dates.searchsorted(base_cutoff, side="right"))
            self.cold_start_mask[i] = baseline_days < MIN_BASELINE_DAYS
            self.no_prior_mask[i] = history_valid == 0
            self.eligible_mask[i] = history_valid > 0 and baseline_days >= MIN_BASELINE_DAYS

    def __len__(self) -> int:
        return len(self.labels)

    def window(self, index: int, raw_scaler: TrainOnlyRobustScaler) -> WindowTensor:
        row = self.labels.iloc[int(index)]
        uid = str(row["uid"])
        survey_day = pd.Timestamp(row["date"]).normalize()
        dates, values = self.daily_by_uid.get(uid, (pd.DatetimeIndex([]), np.empty((0, len(self.feature_names)), dtype=np.float32)))
        window_days = pd.date_range(survey_day - pd.Timedelta(days=WINDOW_DAYS), survey_day - pd.Timedelta(days=1), freq="D")
        day_lookup = {pd.Timestamp(day).normalize(): pos for pos, day in enumerate(dates)}
        window = np.full((WINDOW_DAYS, len(self.feature_names)), np.nan, dtype=np.float32)
        observed_history_dates = []
        for ti, day in enumerate(window_days):
            source_i = day_lookup.get(day)
            if source_i is not None:
                window[ti] = values[source_i]
                if np.isfinite(values[source_i]).any():
                    observed_history_dates.append(day)
        mask = np.isfinite(window)
        sense_dates = self.sensing_dates_by_uid.get(uid, pd.DatetimeIndex([]))
        baseline_cutoff = survey_day - pd.Timedelta(days=29)
        baseline_end = int(dates.searchsorted(baseline_cutoff, side="right"))
        baseline_dates = dates[:baseline_end]
        assert_window_dates(survey_day, window_days[mask.any(axis=1)], baseline_dates)

        baseline = values[:baseline_end]
        base_mask = np.isfinite(baseline)
        baseline_counts = base_mask.sum(axis=0)
        baseline_valid = baseline_counts >= MIN_BASELINE_DAYS
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            med = np.nanmedian(baseline, axis=0) if len(baseline) else np.full(len(self.feature_names), np.nan)
            mad = np.nanmedian(np.abs(baseline - med), axis=0) if len(baseline) else np.full(len(self.feature_names), np.nan)
        baseline_valid &= np.isfinite(med) & np.isfinite(mad)
        mad_scale = np.where(np.isfinite(mad) & (mad > 0), mad, 1.0)
        dev = (window - med[None, :]) / mad_scale[None, :]
        dev[:, ~baseline_valid] = np.nan
        dev = np.where(mask, np.clip(dev, -5.0, 5.0), 0.0)
        dev[~np.isfinite(dev)] = 0.0

        delta = np.ones_like(window, dtype=np.float32)
        no_prior = np.ones_like(mask, dtype=bool)
        for f in range(window.shape[1]):
            last_valid = None
            for ti in range(WINDOW_DAYS):
                if mask[ti, f]:
                    delta[ti, f] = 0.0
                    no_prior[ti, f] = False
                    last_valid = ti
                elif last_valid is not None:
                    delta[ti, f] = min(ti - last_valid, WINDOW_DAYS) / float(WINDOW_DAYS)
                    no_prior[ti, f] = False
                else:
                    delta[ti, f] = 1.0
                    no_prior[ti, f] = True

        X_raw = raw_scaler.transform(window, mask)
        return WindowTensor(
            X_raw=X_raw,
            X_personal_deviation=torch.as_tensor(dev, dtype=torch.float32),
            M=torch.as_tensor(mask, dtype=torch.bool),
            Delta=torch.as_tensor(delta, dtype=torch.float32),
            no_prior=torch.as_tensor(no_prior, dtype=torch.bool),
            baseline_valid=torch.as_tensor(baseline_valid, dtype=torch.bool),
            uid=uid,
            survey_day=survey_day,
            label=float(row["phq4_score"]),
            window_days=window_days,
            observed_history_dates=pd.DatetimeIndex(observed_history_dates),
            baseline_dates=baseline_dates,
            cold_start=bool(self.cold_start_mask[index]),
            eligible=bool(self.eligible_mask[index]),
        )

    def summary_shapes(self) -> dict:
        n, t, f = len(self), WINDOW_DAYS, len(self.feature_names)
        return {
            "rows": n,
            "participants": int(self.labels["uid"].nunique()),
            "cold_start_rows": int(self.cold_start_mask.sum()),
            "cold_start_participants": int(self.labels.loc[self.cold_start_mask, "uid"].nunique()),
            "no_prior_rows": int(self.no_prior_mask.sum()),
            "eligible_rows": int(self.eligible_mask.sum()),
            "per_window_shapes": {"X_raw": [t, f], "X_personal_deviation": [t, f], "M": [t, f], "Delta": [t, f], "no_prior": [t, f]},
            "lazy_full_dataset_shapes": {"X_raw": [n, t, f], "X_personal_deviation": [n, t, f], "M": [n, t, f], "Delta": [n, t, f], "no_prior": [n, t, f]},
            "status": "lazy tensor construction; requires explicit outer-training IDs before raw scaling; no model or fold was run",
        }


if __name__ == "__main__":
    dataset = CESWindowTensorDataset()
    summary = dataset.summary_shapes()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase1_tensor_shapes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
