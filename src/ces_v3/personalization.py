"""Phase 4b episodic FSA-TAST and chronological personalization utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .features import DATA, OUT
from .splits import participant_stratified_folds
from .tensors import CESWindowTensorDataset

ROOT = Path(__file__).resolve().parents[2]
PERSONAL_OUT = ROOT / "results" / "ces_v3" / "personalization"
K_VALUES = (0, 3, 5, 10, 20)


class PatchedTAST(nn.Module):
    """Small transformer over non-overlapping daily sensor patches."""

    def __init__(self, input_features: int = 264, patch_size: int = 4, d_model: int = 48,
                 layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.patch_size = patch_size
        self.projection = nn.Linear(input_features * patch_size, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=96,
                                         dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)
        pe = torch.zeros(1, (28 + patch_size - 1) // patch_size, d_model)
        pos = torch.arange(pe.shape[1], dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div[:pe[0, :, 1::2].shape[-1]])
        self.register_buffer("positional_encoding", pe)

    def forward(self, x):
        n, t, f = x.shape
        pad = (-t) % self.patch_size
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        x = x.reshape(n, -1, self.patch_size * f)
        x = self.projection(x) + self.positional_encoding[:, :x.shape[1]]
        x = self.encoder(x)
        return self.classifier(self.norm(x.mean(dim=1))).squeeze(-1)


class PersonAdapter(nn.Module):
    """At most 96 trainable person-specific affine parameters."""

    def __init__(self, d_model: int = 48, kind: str = "film"):
        super().__init__()
        if kind == "film":
            self.scale = nn.Parameter(torch.ones(d_model))
            self.shift = nn.Parameter(torch.zeros(d_model))
        elif kind == "bias":
            self.shift = nn.Parameter(torch.zeros(d_model))
        else:
            raise ValueError("adapter kind must be film or bias")
        self.kind = kind

    def forward(self, representation):
        if self.kind == "film":
            return representation * self.scale + self.shift
        return representation + self.shift


class AdaptedPatchedTAST(PatchedTAST):
    def __init__(self, *args, adapter_kind: str = "film", **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter = PersonAdapter(48, adapter_kind)
        assert sum(p.numel() for p in self.adapter.parameters()) <= 100

    def forward(self, x):
        n, t, f = x.shape
        pad = (-t) % self.patch_size
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        x = x.reshape(n, -1, self.patch_size * f)
        x = self.projection(x) + self.positional_encoding[:, :x.shape[1]]
        x = self.encoder(x)
        representation = self.adapter(self.norm(x.mean(dim=1)))
        return self.classifier(representation).squeeze(-1)


def eligible_episode_indices(meta: pd.DataFrame, participant: str, purge_days: int = 28):
    """Chronological support/query arrays; no query window starts before purge ends."""
    g = meta.loc[(meta.uid.astype(str) == str(participant)) & meta.eligible].sort_values("survey_day")
    return g.index.to_numpy(dtype=int)


def support_query_indices(meta: pd.DataFrame, indices: np.ndarray, k: int, purge_days: int = 28):
    if k == 0:
        return np.empty(0, dtype=int), indices.copy()
    if len(indices) <= k:
        return indices[:k], np.empty(0, dtype=int)
    support = indices[:k]
    support_end = pd.Timestamp(meta.loc[support[-1], "survey_day"])
    query = indices[k:]
    query = query[(pd.to_datetime(meta.loc[query, "survey_day"]) >= support_end + pd.Timedelta(days=purge_days)).to_numpy()]
    return support, query


def adapt_person(model: nn.Module, adapter: PersonAdapter, support_x: torch.Tensor,
                 support_y: torch.Tensor, steps: int, lr: float):
    """Update adapter only; base model parameters remain frozen."""
    for p in model.parameters():
        p.requires_grad_(False)
    adapter.to(support_x.device)
    for p in adapter.parameters():
        p.requires_grad_(True)
    if len(support_y) == 0:
        return adapter
    opt = torch.optim.SGD(adapter.parameters(), lr=lr)
    model.eval()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(support_x)
        loss = F.binary_cross_entropy_with_logits(logits, support_y)
        loss.backward()
        opt.step()
    return adapter


def per_participant_intercept(logits: np.ndarray, labels: np.ndarray, steps: int = 30, lr: float = 0.05) -> float:
    """Fit a scalar additive logit intercept on support labels only."""
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return 0.0
    b = torch.zeros((), dtype=torch.float32, requires_grad=True)
    z = torch.as_tensor(logits, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.float32)
    opt = torch.optim.SGD([b], lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(z + b, y)
        loss.backward()
        opt.step()
    return float(b.detach())


def episodic_meta_step(model: nn.Module, optimizer: torch.optim.Optimizer, support_x: torch.Tensor,
                       support_y: torch.Tensor, query_x: torch.Tensor, query_y: torch.Tensor,
                       adapter_kind: str = "film", inner_steps: int = 1, inner_lr: float = 1e-3):
    """First-order episodic update: adapt a fresh person adapter, optimize query loss.

    Base model is shared and receives query gradients. Adapter state is discarded
    after each episode; the episode is drawn from one training participant only.
    """
    if not isinstance(model, AdaptedPatchedTAST):
        raise TypeError("episodic_meta_step requires AdaptedPatchedTAST")
    model.adapter = PersonAdapter(48, adapter_kind).to(query_x.device)
    adapter = model.adapter
    optimizer.zero_grad(set_to_none=True)
    for _ in range(inner_steps):
        for p in adapter.parameters():
            p.grad = None
        support_logits = model(support_x)
        support_loss = F.binary_cross_entropy_with_logits(support_logits, support_y)
        support_loss.backward()
        with torch.no_grad():
            for p in adapter.parameters():
                if p.grad is not None:
                    p -= inner_lr * p.grad
                    p.grad = None
    query_logits = model(query_x)
    query_loss = F.binary_cross_entropy_with_logits(query_logits, query_y)
    query_loss.backward()
    optimizer.step()
    return float(query_loss.detach())


def episode_for_participant(meta: pd.DataFrame, participant: str, purge_days: int = 28):
    idx = eligible_episode_indices(meta, participant, purge_days)
    if len(idx) < 2:
        return None
    mid = max(1, len(idx) // 2)
    support = idx[:mid]
    end = pd.Timestamp(meta.loc[support[-1], "survey_day"])
    query = idx[mid:]
    query = query[(pd.to_datetime(meta.loc[query, "survey_day"]) >= end + pd.Timedelta(days=purge_days)).to_numpy()]
    if not len(query):
        return None
    return support, query


def qualification_counts(meta: pd.DataFrame, k_values=K_VALUES, purge_days: int = 28):
    out = {}
    for k in k_values:
        people = 0
        scored = 0
        for uid in meta.uid.astype(str).unique():
            idx = eligible_episode_indices(meta, uid, purge_days)
            support, query = support_query_indices(meta, idx, k, purge_days)
            if len(support) == k and len(query):
                people += 1
                scored += len(query)
        out[str(k)] = {"qualifying_participants": people, "scored_windows": scored}
    return out


def main():
    """Write data-only eligibility counts. Model training/evaluation is a separate explicit step."""
    PERSONAL_OUT.mkdir(parents=True, exist_ok=True)
    dataset = CESWindowTensorDataset()
    summary = {
        "label": "within-person, chronological, NOT comparable to unseen-participant generalization",
        "rows": int(len(dataset.labels)),
        "eligible_rows": int(dataset.eligible_mask.sum()),
        "eligible_participants": int(dataset.labels.loc[dataset.eligible_mask, "uid"].nunique()),
        "qualification_by_k": qualification_counts(dataset.labels.assign(eligible=dataset.eligible_mask)),
        "model_training_run": False,
        "note": "This pre-run audit only counts k-support and post-purge query eligibility; it does not inspect query labels or evaluate models.",
    }
    (PERSONAL_OUT / "phase4b_qualification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
