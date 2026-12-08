"""Participant-grouped stratified folds implemented with stdlib, NumPy and pandas."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .protocol import assert_participant_disjoint


@dataclass(frozen=True)
class ParticipantFold:
    seed: int
    fold: int
    train_participants: tuple[str, ...]
    test_participants: tuple[str, ...]


def _max_phq4_class(labels: pd.DataFrame, uid_col: str, score_col: str) -> pd.Series:
    scores = pd.to_numeric(labels[score_col], errors="coerce")
    if scores.isna().any() or (~scores.between(0, 12)).any():
        raise ValueError("PHQ-4 labels must be observed scores in [0, 12]")
    classes = pd.cut(scores, [-0.1, 3, 6, 9, 12], labels=[0, 1, 2, 3]).astype(int)
    by_window = pd.DataFrame({uid_col: labels[uid_col].astype(str), "class4": classes})
    return by_window.groupby(uid_col)["class4"].max()


def participant_stratified_folds(
    labels: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 0,
    uid_col: str = "uid",
    score_col: str = "phq4_score",
) -> list[ParticipantFold]:
    """Stratify participants by their maximum observed PHQ-4 severity.

    All windows from a participant remain in exactly one test fold. This creates
    fold definitions only; it does not fit models or inspect sensor features.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if uid_col not in labels or score_col not in labels:
        raise ValueError(f"labels must include {uid_col!r} and {score_col!r}")
    strata = _max_phq4_class(labels.dropna(subset=[uid_col]), uid_col, score_col)
    if len(strata) < n_splits:
        raise ValueError("fewer participants than folds")
    rng = np.random.default_rng(seed)
    test_folds: list[list[str]] = [[] for _ in range(n_splits)]
    for _, ids in strata.groupby(strata).groups.items():
        ids = np.asarray(list(ids), dtype=object)
        rng.shuffle(ids)
        # Seeded rotation avoids systematically favoring fold 0 across classes.
        offset = int(rng.integers(0, n_splits))
        for index, uid in enumerate(ids):
            test_folds[(index + offset) % n_splits].append(str(uid))

    all_ids = set(strata.index)
    result = []
    for fold_id, test_ids in enumerate(test_folds):
        test = tuple(sorted(test_ids))
        train = tuple(sorted(all_ids - set(test)))
        assert_participant_disjoint(train, (), test)
        result.append(ParticipantFold(seed, fold_id, train, test))
    return result


def repeated_participant_stratified_folds(
    labels: pd.DataFrame,
    n_splits: int = 5,
    seeds: Iterable[int] = (0, 1, 2, 3, 4),
    uid_col: str = "uid",
    score_col: str = "phq4_score",
) -> list[ParticipantFold]:
    """Return repeated split definitions with no participant leakage."""
    folds = []
    for seed in seeds:
        folds.extend(participant_stratified_folds(labels, n_splits, int(seed), uid_col, score_col))
    return folds
