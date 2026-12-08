"""I-HOPE notebook classifier reproduction using NumPy and PyTorch only.

Input scores in the checked-in df2.csv are precomputed by the upstream notebook.
The NumPy RF helper below documents/reimplements its importance primitive, but
the raw 35-feature source needed to regenerate those scores is not present here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "research/prior_work/I-HOPE/repo/Prediction/Data/df2.csv"
OUT = ROOT / "results/ces_v3/ihope_matched"
STUDENTS = OUT / "students"
FEATURES = ["phone_score", "sleep_score", "leisure_score", "social_score", "me_score"]
LABEL = "phq4_category"
CLASSES = 4
FOLDS = 10
FOLD_SEED = 42
MIN_ROWS = 160
EPOCHS = 50
BATCH_SIZE = 8
ADAM_LR = 0.01
ADAM_EPS = 1e-7  # Keras Adam default
TABLE_LABEL = "I-HOPE protocol reproduction; known leakage-prone; NOT unseen-participant generalization."


def numpy_rf_importances(
    X: np.ndarray, y: np.ndarray, *, n_estimators: int = 100, seed: int = 42
) -> np.ndarray:
    """Small CART-bootstrap RF regression importance approximation in NumPy.

    Uses bootstrap samples, all features, squared-error splits, and normalized
    total impurity reduction. It is not bit-identical to sklearn's RF.
    """
    X, y = np.asarray(X, float), np.asarray(y, float).reshape(-1)
    rng = np.random.RandomState(seed)
    aggregate = np.zeros(X.shape[1], dtype=float)

    def grow(root_ix: np.ndarray, importances: np.ndarray) -> None:
        # An explicit stack avoids recursion limits on deep CART trees. Child
        # memberships come from sorted cut positions, so every split strictly
        # reduces both children even when adjacent float midpoints round.
        stack = [root_ix]
        while stack:
            ix = stack.pop()
            if ix.size < 2 or np.all(y[ix] == y[ix[0]]):
                continue
            parent = float(np.sum((y[ix] - y[ix].mean()) ** 2))
            best_gain, best = 0.0, None
            for j in range(X.shape[1]):
                vals = X[ix, j]
                order = np.argsort(vals, kind="mergesort")
                sv, sy = vals[order], y[ix][order]
                cut = np.flatnonzero(sv[:-1] < sv[1:]) + 1
                if not cut.size:
                    continue
                cs = np.cumsum(sy)
                cs2 = np.cumsum(sy * sy)
                n = len(ix)
                left_s, right_s = cs[cut - 1], cs[-1] - cs[cut - 1]
                left_q, right_q = cs2[cut - 1], cs2[-1] - cs2[cut - 1]
                gains = parent - (left_q - left_s**2 / cut) - (
                    right_q - right_s**2 / (n - cut)
                )
                k = int(np.argmax(gains))
                if gains[k] > best_gain:
                    best_gain = float(gains[k])
                    best = (j, ix[order[:cut[k]]], ix[order[cut[k]:]])
            if best is None:
                continue
            j, left, right = best
            importances[j] += best_gain
            stack.append(left)
            stack.append(right)

    for _ in range(n_estimators):
        sample = rng.randint(0, len(y), size=len(y))
        tree_imp = np.zeros(X.shape[1], dtype=float)
        grow(sample, tree_imp)
        aggregate += tree_imp
    total = aggregate.sum()
    return aggregate / total if total else aggregate


def read_table(path: Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    by_uid: dict[str, list[tuple[np.ndarray, int, int]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"uid", LABEL, *FEATURES}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Input schema missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for i, row in enumerate(reader):
            x = np.asarray([float(row[k]) for k in FEATURES], dtype=np.float32)
            y = int(float(row[LABEL]))
            if y not in range(CLASSES):
                raise ValueError(f"Unexpected label {y} at input row {i}")
            by_uid.setdefault(row["uid"], []).append((x, y, i))
    result = {}
    for uid, rows in by_uid.items():
        result[uid] = (
            np.stack([r[0] for r in rows]),
            np.asarray([r[1] for r in rows], dtype=np.int64),
        )
    return result, digest


def kfold_indices(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    # sklearn KFold(10, shuffle=True, random_state=42): shuffled test chunks,
    # training indices in original order.
    perm = np.random.RandomState(FOLD_SEED).permutation(n)
    sizes = np.full(FOLDS, n // FOLDS, dtype=int)
    sizes[: n % FOLDS] += 1
    chunks = np.split(perm, np.cumsum(sizes)[:-1])
    all_idx = np.arange(n)
    return [(np.setdiff1d(all_idx, test, assume_unique=False), test) for test in chunks]


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    np.add.at(cm, (y.astype(int), pred.astype(int)), 1)
    return cm


def metrics(cm: np.ndarray) -> dict[str, Any]:
    support = cm.sum(axis=1)
    tp = np.diag(cm).astype(float)
    recall = np.divide(tp, support, out=np.zeros(CLASSES), where=support > 0)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(CLASSES), where=cm.sum(axis=0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(CLASSES), where=(precision + recall) > 0)
    total = int(cm.sum())
    return {
        "accuracy": float(tp.sum() / total) if total else None,
        "majority_class_accuracy": float(support.max() / total) if total else None,
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_recall": [float(x) for x in recall],
        "class_counts": [int(x) for x in support],
        "confusion_matrix": cm.astype(int).tolist(),
    }


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 4),
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def stable_seed(uid: str, fold: int) -> int:
    b = hashlib.sha256(f"{uid}:{fold}:42".encode()).digest()
    return int.from_bytes(b[:4], "little") % (2**31 - 1)


def run_fold(uid: str, fold: int, X: np.ndarray, y: np.ndarray,
             tr: np.ndarray, va: np.ndarray) -> dict[str, Any]:
    # Notebook's StandardScaler is fit on training rows only.
    mean = X[tr].mean(axis=0)
    scale = X[tr].std(axis=0, ddof=0)
    scale[scale == 0] = 1
    xtr = torch.from_numpy(((X[tr] - mean) / scale).astype(np.float32))
    xva = torch.from_numpy(((X[va] - mean) / scale).astype(np.float32))
    ytr = torch.from_numpy(y[tr].astype(np.int64))
    yva = torch.from_numpy(y[va].astype(np.int64))

    seed = stable_seed(uid, fold)
    torch.manual_seed(seed)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=ADAM_LR, eps=ADAM_EPS)
    loss_fn = nn.CrossEntropyLoss()
    best_acc = -1.0
    best_state = None
    rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    model.train()
    for _epoch in range(EPOCHS):
        order = torch.randperm(len(ytr), generator=rng)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xtr[batch]), ytr[batch])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(xva).argmax(dim=1)
            val_acc = float((val_pred == yva).float().mean())
        if val_acc > best_acc:  # ModelCheckpoint's save_best_only behavior
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.train()
    if best_state is None:
        raise RuntimeError("No checkpoint captured")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(xva)
        prob = torch.softmax(logits, dim=1).numpy()
    pred = prob.argmax(axis=1)
    cm = confusion(y[va], pred)
    return {
        "fold": fold,
        "n_train": int(len(tr)),
        "n_validation": int(len(va)),
        "checkpoint_validation_accuracy": best_acc,
        "metrics": metrics(cm),
        "row_indices": [int(v) for v in va],
        "y_true": y[va].astype(int).tolist(),
        "y_pred": pred.astype(int).tolist(),
        "probabilities": prob.astype(float).tolist(),
    }


def process_student(uid: str, X: np.ndarray, y: np.ndarray, digest: str, path: Path) -> dict[str, Any]:
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("input_sha256") == digest and cached.get("uid") == uid:
            cached.setdefault("table_label", TABLE_LABEL)
            path.write_text(json.dumps(cached, separators=(",", ":")), encoding="utf-8")
            return cached
    if len(y) < MIN_ROWS:
        raise ValueError("process_student called for filtered student")
    folds = [run_fold(uid, i + 1, X, y, tr, va) for i, (tr, va) in enumerate(kfold_indices(len(y)))]
    # Each original row appears in one validation fold, so metrics below pool
    # the held-out predictions from all folds (rather than averaging folds).
    all_true = np.concatenate([np.asarray(f["y_true"], dtype=int) for f in folds])
    all_pred = np.concatenate([np.asarray(f["y_pred"], dtype=int) for f in folds])
    pooled_cm = confusion(all_true, all_pred)
    out = {
        "table_label": TABLE_LABEL,
        "uid": uid,
        "input_sha256": digest,
        "n_rows": int(len(y)),
        "metrics_all_folds": metrics(pooled_cm),
        "notebook_best_fold_accuracy": float(max(f["checkpoint_validation_accuracy"] for f in folds)),
        "folds": folds,
    }
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return out


def main() -> None:
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    STUDENTS.mkdir(parents=True, exist_ok=True)
    groups, digest = read_table(INPUT)
    manifest = {
        "table_label": TABLE_LABEL,
        "input": str(INPUT.relative_to(ROOT)),
        "input_sha256": digest,
        "input_rows": int(sum(len(y) for _, y in groups.values())),
        "input_uids": len(groups),
        "eligible_uids": sum(len(y) >= MIN_ROWS for _, y in groups.values()),
        "eligible_rows": int(sum(len(y) for _, y in groups.values() if len(y) >= MIN_ROWS)),
        "settings": {"features": FEATURES, "target": LABEL, "folds": FOLDS,
                     "fold_shuffle_seed": FOLD_SEED, "min_rows": MIN_ROWS,
                     "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                     "adam_lr": ADAM_LR, "adam_epsilon": ADAM_EPS,
                     "torch_initialization_seed": "sha256(uid, fold, 42); implementation seed, not set in notebook",
                     "implementation": f"Python {sys.version.split()[0]}, NumPy {np.__version__}, PyTorch {torch.__version__}"},
        "upstream_rf": "Precomputed score CSV used. numpy_rf_importances is supplied but cannot regenerate absent 35-feature raw source; not bit-identical to sklearn.",
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    eligible = [(uid, X, y) for uid, (X, y) in groups.items() if len(y) >= MIN_ROWS]
    eligible.sort(key=lambda v: v[0])
    summaries = []
    for i, (uid, X, y) in enumerate(eligible, 1):
        result = process_student(uid, X, y, digest, STUDENTS / f"{uid}.json")
        m = result["metrics_all_folds"]
        summaries.append({"table_label": TABLE_LABEL, "uid": uid, "n_rows": len(y), **{k: m[k] for k in (
            "accuracy", "majority_class_accuracy", "balanced_accuracy", "macro_f1",
            "per_class_recall", "class_counts")},
            "notebook_best_fold_accuracy": result["notebook_best_fold_accuracy"]})
        # Rewrite aggregate progress after each UID so an interrupted run is resumable.
        (OUT / "per_student_progress.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        if i % 10 == 0 or i == len(eligible):
            print(f"completed {i}/{len(eligible)} students", flush=True)

    # Pooled metrics give every row one prediction, from its held-out fold.
    cms = [np.asarray(s["class_counts"], dtype=np.int64) for s in summaries]
    pooled_cm = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    for uid, _, _ in eligible:
        data = json.loads((STUDENTS / f"{uid}.json").read_text(encoding="utf-8"))
        pooled_cm += np.asarray(data["metrics_all_folds"]["confusion_matrix"], dtype=np.int64)
    pooled = metrics(pooled_cm)
    summary = {
        "table_label": TABLE_LABEL,
        "per_student": summaries,
        "pooled_all_rows_all_folds": pooled,
        "notebook_mean_best_fold_per_student": float(np.mean([s["notebook_best_fold_accuracy"] for s in summaries])),
        "notebook_reported_reference": 0.8783,
        "paper_reported_reference": 0.91,
        "mean_student_all_folds_accuracy": float(np.mean([s["accuracy"] for s in summaries])),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(OUT / "per_student_metrics.csv", summaries)
    write_csv(OUT / "pooled_metrics.csv", [{"table_label": TABLE_LABEL, **pooled,
        "notebook_mean_best_fold_per_student": summary["notebook_mean_best_fold_per_student"],
        "notebook_reported_reference": 0.8783, "paper_reported_reference": 0.91}])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
