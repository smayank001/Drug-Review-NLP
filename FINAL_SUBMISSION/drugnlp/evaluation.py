"""Split-integrity and classification evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                            f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold


def grouped_train_validation_split(
    frame: pd.DataFrame, *, random_state: int = 42, n_splits: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Create one stratified fold while keeping identical normalized reviews together."""
    y = (frame["sentiment"] == "positive").astype(int).to_numpy()
    groups = frame["review_hash"].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    target_fraction = 1.0 / n_splits
    candidates = []
    for train_idx, validation_idx in splitter.split(np.zeros(len(y)), y, groups):
        fraction_error = abs(len(validation_idx) / len(y) - target_fraction)
        class_balance_error = abs(float(y[validation_idx].mean()) - float(y.mean()))
        candidates.append((fraction_error + class_balance_error, train_idx, validation_idx))
    _, train_idx, validation_idx = min(candidates, key=lambda item: item[0])
    return train_idx, validation_idx


def unseen_test_rows(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep test rows whose normalized review text is absent from training."""
    train_hashes = set(train["review_hash"])
    overlap = test["review_hash"].isin(train_hashes)
    retained = test.loc[~overlap].copy().reset_index(drop=True)
    overlap_count = int(overlap.sum())
    original_count = int(len(test))
    retained_count = int(len(retained))
    return retained, {
        "original_test_rows": int(len(test)),
        "test_rows_with_training_text_overlap": overlap_count,
        "evaluated_test_rows": retained_count,
        "train_test_review_hash_overlap": overlap_count,
        "overlap_percentage": 100.0 * overlap_count / original_count if original_count else 0.0,
        "retained_percentage": 100.0 * retained_count / original_count if original_count else 0.0,
    }


def score_predictions(y_true, prediction, score) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    score = np.asarray(score, dtype=float)
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, prediction, average="weighted", zero_division=0)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, prediction, labels=[0, 1], target_names=["negative", "positive"],
            output_dict=True, zero_division=0
        ),
    }
