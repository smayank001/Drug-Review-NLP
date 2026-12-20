"""Leakage-aware sentiment model selection and final evaluation."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .evaluation import (grouped_train_validation_split, score_predictions,
                         unseen_test_rows)
from .features import StructuredFeaturizer, combine
from .sentiment_features import SentimentFeatureExtractor

_REPRESENTATIONS = (
    "tfidf",
    "sentiment_features",
    "tfidf_plus_sentiment",
    "metadata_only",
    "tfidf_plus_metadata",
    "tfidf_plus_sentiment_plus_metadata",
)


def _y(frame: pd.DataFrame) -> np.ndarray:
    return (frame["sentiment"] == "positive").astype(int).to_numpy()


def _make_model(classifier: str, c_value: float):
    if classifier == "logistic_regression":
        if "alpha" in inspect.signature(LogisticRegression).parameters:
            return LogisticRegression(
                alpha=1.0 / c_value, max_iter=5000, tol=1e-4,
                solver="lbfgs",
            )
        return LogisticRegression(C=c_value, max_iter=5000, tol=1e-4,
                                  solver="lbfgs")
    if classifier == "linear_svm":
        return LinearSVC(C=c_value, max_iter=50000, tol=1e-5, random_state=42)
    raise ValueError(f"Unknown classifier: {classifier}")


def _decision(model, matrix):
    prediction = model.predict(matrix)
    score = (model.predict_proba(matrix)[:, 1] if hasattr(model, "predict_proba")
             else model.decision_function(matrix))
    return prediction, score


def _build_matrices(train: pd.DataFrame, other: pd.DataFrame, *,
                    max_features: int, min_df: int):
    vectorizer = TfidfVectorizer(
        max_features=max_features, ngram_range=(1, 2), min_df=min_df,
        sublinear_tf=True, stop_words="english", strip_accents="unicode",
    )
    train_tfidf = vectorizer.fit_transform(train["review"])
    other_tfidf = vectorizer.transform(other["review"])

    extractor = SentimentFeatureExtractor()
    train_sentiment = extractor.fit_transform(train["review"])
    other_sentiment = extractor.transform(other["review"])
    sentiment_scaler = StandardScaler(with_mean=False)
    train_sentiment = sentiment_scaler.fit_transform(train_sentiment)
    other_sentiment = sentiment_scaler.transform(other_sentiment)

    metadata = StructuredFeaturizer()
    train_metadata = metadata.fit_transform(train)
    other_metadata = metadata.transform(other)
    feature_names = {
        "tfidf": np.asarray(
            [f"tfidf:{name}" for name in vectorizer.get_feature_names_out()], dtype=object
        ),
        "sentiment_features": np.asarray(
            [f"sentiment:{name}" for name in extractor.get_feature_names_out()], dtype=object
        ),
        "metadata_only": np.asarray(
            [f"metadata:{name}" for name in metadata.get_feature_names_out()], dtype=object
        ),
    }

    matrices = {
        "tfidf": (train_tfidf, other_tfidf),
        "sentiment_features": (train_sentiment, other_sentiment),
        "tfidf_plus_sentiment": (
            combine(train_tfidf, train_sentiment),
            combine(other_tfidf, other_sentiment),
        ),
        "metadata_only": (train_metadata, other_metadata),
        "tfidf_plus_metadata": (
            combine(train_tfidf, train_metadata),
            combine(other_tfidf, other_metadata),
        ),
        "tfidf_plus_sentiment_plus_metadata": (
            combine(combine(train_tfidf, train_sentiment), train_metadata),
            combine(combine(other_tfidf, other_sentiment), other_metadata),
        ),
    }
    feature_names["tfidf_plus_sentiment"] = np.concatenate(
        [feature_names["tfidf"], feature_names["sentiment_features"]]
    )
    feature_names["tfidf_plus_metadata"] = np.concatenate(
        [feature_names["tfidf"], feature_names["metadata_only"]]
    )
    feature_names["tfidf_plus_sentiment_plus_metadata"] = np.concatenate([
        feature_names["tfidf"],
        feature_names["sentiment_features"],
        feature_names["metadata_only"],
    ])
    return matrices, feature_names


def _candidate_cs(representation: str) -> tuple[float, ...]:
    if representation in {
        "tfidf",
        "tfidf_plus_sentiment",
        "tfidf_plus_metadata",
        "tfidf_plus_sentiment_plus_metadata",
    }:
        return (0.5, 1.0, 2.0)
    return (1.0,)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: str = "results",
    *,
    max_features: int = 50000,
    min_df: int = 3,
    random_state: int = 42,
) -> dict:
    """Select on a grouped validation fold, then evaluate once on unseen test texts.

    Exact normalized review texts that are also in training are excluded from the final
    test evaluation. The source test file is not changed; the number filtered is reported.
    No rating or sentiment label is used to decide which test texts are filtered.
    """
    if train_df.empty or test_df.empty:
        raise ValueError("Both training and test datasets must contain rows")
    train_idx, validation_idx = grouped_train_validation_split(
        train_df, random_state=random_state
    )
    train_part = train_df.iloc[train_idx].reset_index(drop=True)
    validation = train_df.iloc[validation_idx].reset_index(drop=True)
    if set(train_part["review_hash"]) & set(validation["review_hash"]):
        raise RuntimeError("Duplicate review text leaked across train and validation")

    validation_matrices, _ = _build_matrices(
        train_part, validation, max_features=max_features, min_df=min_df
    )
    y_train, y_validation = _y(train_part), _y(validation)
    majority = int(np.bincount(y_train).argmax())
    baseline_prediction = np.full(len(y_validation), majority, dtype=int)
    baseline_metrics = score_predictions(
        y_validation, baseline_prediction, baseline_prediction.astype(float)
    )
    baseline = {
        "model": "majority_baseline",
        "representation": "none",
        "C": None,
        **{key: baseline_metrics[key] for key in (
            "accuracy", "macro_f1", "weighted_f1", "precision", "recall", "roc_auc"
        )},
    }

    validation_rows = [baseline]
    candidates = []
    for representation in _REPRESENTATIONS:
        x_train, x_validation = validation_matrices[representation]
        for classifier in ("logistic_regression", "linear_svm"):
            for c_value in _candidate_cs(representation):
                model = _make_model(classifier, c_value)
                model.fit(x_train, y_train)
                prediction, score = _decision(model, x_validation)
                metrics = score_predictions(y_validation, prediction, score)
                if hasattr(model, "n_iter_"):
                    n_iter_values = np.asarray(model.n_iter_, dtype=int).reshape(-1)
                    n_iter = int(n_iter_values.max())
                else:
                    n_iter = None
                max_iter = 5000 if classifier == "logistic_regression" else 50000
                converged = n_iter is not None and n_iter < max_iter
                row = {
                    "model": classifier,
                    "representation": representation,
                    "C": c_value,
                    "n_iter": n_iter,
                    "converged": bool(converged),
                    "max_iter": max_iter,
                    **{key: metrics[key] for key in (
                        "accuracy", "macro_f1", "weighted_f1", "precision",
                        "recall", "roc_auc"
                    )},
                }
                validation_rows.append(row)
                candidates.append(row)

    best = max(candidates, key=lambda row: (
        row["macro_f1"], row["roc_auc"], row["accuracy"], -row["C"]
    ))
    output = Path(out_dir)
    sentiment_dir = output / "sentiment"
    tables_dir = output / "tables"
    sentiment_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validation_rows).to_csv(
        tables_dir / "sentiment_validation_comparison.csv", index=False
    )
    ablation_rows = []
    for representation in _REPRESENTATIONS:
        representation_rows = [
            row for row in candidates if row["representation"] == representation
        ]
        if not representation_rows:
            continue
        best_for_representation = max(
            representation_rows,
            key=lambda row: (
                row["macro_f1"], row["roc_auc"], row["accuracy"], -row["C"]
            ),
        )
        ablation_rows.append(best_for_representation)
    pd.DataFrame(ablation_rows).to_csv(
        tables_dir / "feature_ablation.csv", index=False
    )

    evaluation_test, test_audit = unseen_test_rows(train_df, test_df)
    if evaluation_test.empty:
        raise ValueError("No test reviews remain after removing exact train-text overlap")

    final_matrices, final_feature_names = _build_matrices(
        train_df, evaluation_test, max_features=max_features, min_df=min_df
    )
    final_train_matrix, final_test_matrix = final_matrices[best["representation"]]
    final_model = _make_model(best["model"], float(best["C"]))
    final_model.fit(final_train_matrix, _y(train_df))
    if hasattr(final_model, "n_iter_"):
        final_n_iter_values = np.asarray(final_model.n_iter_, dtype=int).reshape(-1)
        final_n_iter = int(final_n_iter_values.max())
    else:
        final_n_iter = None
    final_max_iter = 5000 if best["model"] == "logistic_regression" else 50000
    final_converged = final_n_iter is not None and final_n_iter < final_max_iter
    y_test = _y(evaluation_test)
    prediction, score = _decision(final_model, final_test_matrix)
    final_metrics = score_predictions(y_test, prediction, score)

    train_majority = int(np.bincount(_y(train_df)).argmax())
    test_baseline_prediction = np.full(len(y_test), train_majority, dtype=int)
    test_baseline = score_predictions(
        y_test, test_baseline_prediction, test_baseline_prediction.astype(float)
    )
    final_result = {
        "selection_protocol": "StratifiedGroupKFold; duplicate normalized review hashes "
                              "kept within one fold",
        "validation_rows": int(len(validation)),
        "train_rows_for_final_fit": int(len(train_df)),
        "selected_model": {
            "classifier": best["model"],
            "representation": best["representation"],
            "C": best["C"],
            "validation_macro_f1": best["macro_f1"],
            "validation_roc_auc": best["roc_auc"],
            "n_iter": final_n_iter,
            "max_iter": final_max_iter,
            "converged": final_converged,
        },
        "test_overlap_audit": test_audit,
        "test_metrics": final_metrics,
        "test_majority_baseline": test_baseline,
        "class_counts": {
            "train": {str(k): int(v) for k, v in train_df["sentiment"].value_counts().items()},
            "test_evaluated": {
                str(k): int(v) for k, v in evaluation_test["sentiment"].value_counts().items()
            },
        },
    }
    _write_json(sentiment_dir / "final_metrics.json", final_result)
    _write_json(sentiment_dir / "classification_report.json",
                final_metrics["classification_report"])
    pd.DataFrame(
        final_metrics["confusion_matrix"],
        index=["actual_negative", "actual_positive"],
        columns=["predicted_negative", "predicted_positive"],
    ).to_csv(tables_dir / "sentiment_confusion_matrix.csv")

    errors = evaluation_test.loc[prediction != y_test].copy()
    error_extractor = SentimentFeatureExtractor()
    error_feature_names = error_extractor.get_feature_names_out()
    if errors.empty:
        error_feature_frame = pd.DataFrame(columns=error_feature_names)
    else:
        error_features = error_extractor.transform(errors["review"])
        error_feature_frame = pd.DataFrame(
            error_features.toarray(), columns=error_feature_names
        )
    error_output = pd.DataFrame({
        "review_id": errors["review_id"].to_numpy(),
        "actual_sentiment": errors["sentiment"].to_numpy(),
        "predicted_sentiment": np.where(
            prediction[prediction != y_test] == 1, "positive", "negative"
        ),
        "rating": errors["rating"].to_numpy(),
        "review_hash": errors["review_hash"].to_numpy(),
        "condition": errors["condition"].astype("string").to_numpy(),
        "vader_compound": error_feature_frame["vader_compound"].to_numpy(),
        "negation_count": error_feature_frame["negation_count"].to_numpy(),
        "aspect_effectiveness": error_feature_frame["aspect_effectiveness"].to_numpy(),
        "aspect_side_effects": error_feature_frame["aspect_side_effects"].to_numpy(),
        "aspect_duration": error_feature_frame["aspect_duration"].to_numpy(),
    })
    error_output.to_csv(sentiment_dir / "error_analysis_ids.csv", index=False)
    if hasattr(final_model, "coef_"):
        coefficients = np.asarray(final_model.coef_).ravel()
        names = final_feature_names[best["representation"]]
        order = np.argsort(coefficients)
        coefficient_rows = [
            {"feature": names[index], "coefficient": float(coefficients[index]),
             "direction": "negative" if coefficients[index] < 0 else "positive"}
            for index in list(order[:30]) + list(order[-30:][::-1])
        ]
        pd.DataFrame(coefficient_rows).to_csv(
            sentiment_dir / "selected_model_coefficients.csv", index=False
        )
    final_result["error_count"] = int(len(errors))
    _write_json(sentiment_dir / "final_metrics.json", final_result)
    from .visualization import generate_validation_figures
    generate_validation_figures(validation_rows, final_result, output / "figures")

    return {
        "validation_comparison": validation_rows,
        "final": final_result,
    }
