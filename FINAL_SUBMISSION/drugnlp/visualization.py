"""Reproducible EDA and sentiment comparison figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_eda_figures(training_frame: pd.DataFrame, out_dir: str | Path) -> None:
    """Create training-only rating, sentiment, length, and frequent-term charts."""
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    rating_counts = training_frame["rating"].value_counts().sort_index()
    ax.bar(rating_counts.index.astype(str), rating_counts.values, color="#356a91")
    ax.set(title="Training rating distribution", xlabel="Rating (1–10)", ylabel="Reviews")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, destination / "rating_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = training_frame["sentiment"].value_counts().reindex(
        ["negative", "neutral", "positive"], fill_value=0
    )
    ax.bar(counts.index, counts.values, color=["#c65d4b", "#9aa0a6", "#398f84"])
    ax.set(title="Training sentiment labels", xlabel="Rating-derived label", ylabel="Reviews")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, destination / "sentiment_distribution.png")

    binary_counts = counts.reindex(["negative", "positive"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(binary_counts.index, binary_counts.values, color=["#c65d4b", "#398f84"])
    ax.set(title="Binary classification class balance", xlabel="Class", ylabel="Reviews")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, destination / "class_balance.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(training_frame["word_count"].clip(upper=500), bins=45, color="#527da7")
    ax.set(title="Training review length (capped at 500 words)",
           xlabel="Word count", ylabel="Reviews")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, destination / "review_length_distribution.png")

    vectorizer = CountVectorizer(
        stop_words="english", ngram_range=(1, 1), max_features=30, min_df=2
    )
    counts_matrix = vectorizer.fit_transform(training_frame["review"].astype(str))
    frequencies = np.asarray(counts_matrix.sum(axis=0)).ravel()
    order = np.argsort(frequencies)[-20:]
    terms = vectorizer.get_feature_names_out()[order]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(terms, frequencies[order], color="#398f84")
    ax.set(title="Most frequent training-review terms", xlabel="Token frequency")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, destination / "frequent_terms.png")


def generate_validation_figures(validation_rows: list[dict], final_result: dict,
                                out_dir: str | Path) -> None:
    """Visualize only training-fold model selection and the one final test result."""
    destination = Path(out_dir)
    frame = pd.DataFrame(validation_rows)
    models = frame[frame["model"] != "majority_baseline"].copy()
    if not models.empty:
        best_by_representation = models.sort_values(
            ["macro_f1", "roc_auc"], ascending=False
        ).drop_duplicates("representation")
        x = np.arange(len(best_by_representation))
        width = 0.36
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - width / 2, best_by_representation["macro_f1"], width,
               label="Macro-F1", color="#356a91")
        ax.bar(x + width / 2, best_by_representation["roc_auc"], width,
               label="ROC-AUC", color="#398f84")
        ax.set_xticks(x, best_by_representation["representation"], rotation=20, ha="right")
        ax.set_ylim(0, 1)
        ax.set(title="Validation comparison by feature representation",
               ylabel="Score")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        _save(fig, destination / "sentiment_model_comparison.png")

        fig, ax = plt.subplots(figsize=(10, 5))
        order = best_by_representation.sort_values("macro_f1")
        labels = [f"{r['model']} / {r['representation']}" for r in order.to_dict("records")]
        ax.barh(labels, order["macro_f1"], color="#c17d32")
        ax.set(xlim=(0, 1), title="Validation feature ablation (macro-F1)",
               xlabel="Macro-F1")
        ax.grid(axis="x", alpha=0.25)
        _save(fig, destination / "sentiment_feature_ablation.png")

    matrix = final_result["test_metrics"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Predicted negative", "Predicted positive"])
    ax.set_yticks([0, 1], ["Actual negative", "Actual positive"])
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, str(value), ha="center", va="center", color="black")
    ax.set_title("Final unseen-text test confusion matrix")
    fig.colorbar(image, ax=ax, shrink=0.8)
    _save(fig, destination / "sentiment_confusion_matrix.png")
