"""End-to-end data preparation, sentiment evaluation, and topic modelling."""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy
import pandas
import scipy
import sklearn

from .load import data_quality_report, load_reviews
from .model import run as run_sentiment
from .themes import distinctive_negative_terms
from .topics import run_topic_models
from .visualization import generate_eda_figures


def run_full_pipeline(
    train_path: str,
    test_path: str,
    out_dir: str = "results",
    processed_dir: str = "data/processed",
    *,
    max_topic_documents: int = 12000,
    random_state: int = 42,
) -> dict:
    output = Path(out_dir)
    processed = Path(processed_dir)
    quality_dir = output / "data_quality"
    quality_dir.mkdir(parents=True, exist_ok=True)

    train_quality = data_quality_report(train_path)
    test_quality = data_quality_report(test_path)
    (quality_dir / "train_raw_quality.json").write_text(
        json.dumps(train_quality, indent=2), encoding="utf-8"
    )
    (quality_dir / "test_raw_quality.json").write_text(
        json.dumps(test_quality, indent=2), encoding="utf-8"
    )
    train_processed_path = processed / "train_preprocessed.csv.gz"
    test_processed_path = processed / "test_preprocessed.csv.gz"
    train_all = load_reviews(train_path, drop_neutral=False)
    test_all = load_reviews(test_path, drop_neutral=False)
    processed.mkdir(parents=True, exist_ok=True)
    train_all.to_csv(train_processed_path, index=False, compression="infer")
    test_all.to_csv(test_processed_path, index=False, compression="infer")

    def cleaning_summary(frame, raw_report, output_path):
        labels = frame["sentiment"].value_counts()
        return {
            **raw_report,
            "cleaned_rows_with_neutral": int(len(frame)),
            "excluded_neutral_rows": int(labels.get("neutral", 0)),
            "usable_binary_rows": int(len(frame) - labels.get("neutral", 0)),
            "cleaned_sentiment_counts": {str(k): int(v) for k, v in labels.items()},
            "processed_output": str(output_path),
        }

    train_cleaning = cleaning_summary(train_all, train_quality, train_processed_path)
    test_cleaning = cleaning_summary(test_all, test_quality, test_processed_path)
    (quality_dir / "train_cleaning_report.json").write_text(
        json.dumps(train_cleaning, indent=2), encoding="utf-8"
    )
    (quality_dir / "test_cleaning_report.json").write_text(
        json.dumps(test_cleaning, indent=2), encoding="utf-8"
    )
    generate_eda_figures(train_all, output / "figures" / "eda")

    train_binary = train_all[train_all["sentiment"] != "neutral"].reset_index(drop=True)
    test_binary = test_all[test_all["sentiment"] != "neutral"].reset_index(drop=True)
    sentiment_result = run_sentiment(
        train_binary, test_binary, out_dir,
        random_state=random_state,
    )
    topic_result = run_topic_models(
        train_all, out_dir, max_documents=max_topic_documents,
        random_state=random_state,
    )
    supplementary_terms = distinctive_negative_terms(train_binary)
    supplementary_path = output / "topics" / "supplementary_log_odds_terms.json"
    supplementary_path.parent.mkdir(parents=True, exist_ok=True)
    supplementary_path.write_text(
        json.dumps(supplementary_terms, indent=2), encoding="utf-8"
    )

    manifest = {
        "train_source": str(train_path),
        "test_source": str(test_path),
        "train_rows_raw": train_quality["raw_rows"],
        "test_rows_raw": test_quality["raw_rows"],
        "train_rows_cleaned_with_neutral": train_cleaning["cleaned_rows_with_neutral"],
        "test_rows_cleaned_with_neutral": test_cleaning["cleaned_rows_with_neutral"],
        "train_rows_binary": int(len(train_binary)),
        "test_rows_binary": int(len(test_binary)),
        "neutral_excluded_train": train_cleaning["excluded_neutral_rows"],
        "neutral_excluded_test": test_cleaning["excluded_neutral_rows"],
        "random_state": random_state,
        "versions": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "test_policy": "Final test evaluation excludes normalized review texts also present "
                       "in training; test labels are not used in this filter or model selection.",
        "sentiment_selected_model": sentiment_result["final"]["selected_model"],
        "topic_sample": topic_result["sampling"],
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return {
        "manifest": manifest,
        "sentiment": sentiment_result,
        "topics": topic_result,
    }
