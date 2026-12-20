import hashlib

import pandas as pd

from drugnlp.model import run as run_sentiment


def _frame(reviews, label, start_id):
    rows = []
    for offset, review in enumerate(reviews):
        rows.append({
            "review_id": start_id + offset,
            "review": review,
            "review_hash": hashlib.sha256(review.encode("utf-8")).hexdigest(),
            "sentiment": label,
            "rating": 9 if label == "positive" else 2,
            "condition": "condition",
            "drugName": "medicine",
            "usefulCount": offset,
            "year": 2015 + offset % 3,
            "review_len": len(review),
            "word_count": len(review.split()),
        })
    return pd.DataFrame(rows)


def test_sentiment_experiment_selects_on_validation_and_filters_overlap(tmp_path):
    positive = [f"excellent effective medicine works well tokenpos{i}" for i in range(40)]
    negative = [f"awful medicine caused nausea and pain tokenneg{i}" for i in range(40)]
    train = pd.concat([
        _frame(positive, "positive", 0),
        _frame(negative, "negative", 100),
    ], ignore_index=True)
    test = pd.concat([
        _frame([f"excellent effective medicine works fresh{i}" for i in range(10)],
               "positive", 200),
        _frame([f"awful medicine caused nausea new{i}" for i in range(10)],
               "negative", 300),
        _frame([positive[0]], "positive", 400),
    ], ignore_index=True)

    result = run_sentiment(
        train, test, str(tmp_path), max_features=200, min_df=1, random_state=5
    )
    final = result["final"]
    assert final["selected_model"]["classifier"] in {
        "logistic_regression", "linear_svm"
    }
    assert final["test_overlap_audit"]["test_rows_with_training_text_overlap"] == 1
    assert final["test_overlap_audit"]["evaluated_test_rows"] == 20
    assert final["test_overlap_audit"]["original_test_rows"] == 21
    assert abs(final["test_overlap_audit"]["overlap_percentage"] - 100.0 / 21.0) < 1e-8
    assert abs(final["test_overlap_audit"]["retained_percentage"] - 20.0 / 21.0 * 100.0) < 1e-8
    assert "converged" in final["selected_model"]
    assert "n_iter" in final["selected_model"]
    assert "macro_f1" in final["test_metrics"]
    assert (tmp_path / "tables" / "sentiment_validation_comparison.csv").is_file()
    assert (tmp_path / "tables" / "feature_ablation.csv").is_file()
    assert (tmp_path / "sentiment" / "classification_report.json").is_file()
