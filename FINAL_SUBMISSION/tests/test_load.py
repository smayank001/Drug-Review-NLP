import os

import pandas as pd

from drugnlp.evaluation import grouped_train_validation_split, unseen_test_rows
from drugnlp.load import _clean_review, data_quality_report, load_reviews
from drugnlp.features import StructuredFeaturizer, TextFeaturizer, combine
from drugnlp.sentiment_features import SentimentFeatureExtractor
from drugnlp.topics import run_topic_models

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample_reviews.csv")


def test_clean_review_unescapes_and_trims():
    assert _clean_review('"it&#039;s   fine &amp; safe"') == "it's fine & safe"


def test_sample_loads_with_binary_sentiment():
    df = load_reviews(SAMPLE)
    assert len(df) > 0
    assert set(df["sentiment"].unique()) <= {"positive", "negative"}
    assert "review_raw" in df.columns
    assert "review_hash" in df.columns
    for col in ("review_len", "word_count", "year"):
        assert col in df.columns


def test_neutral_band_is_dropped():
    df = load_reviews(SAMPLE)
    assert not ((df["rating"] >= 5) & (df["rating"] <= 6)).any()


def test_feature_matrices_align():
    df = load_reviews(SAMPLE)
    text = TextFeaturizer(max_features=500, min_df=1).fit_transform(df["review"])
    struct = StructuredFeaturizer().fit_transform(df)
    both = combine(text, struct)
    assert text.shape[0] == struct.shape[0] == both.shape[0] == len(df)
    assert both.shape[1] == text.shape[1] + struct.shape[1]


def test_rating_threshold_boundaries_and_neutral_retention(tmp_path):
    source = tmp_path / "ratings.csv"
    pd.DataFrame({
        "drugName": ["a"] * 4,
        "condition": ["test"] * 4,
        "review": ["review"] * 4,
        "rating": [4, 5, 6, 7],
        "date": ["2020-01-01"] * 4,
        "usefulCount": [0] * 4,
    }).to_csv(source, index=False)
    df = load_reviews(source, drop_neutral=False)
    assert set(df.loc[df["rating"] <= 4, "sentiment"]) == {"negative"}
    assert set(df.loc[df["rating"] >= 7, "sentiment"]) == {"positive"}
    assert set(df.loc[df["rating"].between(5, 6), "sentiment"]) == {"neutral"}


def test_sentiment_feature_extractor_captures_negation_and_aspects():
    extractor = SentimentFeatureExtractor()
    matrix = extractor.fit_transform([
        "This medicine is not effective!!!",
        "The medicine caused nausea after two weeks.",
    ])
    names = extractor.get_feature_names_out().tolist()
    values = matrix.toarray()
    assert values.shape == (2, len(names))
    assert values[0, names.index("negation_count")] == 1
    assert values[0, names.index("exclamation_count")] == 3
    assert values[1, names.index("aspect_side_effects")] == 1
    assert values[1, names.index("aspect_duration")] == 1


def test_grouped_split_and_test_overlap_filter():
    df = load_reviews(SAMPLE)
    train_idx, validation_idx = grouped_train_validation_split(df)
    assert not set(df.iloc[train_idx]["review_hash"]) & set(
        df.iloc[validation_idx]["review_hash"]
    )
    train = pd.DataFrame({"review_hash": ["same"]})
    test = pd.DataFrame({"review_hash": ["same", "new"]})
    unseen, audit = unseen_test_rows(train, test)
    assert not set(train["review_hash"]) & set(unseen["review_hash"])
    assert audit["test_rows_with_training_text_overlap"] == 1


def test_quality_report_and_preprocessing_preserve_source(tmp_path):
    source = tmp_path / "source.csv"
    pd.DataFrame({
        "drugName": ["x", "x"],
        "condition": ["condition", None],
        "review": ["&amp; good", "review"],
        "rating": [9, 4],
        "date": ["2020-01-01", "2020-01-02"],
        "usefulCount": [0, 0],
    }).to_csv(source, index=False)
    report = data_quality_report(source)
    cleaned = load_reviews(source, drop_neutral=False)
    assert report["raw_rows"] == 2
    assert report["missing_condition_rows"] == 1
    assert cleaned.loc[0, "review_raw"] == "&amp; good"
    assert cleaned.loc[0, "review"] == "& good"


def test_topic_models_emit_real_topics_and_metrics(tmp_path):
    frame = load_reviews(SAMPLE)
    result = run_topic_models(
        frame, str(tmp_path), topic_counts=(2, 8), max_documents=100,
        max_features=300, min_df=1, top_words=4,
        representative_reviews=1, random_state=7,
    )
    assert set(result["topics"]) == {"LDA", "NMF"}
    assert len(result["topics"]["LDA"]["2"]) == 2
    scores = result["scores"]
    assert {row["model"] for row in scores} == {"LDA", "NMF"}
    assert all(row["documents"] <= 100 for row in scores)
    assert (tmp_path / "topics" / "representative_reviews.csv").is_file()
    assert set(result["stability"]) == {"LDA", "NMF"}
    assert all(
        0.0 <= item["mean_matched_top_word_jaccard"] <= 1.0
        for item in result["stability"].values()
    )
    assert (tmp_path / "tables" / "topic_stability.csv").is_file()
