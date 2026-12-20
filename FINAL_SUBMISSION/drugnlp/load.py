"""Read, audit, and clean UCI Drug Review CSV/TSV files."""
from __future__ import annotations

import hashlib
import html
import json
import re
import warnings
from pathlib import Path

import pandas as pd

RAW_COLUMNS = ["Unnamed: 0", "drugName", "condition", "review", "rating", "date", "usefulCount"]
_JUNK_CONDITION = re.compile(r"</span>|users found this comment helpful", re.I)
_HTML_ENTITY = re.compile(r"&(?:amp|lt|gt|quot|#\d+|#x[\da-fA-F]+);", re.I)


def _read_raw(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        sep = ","
    elif suffix == ".tsv":
        sep = "\t"
    else:
        raise ValueError(f"Expected a .csv or .tsv dataset, got: {source.name}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = pd.read_csv(source, sep=sep, on_bad_lines="warn", low_memory=False)
    parser_warnings = [str(item.message) for item in caught]
    frame.columns = [str(column).strip() for column in frame.columns]
    frame.attrs["parser_warnings"] = parser_warnings
    return frame


def _clean_review(text: object) -> str:
    if pd.isna(text):
        return ""
    text = html.unescape(str(text))
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return re.sub(r"\s+", " ", text)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def data_quality_report(path: str | Path) -> dict:
    """Summarize raw-file quality without modifying or dropping any source rows."""
    raw = _read_raw(path)
    columns = {str(column).lower(): column for column in raw.columns}
    review_col = columns.get("review")
    rating_col = columns.get("rating")
    condition_col = columns.get("condition")
    report = {
        "source": str(path),
        "raw_rows": int(len(raw)),
        "columns": list(raw.columns),
        "missing_values": {str(k): int(v) for k, v in raw.isna().sum().items()},
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "parser_warnings": raw.attrs.get("parser_warnings", []),
    }
    if review_col is not None:
        review = raw[review_col].astype("string")
        report["empty_reviews"] = int(review.isna().sum() + (review.str.strip() == "").sum())
        report["duplicate_review_text_rows"] = int(review.duplicated().sum())
        report["html_entity_review_rows"] = int(review.str.contains(_HTML_ENTITY, na=False).sum())
        cleaned = review.map(_clean_review)
        report["duplicate_normalized_review_rows"] = int(cleaned.duplicated().sum())
    if rating_col is not None:
        rating = pd.to_numeric(raw[rating_col], errors="coerce")
        report["invalid_or_missing_ratings"] = int((~rating.between(1, 10)).sum())
        report["rating_distribution"] = {
            str(k): int(v) for k, v in rating.value_counts(dropna=False).sort_index().items()
        }
        report["rating_label_counts"] = {
            "positive_ge_7": int((rating >= 7).sum()),
            "neutral_5_6": int(rating.between(5, 6).sum()),
            "negative_le_4": int((rating <= 4).sum()),
        }
    if condition_col is not None:
        condition = raw[condition_col]
        report["missing_condition_rows"] = int(condition.isna().sum())
        report["scraping_artifact_condition_rows"] = int(
            condition.astype("string").str.contains(_JUNK_CONDITION, na=False).sum()
        )
    return report


def load_reviews(path: str, *, pos_threshold: int = 7, neg_threshold: int = 4,
                 drop_neutral: bool = True) -> pd.DataFrame:
    """Load a cleaned review frame while retaining the original review and source ID.

    Rows with missing or scraping-artifact conditions, missing/empty text, and invalid
    ratings are excluded because this project analyzes named conditions and derives
    sentiment from ratings. Exact duplicate reviews are retained and receive a stable
    normalized-text hash so they can be grouped or excluded from evaluation explicitly.
    """
    if pos_threshold <= neg_threshold:
        raise ValueError("pos_threshold must be greater than neg_threshold")
    df = _read_raw(path)
    normalized_columns = {str(column).lower(): column for column in df.columns}
    rename = {}
    for wanted in ("review", "rating", "condition", "drugname", "date", "usefulcount",
                   "review_id", "unnamed: 0"):
        found = normalized_columns.get(wanted)
        if found is not None and found != wanted:
            target = "drugName" if wanted == "drugname" else (
                "usefulCount" if wanted == "usefulcount" else (
                    "review_id" if wanted == "unnamed: 0" else wanted
                )
            )
            rename[found] = target
    df = df.rename(columns=rename)
    if "review" not in df.columns or "rating" not in df.columns:
        raise ValueError("Dataset must contain 'review' and 'rating' columns")
    if "review_id" not in df.columns:
        df.insert(0, "review_id", range(len(df)))
    for column in ("condition", "drugName", "date", "usefulCount"):
        if column not in df.columns:
            df[column] = pd.NA

    df["review_raw"] = df["review"]
    df["review"] = df["review"].map(_clean_review)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["usefulCount"] = pd.to_numeric(df["usefulCount"], errors="coerce")
    df["review_len"] = df["review"].str.len()
    df["word_count"] = df["review"].str.findall(r"\b[\w'-]+\b").str.len()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    valid_condition = df["condition"].notna() & ~df["condition"].astype("string").str.contains(
        _JUNK_CONDITION, na=False
    )
    valid_review = df["review"].str.strip().str.len().gt(0)
    valid_rating = df["rating"].between(1, 10)
    df = df[valid_condition & valid_review & valid_rating].copy()

    df["sentiment"] = pd.Series("neutral", index=df.index, dtype="string")
    df.loc[df["rating"] >= pos_threshold, "sentiment"] = "positive"
    df.loc[df["rating"] <= neg_threshold, "sentiment"] = "negative"
    df["review_hash"] = df["review"].map(_text_hash)
    if drop_neutral:
        df = df[df["sentiment"] != "neutral"].copy()
    return df.reset_index(drop=True)


def dataset_summary(df: pd.DataFrame) -> dict:
    return {
        "n_reviews": int(len(df)),
        "n_conditions": int(df["condition"].nunique()),
        "n_drugs": int(df["drugName"].nunique()),
        "sentiment_distribution": df["sentiment"].value_counts().to_dict(),
        "positive_base_rate": round(float((df["sentiment"] == "positive").mean()), 4),
        "median_word_count": int(df["word_count"].median()),
        "mean_rating": round(float(df["rating"].mean()), 3),
        "duplicate_normalized_review_rows": int(df["review_hash"].duplicated().sum()),
    }


def write_preprocessed_dataset(source: str | Path, destination: str | Path,
                               report_path: str | Path) -> dict:
    """Write a cleaned labelled dataset and a separate raw quality report."""
    frame = load_reviews(source, drop_neutral=False)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False, compression="infer")
    report = data_quality_report(source)
    report["cleaned_rows_with_neutral"] = int(len(frame))
    report["excluded_neutral_rows"] = int((frame["sentiment"] == "neutral").sum())
    report["usable_binary_rows"] = int((frame["sentiment"] != "neutral").sum())
    report["cleaned_sentiment_counts"] = {
        str(k): int(v) for k, v in frame["sentiment"].value_counts().items()
    }
    report["processed_output"] = str(destination)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
