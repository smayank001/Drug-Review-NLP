"""Feature builders for the review models.

Three views of each review, so the contribution of each can be isolated in the
evaluation: the text (TF-IDF over 1-2 grams), a small block of structured signals
(length, usefulness votes, how common the drug/condition is, the year), and the two
stacked together.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

STRUCTURED_COLS = ["review_len", "word_count", "usefulCount",
                   "condition_freq", "drug_freq", "year"]


class TextFeaturizer:
    def __init__(self, max_features: int = 50000, ngram_range=(1, 2), min_df: int = 5):
        self.vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,
                                   min_df=min_df, sublinear_tf=True, stop_words="english")

    def fit_transform(self, texts):
        return self.vec.fit_transform(texts)

    def transform(self, texts):
        return self.vec.transform(texts)


class StructuredFeaturizer:
    def __init__(self, cols=STRUCTURED_COLS):
        self.cols = list(cols)
        self.scaler = StandardScaler()
        self.condition_counts = {}
        self.drug_counts = {}
        self.fill_values = {}
        self.feature_names = [
            "review_len", "word_count", "usefulCount", "year",
            "condition_freq", "drug_freq",
        ]

    def _frame(self, df: pd.DataFrame, *, fit: bool) -> np.ndarray:
        x = df[["review_len", "word_count", "usefulCount", "year"]].copy()
        if fit:
            self.condition_counts = df["condition"].value_counts(dropna=True).to_dict()
            self.drug_counts = df["drugName"].value_counts(dropna=True).to_dict()
            for col in ("usefulCount", "year"):
                median = pd.to_numeric(x[col], errors="coerce").median()
                self.fill_values[col] = float(median) if pd.notna(median) else 0.0
        x["condition_freq"] = df["condition"].map(self.condition_counts).fillna(0)
        x["drug_freq"] = df["drugName"].map(self.drug_counts).fillna(0)
        for col, value in self.fill_values.items():
            x[col] = pd.to_numeric(x[col], errors="coerce").fillna(value)
        return x.to_numpy(dtype="float64")

    def fit_transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        return sparse.csr_matrix(self.scaler.fit_transform(self._frame(df, fit=True)))

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        return sparse.csr_matrix(self.scaler.transform(self._frame(df, fit=False)))

    def get_feature_names_out(self):
        return np.asarray(self.feature_names, dtype=object)


def combine(text_mat, struct_mat) -> sparse.csr_matrix:
    return sparse.hstack([text_mat, struct_mat]).tocsr()
