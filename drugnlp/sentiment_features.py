"""Transparent lexicon and form-based features for drug-review sentiment."""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from vaderSentiment.vaderSentiment import BOOSTER_DICT, NEGATE, SentimentIntensityAnalyzer

_TOKEN = re.compile(r"[\w]+(?:['’][\w]+)?", re.UNICODE)
_ASPECT_PATTERNS = {
    "aspect_effectiveness": re.compile(
        r"\b(?:effect(?:ive|iveness)?|work(?:s|ed|ing)?|help(?:s|ed|ful)?|"
        r"improv(?:e|es|ed|ement)|relief|benefit(?:s|ed)?)\b", re.I
    ),
    "aspect_side_effects": re.compile(
        r"\b(?:side effects?|adverse effects?|nausea|headache|dizz(?:y|iness)|"
        r"fatigue|rash|weight gain|weight loss|insomnia|vomit(?:ing)?)\b", re.I
    ),
    "aspect_duration": re.compile(
        r"\b(?:days?|weeks?|months?|years?|since|after|before|while|duration|"
        r"long[- ]term|short[- ]term)\b", re.I
    ),
    "aspect_dose": re.compile(
        r"\b(?:dose|dosage|mg|milligrams?|tablet|pill|twice daily|once daily|"
        r"increas(?:e|ed)|decreas(?:e|ed))\b", re.I
    ),
}
_FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
_CONTRAST = {"but", "however", "although", "though", "yet"}


class SentimentFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract VADER-lexicon counts/scores and review-specific form/aspect signals.

    The polarity lexicon and booster weights come from the VADER resource distributed
    with ``vaderSentiment``. The aspect indicators and three-token negation window are
    explicit, deterministic patterns, not learned sentiment weights.
    """

    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.lexicon = self.analyzer.lexicon
        self.negators = set(NEGATE)
        self.boosters = BOOSTER_DICT
        self.feature_names = [
            "lexicon_positive_count", "lexicon_negative_count",
            "lexicon_net_per_token", "positive_lexicon_ratio", "negative_lexicon_ratio",
            "vader_positive", "vader_negative", "vader_neutral", "vader_compound",
            "negation_count", "negated_positive_count", "negated_negative_count",
            "negated_polarity_per_token", "booster_count", "intensifier_count",
            "diminisher_count", "sentiment_bearing_bigram_count",
            "review_char_count", "word_count", "mean_word_length",
            "exclamation_count", "question_count", "ellipsis_count",
            "repeated_punctuation_count", "uppercase_ratio", "all_caps_token_count",
            "first_person_count", "first_person_ratio",
            *list(_ASPECT_PATTERNS),
        ]

    def fit(self, X, y=None):
        return self

    def _one(self, text: object) -> list[float]:
        value = "" if text is None else str(text)
        tokens = [token.lower().replace("’", "'") for token in _TOKEN.findall(value)]
        n_tokens = len(tokens)
        valences = [float(self.lexicon.get(token, 0.0)) for token in tokens]
        positive = sum(score > 0 for score in valences)
        negative = sum(score < 0 for score in valences)
        total_polarity = sum(valences)

        negated_positive = 0
        negated_negative = 0
        negated_polarity = 0.0
        negation_count = 0
        for i, token in enumerate(tokens):
            if token not in self.negators:
                continue
            negation_count += 1
            for j in range(i + 1, min(i + 4, n_tokens)):
                if tokens[j] in _CONTRAST:
                    break
                score = valences[j]
                if score > 0:
                    negated_positive += 1
                    negated_polarity -= score
                elif score < 0:
                    negated_negative += 1
                    negated_polarity -= score

        booster_count = sum(token in self.boosters for token in tokens)
        intensifier_count = sum(
            self.boosters.get(token, 0.0) > 0 for token in tokens
        )
        diminisher_count = sum(
            self.boosters.get(token, 0.0) < 0 for token in tokens
        )
        bigram_count = sum(
            valences[i] != 0.0 or valences[i + 1] != 0.0
            or tokens[i] in self.negators or tokens[i + 1] in self.negators
            for i in range(max(0, n_tokens - 1))
        )

        vader = self.analyzer.polarity_scores(value)
        alpha_tokens = [token for token in _TOKEN.findall(value)]
        uppercase = sum(any(char.isalpha() for char in token)
                        and token.upper() == token for token in alpha_tokens)
        first_person = sum(token in _FIRST_PERSON for token in tokens)
        punctuation_count = lambda pattern: len(re.findall(pattern, value))
        aspect_counts = [float(bool(pattern.search(value))) for pattern in _ASPECT_PATTERNS.values()]

        return [
            float(positive), float(negative),
            total_polarity / max(n_tokens, 1),
            positive / max(n_tokens, 1), negative / max(n_tokens, 1),
            float(vader["pos"]), float(vader["neg"]), float(vader["neu"]),
            float(vader["compound"]),
            float(negation_count), float(negated_positive), float(negated_negative),
            negated_polarity / max(n_tokens, 1),
            float(booster_count), float(intensifier_count), float(diminisher_count),
            float(bigram_count),
            float(len(value)), float(n_tokens),
            sum(len(token) for token in tokens) / max(n_tokens, 1),
            float(punctuation_count(r"!")), float(punctuation_count(r"\?")),
            float(punctuation_count(r"\.{3,}|…")),
            float(punctuation_count(r"[!?]{2,}")),
            uppercase / max(len(alpha_tokens), 1), float(uppercase),
            float(first_person), first_person / max(n_tokens, 1),
            *aspect_counts,
        ]

    def transform(self, X):
        values = np.asarray([self._one(text) for text in X], dtype=np.float64)
        return sparse.csr_matrix(values)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names, dtype=object)
