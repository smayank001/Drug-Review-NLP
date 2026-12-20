"""Training-only LDA/NMF topic modelling with reproducible evaluation outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def _topic_coherence(topics: list[list[str]], tokenized_docs: list[list[str]],
                     dictionary: Dictionary) -> float:
    if not topics or not dictionary:
        return float("nan")
    coherence = CoherenceModel(
        topics=topics, texts=tokenized_docs, dictionary=dictionary,
        coherence="c_v", processes=1,
    )
    return float(coherence.get_coherence())


def _topic_diversity(topics: list[list[str]]) -> float:
    words = [word for topic in topics for word in topic]
    return len(set(words)) / max(len(words), 1)


def _matched_topic_jaccard(
    reference: list[list[str]], candidate: list[list[str]]
) -> float:
    similarities = np.zeros((len(reference), len(candidate)), dtype=float)
    for row, left in enumerate(reference):
        left_words = set(left)
        for column, right in enumerate(candidate):
            right_words = set(right)
            union = left_words | right_words
            similarities[row, column] = (
                len(left_words & right_words) / len(union) if union else 0.0
            )
    rows, columns = linear_sum_assignment(1.0 - similarities)
    return float(similarities[rows, columns].mean())


def _top_words(model, names: np.ndarray, top_n: int) -> list[list[str]]:
    topics = []
    for weights in model.components_:
        indices = np.argsort(weights)[::-1][:top_n]
        topics.append(names[indices].tolist())
    return topics


def _save_distribution_chart(topic_distribution: np.ndarray, model_name: str,
                             topic_count: int, path: Path) -> None:
    prevalence = topic_distribution.mean(axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(np.arange(1, topic_count + 1), prevalence, color="#356a91")
    ax.set(
        xlabel="Topic",
        ylabel="Mean document-topic probability",
        title=f"{model_name} topic prevalence (K={topic_count})",
        xticks=np.arange(1, topic_count + 1),
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_word_chart(topics: list[list[str]], model_name: str, topic_count: int,
                     path: Path, words_per_topic: int = 8) -> None:
    rows = []
    for topic_id, words in enumerate(topics, start=1):
        for rank, word in enumerate(words[:words_per_topic], start=1):
            rows.append((topic_id, rank, word))
    fig_height = max(4.5, 0.38 * words_per_topic * topic_count)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    y_positions = np.arange(len(rows))
    ax.barh(y_positions, [words_per_topic - row[1] + 1 for row in rows],
            color="#398f84")
    ax.set_yticks(y_positions, [f"T{topic}  {word}" for topic, _, word in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Relative rank (display only)")
    ax.set_title(f"{model_name} top terms (K={topic_count})")
    ax.set_xticks([])
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _representatives(model_name: str, topic_count: int, probabilities: np.ndarray,
                     sample: pd.DataFrame, per_topic: int) -> list[dict]:
    records = []
    for topic_idx in range(topic_count):
        order = np.argsort(probabilities[:, topic_idx])[::-1][:per_topic]
        for rank, row_idx in enumerate(order, start=1):
            row = sample.iloc[int(row_idx)]
            review = str(row["review"]).replace("\n", " ").strip()
            records.append({
                "model": model_name,
                "topic_count": topic_count,
                "topic_id": topic_idx + 1,
                "rank": rank,
                "topic_probability": float(probabilities[row_idx, topic_idx]),
                "review_id": str(row["review_id"]),
                "rating": int(row["rating"]),
                "condition": str(row["condition"]),
                "review_excerpt": review[:500],
            })
    return records


def run_topic_models(
    train_df: pd.DataFrame,
    out_dir: str = "results",
    *,
    topic_counts: tuple[int, ...] = (5, 8, 12),
    max_documents: int = 12000,
    max_features: int = 12000,
    min_df: int = 5,
    top_words: int = 12,
    representative_reviews: int = 3,
    random_state: int = 42,
) -> dict:
    """Fit LDA/NMF on unique review texts sampled only from the cleaned training split."""
    if train_df.empty:
        raise ValueError("Training dataset must contain rows")
    if not topic_counts or min(topic_counts) < 2:
        raise ValueError("topic_counts must contain values of at least 2")

    sample_source = train_df.drop_duplicates("review_hash").reset_index(drop=True)
    sample = sample_source.sample(
        n=min(max_documents, len(sample_source)), random_state=random_state
    ).reset_index(drop=True)
    texts = sample["review"].astype(str).tolist()

    count_vectorizer = CountVectorizer(
        max_features=max_features, min_df=min_df, max_df=0.95,
        stop_words="english", ngram_range=(1, 2),
    )
    count_matrix = count_vectorizer.fit_transform(texts)
    count_terms = count_vectorizer.get_feature_names_out()
    analyzer = count_vectorizer.build_analyzer()
    tokenized_docs = [analyzer(text) for text in texts]
    dictionary = Dictionary(tokenized_docs)

    tfidf_vectorizer = TfidfVectorizer(
        max_features=max_features, min_df=min_df, max_df=0.95,
        stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
        strip_accents="unicode",
    )
    tfidf_matrix = tfidf_vectorizer.fit_transform(texts)
    tfidf_terms = tfidf_vectorizer.get_feature_names_out()

    output = Path(out_dir)
    topic_dir = output / "topics"
    figure_dir = output / "figures" / "topics"
    table_dir = output / "tables"
    topic_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    scores = []
    topics_by_model: dict[str, dict[str, list[list[str]]]] = {"LDA": {}, "NMF": {}}
    topic_documents = []
    representative_records = []
    topic_details = []
    stability_seeds = (random_state + 1, random_state + 2)

    for topic_count in topic_counts:
        lda = LatentDirichletAllocation(
            n_components=topic_count,
            max_iter=10,
            learning_method="batch",
            random_state=random_state,
            n_jobs=1,
        )
        lda_distribution = lda.fit_transform(count_matrix)
        lda_topics = _top_words(lda, count_terms, top_words)
        lda_coherence = _topic_coherence(lda_topics, tokenized_docs, dictionary)
        scores.append({
            "model": "LDA",
            "topic_count": topic_count,
            "coherence_cv": lda_coherence,
            "topic_diversity_at_top_n": _topic_diversity(lda_topics),
            "documents": int(len(sample)),
            "vocabulary_size": int(len(count_terms)),
        })
        topics_by_model["LDA"][str(topic_count)] = lda_topics
        representative_records.extend(_representatives(
            "LDA", topic_count, lda_distribution, sample, representative_reviews
        ))
        _save_distribution_chart(
            lda_distribution, "LDA", topic_count,
            figure_dir / f"lda_topic_distribution_k{topic_count}.png",
        )
        _save_word_chart(
            lda_topics, "LDA", topic_count,
            figure_dir / f"lda_top_words_k{topic_count}.png",
        )
        for topic_idx, words in enumerate(lda_topics, start=1):
            topic_details.append({
                "model": "LDA", "topic_count": topic_count,
                "topic_id": topic_idx, "top_words": ", ".join(words),
            })

        nmf = NMF(
            n_components=topic_count,
            init="nndsvda",
            solver="cd",
            max_iter=400,
            random_state=random_state,
        )
        nmf_weights = nmf.fit_transform(tfidf_matrix)
        nmf_distribution = nmf_weights / np.maximum(nmf_weights.sum(axis=1, keepdims=True), 1e-12)
        nmf_topics = _top_words(nmf, tfidf_terms, top_words)
        nmf_coherence = _topic_coherence(nmf_topics, tokenized_docs, dictionary)
        scores.append({
            "model": "NMF",
            "topic_count": topic_count,
            "coherence_cv": nmf_coherence,
            "topic_diversity_at_top_n": _topic_diversity(nmf_topics),
            "documents": int(len(sample)),
            "vocabulary_size": int(len(tfidf_terms)),
        })
        topics_by_model["NMF"][str(topic_count)] = nmf_topics
        representative_records.extend(_representatives(
            "NMF", topic_count, nmf_distribution, sample, representative_reviews
        ))
        _save_distribution_chart(
            nmf_distribution, "NMF", topic_count,
            figure_dir / f"nmf_topic_distribution_k{topic_count}.png",
        )
        _save_word_chart(
            nmf_topics, "NMF", topic_count,
            figure_dir / f"nmf_top_words_k{topic_count}.png",
        )
        for topic_idx, words in enumerate(nmf_topics, start=1):
            topic_details.append({
                "model": "NMF", "topic_count": topic_count,
                "topic_id": topic_idx, "top_words": ", ".join(words),
            })

    stability = {}
    if 8 in topic_counts:
        stability_rows = []
        for model_name in ("LDA", "NMF"):
            reference = topics_by_model[model_name]["8"]
            seed_scores = {}
            for seed in stability_seeds:
                if model_name == "LDA":
                    repeat_model = LatentDirichletAllocation(
                        n_components=8, max_iter=10, learning_method="batch",
                        random_state=seed, n_jobs=1,
                    )
                    repeat_model.fit(count_matrix)
                    repeat_topics = _top_words(repeat_model, count_terms, top_words)
                else:
                    repeat_model = NMF(
                        n_components=8, init="nndsvda", solver="cd", max_iter=400,
                        random_state=seed,
                    )
                    repeat_model.fit(tfidf_matrix)
                    repeat_topics = _top_words(repeat_model, tfidf_terms, top_words)
                seed_scores[str(seed)] = _matched_topic_jaccard(reference, repeat_topics)
                stability_rows.append({
                    "model": model_name,
                    "topic_count": 8,
                    "reference_seed": random_state,
                    "repeat_seed": seed,
                    "mean_matched_top_word_jaccard": seed_scores[str(seed)],
                })
            stability[model_name] = {
                "topic_count": 8,
                "reference_seed": random_state,
                "repeat_seeds": list(stability_seeds),
                "mean_matched_top_word_jaccard": float(np.mean(list(seed_scores.values()))),
                "scores_by_seed": seed_scores,
            }
        pd.DataFrame(stability_rows).to_csv(
            table_dir / "topic_stability.csv", index=False
        )
        (topic_dir / "topic_stability.json").write_text(
            json.dumps(stability, indent=2), encoding="utf-8"
        )

    score_frame = pd.DataFrame(scores)
    score_frame.to_csv(table_dir / "topic_model_comparison.csv", index=False)
    pd.DataFrame(topic_details).to_csv(table_dir / "topic_word_tables.csv", index=False)
    pd.DataFrame(representative_records).to_csv(
        topic_dir / "representative_reviews.csv", index=False
    )
    manifest = {
        "sampling": "Deduplicate by normalized review hash, then uniform random sample "
                    "from the cleaned training split only",
        "random_state": random_state,
        "available_unique_training_reviews": int(len(sample_source)),
        "sampled_documents": int(len(sample)),
        "topic_counts": list(topic_counts),
        "top_words_per_topic": top_words,
        "count_vectorizer": {
            "ngram_range": [1, 2], "min_df": min_df,
            "max_features": max_features, "stop_words": "english",
        },
        "tfidf_vectorizer": {
            "ngram_range": [1, 2], "min_df": min_df,
            "max_features": max_features, "stop_words": "english",
        },
        "fit_on_test_data": False,
    }
    (topic_dir / "sampling_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _plot_topic_comparison(score_frame, figure_dir / "topic_coherence_diversity.png")
    result = {
        "sampling": manifest,
        "scores": scores,
        "stability": stability,
        "topics": topics_by_model,
    }
    (topic_dir / "topic_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def _plot_topic_comparison(scores: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for model_name, group in scores.groupby("model"):
        axes[0].plot(group["topic_count"], group["coherence_cv"], marker="o",
                     label=model_name)
        axes[1].plot(group["topic_count"], group["topic_diversity_at_top_n"], marker="o",
                     label=model_name)
    axes[0].set(title="Topic coherence (c_v)", xlabel="Number of topics", ylabel="c_v")
    axes[1].set(title="Topic diversity", xlabel="Number of topics", ylabel="Unique top-word ratio")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
