"""Build the course report and slide deck from a completed experiment run."""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as ReportImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "submission_run"
OUT = ROOT / "submission"
OUT.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


manifest = load_json(RUN / "run_manifest.json")
metrics = load_json(RUN / "sentiment" / "final_metrics.json")
topics = load_json(RUN / "topics" / "topic_results.json")
stability = load_json(RUN / "topics" / "topic_stability.json")
validation = pd.read_csv(RUN / "tables" / "sentiment_validation_comparison.csv")
topic_scores = pd.read_csv(RUN / "tables" / "topic_model_comparison.csv")
test_metrics = metrics["test_metrics"]
baseline = metrics["test_majority_baseline"]
nmf_k8_scores = topic_scores[
    (topic_scores["model"] == "NMF") & (topic_scores["topic_count"] == 8)
].iloc[0]


def number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def safe(value: object) -> str:
    return html.escape(str(value))


def validation_summary() -> list[dict]:
    labels = {
        "tfidf": "TF-IDF only",
        "sentiment_features": "Sentiment features only",
        "tfidf_plus_sentiment": "TF-IDF + sentiment features",
        "metadata_only": "Metadata only",
        "tfidf_plus_metadata": "TF-IDF + metadata",
        "tfidf_plus_sentiment_plus_metadata":
            "TF-IDF + sentiment features + metadata",
    }
    rows = []
    for representation, label in labels.items():
        candidates = validation[validation["representation"] == representation]
        best = candidates.sort_values(
            ["macro_f1", "roc_auc", "accuracy"], ascending=False
        ).iloc[0]
        rows.append({
            "features": label,
            "classifier": str(best["model"]).replace("_", " ").title(),
            "C": "—" if pd.isna(best["C"]) else number(float(best["C"]), 1),
            "macro_f1": float(best["macro_f1"]),
            "roc_auc": float(best["roc_auc"]),
        })
    return rows


def topic_summary() -> list[list[str]]:
    return [
        [
            str(row["model"]),
            str(int(row["topic_count"])),
            number(float(row["coherence_cv"])),
            number(float(row["topic_diversity_at_top_n"])),
        ]
        for row in topic_scores.to_dict(orient="records")
    ]


def image_path(relative: str) -> Path:
    path = RUN / relative
    if not path.is_file():
        raise FileNotFoundError(f"Expected experiment figure not found: {path}")
    return path


def make_report() -> Path:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=22, leading=27, textColor=colors.HexColor("#153b5b"),
        alignment=TA_CENTER, spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="Subtitle", parent=styles["Normal"], fontSize=13, leading=18,
        textColor=colors.HexColor("#356a91"), alignment=TA_CENTER, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading1"], fontSize=15, leading=19,
        textColor=colors.HexColor("#153b5b"), spaceBefore=13, spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="Subsection", parent=styles["Heading2"], fontSize=11.5, leading=15,
        textColor=colors.HexColor("#356a91"), spaceBefore=8, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="BodyJustified", parent=styles["BodyText"], fontSize=9.4,
        leading=13.2, alignment=TA_JUSTIFY, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="Small", parent=styles["BodyText"], fontSize=8, leading=10.5,
        textColor=colors.HexColor("#444444"), spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="TableCell", parent=styles["BodyText"], fontSize=8, leading=10,
    ))
    styles.add(ParagraphStyle(
        name="TableHeader", parent=styles["BodyText"], fontSize=8, leading=10,
        textColor=colors.white,
    ))

    def p(text: str, style: str = "BodyJustified") -> Paragraph:
        return Paragraph(text, styles[style])

    def data_table(rows: list[list[object]], widths: list[float]) -> Table:
        wrapped = []
        for row_index, row in enumerate(rows):
            style = "TableHeader" if row_index == 0 else "TableCell"
            wrapped.append([
                cell if isinstance(cell, Paragraph) else p(safe(cell), style)
                for cell in row
            ])
        table = Table(wrapped, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#153b5b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c5d0da")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f1f5f8")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return table

    def add_image(story: list, path: Path, width: float = 6.4 * inch,
                  height: float = 3.6 * inch) -> None:
        image = ReportImage(str(path), width=width, height=height, kind="proportional")
        image.hAlign = "CENTER"
        story.extend([Spacer(1, 5), image, Spacer(1, 6)])

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#d4dde5"))
        canvas.line(0.65 * inch, 0.58 * inch, 7.85 * inch, 0.58 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#596a78"))
        canvas.drawString(0.68 * inch, 0.38 * inch, "Text Mining & Search | Drug Review Analysis")
        canvas.drawRightString(7.82 * inch, 0.38 * inch, f"{doc.page}")
        canvas.restoreState()

    output = OUT / "Project_Report.pdf"
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, rightMargin=0.68 * inch, leftMargin=0.68 * inch,
        topMargin=0.64 * inch, bottomMargin=0.76 * inch,
        title="Mining Patient Experiences with Medicines",
        author="Divyansh Saxena",
    )
    story = [
        Spacer(1, 1.4 * inch),
        p("Mining Patient Experiences with Medicines", "CoverTitle"),
        p("Sentiment Classification and Topic Modelling of Online Drug Reviews", "Subtitle"),
        Spacer(1, 0.45 * inch),
        p("Text Mining &amp; Search Course Project", "Subtitle"),
        p("Divyansh Saxena | MSc Data Science | University of Milano-Bicocca", "Subtitle"),
        Spacer(1, 0.55 * inch),
        p(
            "This report studies patient-written drug reviews through two complementary "
            "text-mining tasks: rating-derived positive/negative sentiment classification "
            "and unsupervised topic modelling. It documents the data, leakage controls, "
            "validation comparisons, held-out results, topic quality measures, and "
            "limitations.",
            "BodyJustified",
        ),
        Spacer(1, 0.25 * inch),
        p("Generated from the saved full-data run; software and sampling details are in "
          "the accompanying run manifest.", "Small"),
        PageBreak(),
    ]

    story.extend([
        p("Abstract", "Section"),
        p(
            f"The project analyzes {manifest['train_rows_raw']:,} raw training rows and "
            f"{manifest['test_rows_raw']:,} raw test rows from the UCI Drugs.com Drug "
            "Review dataset. Ratings 7-10 define positive examples, ratings 1-4 define "
            "negative examples, and ratings 5-6 are excluded from binary classification. "
            "A validation comparison of Logistic Regression and Linear SVM evaluates "
            "TF-IDF, VADER-derived/task-specific sentiment features, metadata, and "
            "combined representations. Duplicate review texts are grouped across "
            "validation and exact train/test text overlaps are excluded from final scoring. "
            "The selected Logistic Regression model with TF-IDF, engineered sentiment "
            "features, and metadata achieves "
            f"accuracy {number(metrics['test_metrics']['accuracy'])}, macro-F1 "
            f"{number(metrics['test_metrics']['macro_f1'])}, and ROC-AUC "
            f"{number(metrics['test_metrics']['roc_auc'])} on "
            f"{metrics['test_overlap_audit']['evaluated_test_rows']:,} unseen-text test "
            "rows. LDA and NMF are compared at K=5, 8, and 12 on 12,000 unique training "
            "reviews using c_v coherence, top-word diversity, and an exploratory "
            "repeat-seed stability check.",
        ),
        p("1. Introduction", "Section"),
        p(
            "Online medication reviews contain both an overall experience signal and "
            "descriptions of effects, duration, efficacy, and treatment context. This "
            "project asks: (1) how well can a classical text classifier distinguish "
            "positive from negative rating-derived sentiment? (2) what recurring themes "
            "appear in review text? The sentiment analysis tests the instructor's "
            "recommendation to engineer features tailored to sentiment rather than relying "
            "only on generic bag-of-words features. The topic analysis is explicitly "
            "separate from supplementary condition-level log-odds term ranking.",
        ),
        p("2. Data and preprocessing", "Section"),
        p(
            f"The supplied split contains {manifest['train_rows_raw']:,} training and "
            f"{manifest['test_rows_raw']:,} test rows with drug, condition, review, rating, "
            "date, and usefulness-count fields. HTML entities and stray wrapping quotes "
            "are normalized; rows with missing/artifact conditions, empty review text, or "
            "invalid ratings are removed. The cleaned training data contain "
            f"{manifest['train_rows_cleaned_with_neutral']:,} rows including the neutral "
            f"band and {manifest['train_rows_binary']:,} binary examples. The cleaned test "
            f"data contain {manifest['test_rows_cleaned_with_neutral']:,} rows including "
            f"neutral ratings and {manifest['test_rows_binary']:,} binary examples.",
        ),
        p(
            "Sentiment labels are derived from ratings: 1-4 negative, 5-6 neutral, and "
            "7-10 positive. Neutral reviews are retained in the preprocessed files and "
            "topic corpus but excluded from the binary classifier. Rating and label fields "
            "are never model inputs. The data are observational, self-selected web reviews, "
            "not a representative patient sample.",
        ),
        p("3. Methods", "Section"),
        p("3.1 Sentiment classification", "Subsection"),
        p(
            "The training binary split is partitioned into a stratified, review-hash-grouped "
            "validation fold. This keeps normalized duplicate review text within a single "
            "fold. Vectorizers, scalers, and metadata-frequency mappings are fit on the "
            "training partition and reused for validation. Candidate representations are "
            "TF-IDF word unigrams/bigrams; sentiment-specific features only; TF-IDF plus "
            "sentiment features; metadata only; TF-IDF plus metadata; and TF-IDF plus "
            "sentiment features plus metadata. The sentiment "
            "features include VADER lexicon and polarity measures, explicit negation and "
            "booster counts, review form (length, punctuation, capitalization, first-person "
            "use), and simple medicine-aspect indicators (efficacy, adverse effects, "
            "duration, and dose).",
        ),
        p(
            "Logistic Regression and Linear SVM are compared across candidate C values "
            "where applicable. Selection uses validation macro-F1, then ROC-AUC, then "
            "accuracy; the held-out test is evaluated once after selection. The final test "
            "source contains exact normalized text overlaps with training. The filter uses "
            "only text hashes, not test ratings or sentiment labels.",
        ),
        p("3.2 Topic modelling", "Subsection"),
        p(
            "LDA is fit to bag-of-words counts and NMF to TF-IDF. The corpus is sampled "
            "uniformly from unique normalized training reviews only (12,000 reviews, seed "
            "42); no test text is used. Topic counts K=5, 8, and 12 are compared. Quality "
            "is summarized by Gensim c_v coherence and top-word diversity. At K=8, topic "
            "stability is estimated by matching reference-seed topics to two alternate "
            "seed runs using maximum one-to-one top-word Jaccard similarity.",
        ),
        PageBreak(),
        p("4. Results", "Section"),
        p("4.1 Sentiment model selection on validation", "Subsection"),
    ])

    val_rows = [["Representation", "Best classifier", "C", "Macro-F1", "ROC-AUC"]]
    for row in validation_summary():
        val_rows.append([
            row["features"], row["classifier"], row["C"],
            number(row["macro_f1"]), number(row["roc_auc"]),
        ])
    story.append(data_table(val_rows, [2.4 * inch, 1.35 * inch, 0.45 * inch,
                                      0.8 * inch, 0.8 * inch]))
    story.extend([
        Spacer(1, 7),
        p(
            "The selected representation is TF-IDF plus engineered sentiment features "
            "plus metadata with Logistic Regression "
            f"(C={metrics['selected_model']['C']}). The best validation macro-F1 for "
            "TF-IDF plus task-specific sentiment features plus metadata is compared "
            "directly with TF-IDF only, engineered features only, TF-IDF plus engineered "
            "features, metadata only, and TF-IDF plus metadata. These values are "
            "validation scores, not final test results.",
        ),
        p("4.2 Final held-out test", "Subsection"),
    ])
    test_metrics = metrics["test_metrics"]
    baseline = metrics["test_majority_baseline"]
    sentiment_rows = [
        ["Model / representation", "Rows", "Accuracy", "Macro-F1",
         "Weighted-F1", "ROC-AUC"],
        [
            "Majority baseline",
            f"{metrics['test_overlap_audit']['evaluated_test_rows']:,}",
            number(baseline["accuracy"]), number(baseline["macro_f1"]),
            number(baseline["weighted_f1"]), number(baseline["roc_auc"]),
        ],
        [
            "Selected Logistic Regression: TF-IDF + engineered sentiment features "
            " + metadata (C=2.0)",
            f"{metrics['test_overlap_audit']['evaluated_test_rows']:,}",
            number(test_metrics["accuracy"]), number(test_metrics["macro_f1"]),
            number(test_metrics["weighted_f1"]), number(test_metrics["roc_auc"]),
        ],
    ]
    story.append(data_table(sentiment_rows, [1.85 * inch, 0.65 * inch, 0.82 * inch,
                                            0.82 * inch, 0.9 * inch, 0.75 * inch]))
    story.extend([
        Spacer(1, 6),
        p(
            f"Of {metrics['test_overlap_audit']['original_test_rows']:,} binary test rows, "
            f"{metrics['test_overlap_audit']['test_rows_with_training_text_overlap']:,} "
            "had exact normalized review text in training and were excluded. The remaining "
            f"{metrics['test_overlap_audit']['evaluated_test_rows']:,} rows contain "
            f"{metrics['class_counts']['test_evaluated']['negative']:,} negative and "
            f"{metrics['class_counts']['test_evaluated']['positive']:,} positive examples. "
            "The majority baseline predicts every row as positive; its high accuracy but "
            "low macro-F1 illustrates why accuracy alone is inadequate for this imbalanced "
            "task. The selected model produced "
            f"{metrics['error_count']:,} misclassified test rows; the saved "
            "sentiment/error_analysis_ids.csv records review IDs, labels, and "
            "source-derived sentiment/aspect indicators for manual inspection.",
        ),
    ])
    add_image(story, image_path("figures/sentiment_confusion_matrix.png"), 5.7 * inch, 3.2 * inch)
    story.extend([
        p("4.3 Topic model comparison", "Subsection"),
    ])
    topic_rows = [["Model", "K", "c_v coherence", "Top-word diversity"]] + topic_summary()
    story.append(data_table(topic_rows, [1.4 * inch, 0.55 * inch, 1.35 * inch,
                                        1.65 * inch]))
    story.extend([
        Spacer(1, 6),
        p(
            "NMF at K=12 has the highest measured c_v coherence in this experiment "
            f"({number(float(topic_scores['coherence_cv'].max()))}); at K=8 it has "
            f"coherence {number(float(nmf_k8_scores['coherence_cv']))} and diversity "
            f"{number(float(nmf_k8_scores['topic_diversity_at_top_n']))}. "
            "These automatic scores help compare settings but do not prove that a topic is "
            "clinically meaningful.",
        ),
    ])
    add_image(story, image_path("figures/topics/topic_coherence_diversity.png"),
              6.2 * inch, 3.0 * inch)

    nmf_topics = topics["topics"]["NMF"]["8"]
    topic_labels = [
        "Treatment experience and daily effects",
        "Birth control and menstrual effects",
        "Pain and relief",
        "Anxiety and depression",
        "Weight change",
        "Perceived efficacy",
        "Acne and skin",
        "Blood pressure and heart effects",
    ]
    topic_rows = [["NMF topic (K=8)", "Illustrative human reading", "Top terms"]]
    for index, words in enumerate(nmf_topics):
        topic_rows.append([
            f"Topic {index + 1}",
            topic_labels[index] if index < len(topic_labels) else "Unlabelled",
            ", ".join(words[:8]),
        ])
    story.extend([
        p("4.4 Example themes from NMF (K=8)", "Subsection"),
        data_table(topic_rows, [0.85 * inch, 2.0 * inch, 3.7 * inch]),
        Spacer(1, 6),
        p(
            "Labels in this table are descriptive interpretations of word clusters, not "
            "ground-truth categories. Representative review IDs and excerpts are available "
            "in the training-only topic output; the report avoids reproducing personal "
            "health narratives.",
        ),
        PageBreak(),
        p("5. Discussion", "Section"),
        p(
            "The classifier substantially outperforms the positive-majority baseline on "
            "macro-F1 and ROC-AUC, including after exact duplicate text is excluded from "
            "test scoring. Negative-class recall is lower than positive-class recall, "
            "consistent with class imbalance and the difficulty of the less frequent class. "
            "The validation ablation measures the professor's recommendation directly: "
            "lexicon, negation, review-form, and aspect features are included as a distinct "
            "representation and alongside TF-IDF. Their incremental value should be judged "
            "from the validation table rather than assumed. In the saved ablation, engineered "
            "features alone were weaker than TF-IDF (macro-F1 0.663 versus 0.823). Adding "
            "them to TF-IDF increased validation macro-F1 from 0.823 to 0.830 and ROC-AUC "
            "from 0.921 to 0.928. The complete TF-IDF + engineered-features + metadata "
            "representation reached the highest validation macro-F1 (0.839) and ROC-AUC "
            "(0.932).",
        ),
        p(
            "Topic clusters recover interpretable themes such as pain relief, contraception, "
            "mood, weight change, acne, and perceived efficacy. NMF's alternate-seed "
            "matched top-word Jaccard stability is "
            f"{number(stability['NMF']['mean_matched_top_word_jaccard'])}; the corresponding "
            "LDA value is "
            f"{number(stability['LDA']['mean_matched_top_word_jaccard'])}. NMF's "
            "nndsvda initialization is deterministic here, so its score of 1.0 reflects "
            "the configured repeated fit and must not be interpreted as clinical validity. "
            "The lower LDA value indicates topic-word variation across the tested seeds.",
        ),
        p("6. Limitations", "Section"),
        p(
            "First, rating-derived labels are noisy proxies for sentiment and do not "
            "represent expert annotation. Second, online reviews are self-selected and "
            "polarized; estimates should not be generalized to all patients. Third, exact "
            "text overlap filtering reduces the test set from 48,438 to 19,495 rows, so "
            "reported metrics apply to unseen-text examples in this source split. Fourth, "
            "the corrected full run used Logistic Regression max_iter=5000 and Linear SVM "
            "max_iter=50000; all recorded candidate and final iterations were below their "
            "configured ceilings and are marked converged in the saved CSV/JSON outputs. "
            "Fifth, topic coherence, diversity, and the small repeat-seed study do not "
            "replace blinded human evaluation or clinical review. Finally, mined themes "
            "are descriptive associations and do not establish medication effectiveness "
            "or causation.",
        ),
        p("7. Conclusion", "Section"),
        p(
            "The project now includes both approved tasks: sentiment classification with "
            "task-specific engineered features and genuine LDA/NMF topic modelling. The "
            "final evaluation documents duplicate-text leakage and uses only unseen-text "
            "test rows. On this dataset, the selected classical model is a useful baseline; "
            "topic outputs are exploratory summaries for human interpretation, not medical "
            "advice.",
        ),
        p("References", "Section"),
        p(
            "Kallumadi, S. &amp; Grasser, F. (2018). <i>Drug Review Dataset (Drugs.com).</i> "
            "UCI Machine Learning Repository. https://doi.org/10.24432/C5SK5S",
            "Small",
        ),
        p(
            "Grasser, F. et al. (2018). <i>Aspect-Based Sentiment Analysis of Drug Reviews "
            "Applying Cross-Domain and Cross-Data Learning.</i> Proceedings of the 2018 "
            "International Conference on Digital Health.",
            "Small",
        ),
        p(
            "Roder, M., Both, A. &amp; Hinneburg, A. (2015). <i>Exploring the Space of Topic "
            "Coherence Measures.</i> WSDM.",
            "Small",
        ),
        Spacer(1, 8),
        p(
            "Reproducibility: Python 3.13.9; NumPy 2.5.1; pandas 3.0.5; SciPy 1.18.1; "
            "scikit-learn 1.10.0. See results/submission_run/run_manifest.json and "
            "EXECUTION_GUIDE.md.",
            "Small",
        ),
    ])
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output


def make_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    navy = RGBColor(21, 59, 91)
    teal = RGBColor(57, 143, 132)
    pale = RGBColor(242, 246, 249)
    dark = RGBColor(38, 50, 56)
    muted = RGBColor(95, 112, 124)

    def textbox(slide, x, y, w, h, text, size, color=dark, bold=False):
        shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = shape.text_frame
        frame.clear()
        frame.word_wrap = True
        frame.margin_left = Inches(0.04)
        frame.margin_right = Inches(0.04)
        frame.margin_top = Inches(0.03)
        paragraph = frame.paragraphs[0]
        paragraph.text = text
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = color
        return shape

    def add_header(slide, title: str, page: int):
        band = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.16)
        )
        band.fill.solid()
        band.fill.fore_color.rgb = teal
        band.line.fill.background()
        textbox(slide, 0.55, 0.34, 12.2, 0.55, title, 26, navy, True)
        textbox(slide, 0.55, 7.12, 9.0, 0.22,
                "Text Mining & Search | Drug Review Analysis", 9, muted)
        textbox(slide, 12.2, 7.08, 0.55, 0.25, str(page), 9, muted)

    def add_bullets(slide, bullets: list[str], x=0.7, y=1.35, w=5.2, h=5.45,
                    font_size=19):
        shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = shape.text_frame
        frame.clear()
        frame.word_wrap = True
        frame.margin_left = Inches(0.1)
        frame.margin_right = Inches(0.12)
        frame.margin_top = Inches(0.08)
        for i, item in enumerate(bullets):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.text = f"• {item}"
            para.level = 0
            para.font.name = "Aptos"
            para.font.size = Pt(font_size)
            para.font.color.rgb = dark
            para.space_after = Pt(13)
        return shape

    def add_chart(slide, relative: str, x=6.1, y=1.4, width=6.7):
        path = image_path(relative)
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(width))

    def content_slide(title: str, bullets: list[str], page: int,
                      chart: str | None = None, font_size: int = 19):
        slide = prs.slides.add_slide(blank)
        add_header(slide, title, page)
        add_bullets(slide, bullets, w=5.15 if chart else 11.8, font_size=font_size)
        if chart:
            add_chart(slide, chart)
        return slide

    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = pale
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.22))
    band.fill.solid()
    band.fill.fore_color.rgb = teal
    band.line.fill.background()
    title_box = textbox(
        slide, 0.9, 1.55, 11.5, 1.4,
        "Mining Patient Experiences with Medicines", 32, navy, True,
    )
    title_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    sub_box = textbox(
        slide, 1.0, 3.05, 11.3, 0.8,
        "Sentiment Classification and Topic Modelling of Online Drug Reviews",
        21, teal, False,
    )
    sub_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    author_box = textbox(
        slide, 1.0, 4.65, 11.3, 0.6,
        "Divyansh Saxena | MSc Data Science | University of Milano-Bicocca",
        16, dark, False,
    )
    author_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    textbox(slide, 1.0, 6.65, 11.3, 0.28, "Text Mining & Search Course Project", 12, muted)
    author_box.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    content_slide(
        "Research questions and goals",
        [
            "Can rating-derived sentiment be classified on unseen review text?",
            "Do task-specific sentiment features add value beyond TF-IDF?",
            "What recurring themes emerge from patient review language?",
            "Keep the work descriptive: no clinical or causal claims.",
        ], 2,
    )
    content_slide(
        "Dataset and data preparation",
        [
            f"{manifest['train_rows_raw']:,} training and {manifest['test_rows_raw']:,} test source rows.",
            f"{manifest['train_rows_binary']:,} cleaned binary training examples.",
            "Positive: rating 7-10; negative: 1-4; neutral 5-6 excluded from classification.",
            "Normalize HTML/whitespace; remove invalid condition, text, and rating rows.",
            "Rating and sentiment label are never classifier inputs.",
        ], 3, "figures/eda/sentiment_distribution.png", 17,
    )
    content_slide(
        "Leakage-aware evaluation",
        [
            "Group identical normalized review text within the validation split.",
            f"{metrics['test_overlap_audit']['test_rows_with_training_text_overlap']:,} exact text overlaps excluded from final test scoring.",
            f"Final test metrics use {metrics['test_overlap_audit']['evaluated_test_rows']:,} unseen-text rows.",
            "No test labels used for filtering, tuning, or topic modelling.",
        ], 4, "figures/sentiment_confusion_matrix.png", 17,
    )
    content_slide(
        "Sentiment features and model comparison",
        [
            "Compare Logistic Regression and Linear SVM.",
            "TF-IDF unigrams/bigrams vs. engineered features vs. combined views.",
            "VADER polarity, negation/booster counts, review form, and medicine aspects.",
            "Select on validation macro-F1, then ROC-AUC; test once.",
            "Validation macro-F1: TF-IDF 0.823; TF-IDF + sentiment 0.830; full representation 0.839.",
        ], 5, "figures/sentiment_model_comparison.png", 17,
    )
    content_slide(
        "Held-out sentiment result",
        [
            "Selected: Logistic Regression + TF-IDF + engineered sentiment features "
            f"+ metadata (C={metrics['selected_model']['C']}).",
            f"Accuracy {number(test_metrics['accuracy'])}; macro-F1 {number(test_metrics['macro_f1'])}.",
            f"ROC-AUC {number(test_metrics['roc_auc'])}; majority baseline AUC {number(baseline['roc_auc'])}.",
            "Rating-derived labels are noisy proxies; negative-class recall is lower.",
        ], 6, "figures/sentiment_confusion_matrix.png", 16,
    )
    best_topic = topic_scores.sort_values("coherence_cv", ascending=False).iloc[0]
    content_slide(
        "Topic modelling: LDA and NMF",
        [
            "Train-only sample: 12,000 unique reviews; K = 5, 8, 12.",
            f"Highest c_v: {best_topic['model']} K={int(best_topic['topic_count'])} "
            f"({number(float(best_topic['coherence_cv']))}).",
            "NMF K=8: coherence 0.584; top-word diversity 0.854.",
            "Compare coherence and diversity; scores do not establish clinical validity.",
        ], 7, "figures/topics/topic_coherence_diversity.png", 16,
    )
    nmf_words = topics["topics"]["NMF"]["8"]
    topic_examples = [
        "Birth control / menstrual effects: " + ", ".join(nmf_words[1][:5]),
        "Pain and relief: " + ", ".join(nmf_words[2][:5]),
        "Mood: " + ", ".join(nmf_words[3][:5]),
        "Weight change: " + ", ".join(nmf_words[4][:5]),
        "Perceived efficacy: " + ", ".join(nmf_words[5][:5]),
        "Skin and blood-pressure themes also appear.",
    ]
    content_slide("Illustrative NMF themes (K=8)", topic_examples, 8, font_size=16)
    content_slide(
        "Interpretation, limitations, and conclusion",
        [
            "Both approved tasks are implemented and evaluated.",
            "Topic stability: LDA "
            f"{number(stability['LDA']['mean_matched_top_word_jaccard'])}; NMF "
            f"{number(stability['NMF']['mean_matched_top_word_jaccard'])} "
            "(exploratory alternate-seed top-word Jaccard).",
            "Corrected run: all Logistic Regression and Linear SVM candidates recorded "
            "convergence below 5,000/50,000 iteration ceilings.",
            f"Error analysis: {metrics['error_count']:,} misclassified test rows; IDs and "
            "sentiment/aspect indicators are saved for review.",
            "Self-selected reviews, proxy labels, and reduced unseen-text test set limit generalization.",
            "Themes are descriptive, not medical advice or causal evidence.",
        ], 9, font_size=16,
    )
    output = OUT / "Project_Presentation.pptx"
    prs.save(output)
    return output


if __name__ == "__main__":
    report_path = make_report()
    slides_path = make_presentation()
    print(f"Generated {report_path}")
    print(f"Generated {slides_path}")
