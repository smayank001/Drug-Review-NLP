# Mining Patient Experiences with Medicines

**Sentiment classification and topic modelling of online drug reviews**

Course project for Text Mining & Search, MSc Data Science, University of Milano-Bicocca.  
Author: Divyansh Saxena.

This project analyzes the UCI Drugs.com Drug Review dataset to:

1. classify reviews as positive or negative from rating-derived labels; and
2. discover recurring themes with Latent Dirichlet Allocation (LDA) and Non-negative
   Matrix Factorization (NMF).

The approved project proposal is suitable for the course. This repository now includes
the analysis pipeline, full-split results, tests, a written report, and presentation files.
Before submission, confirm the course's stated 2–3-person team rule with the instructors,
because the proposal names one author.

## Current full-data results

The final sentiment model was selected using a duplicate-grouped validation split and then
evaluated on the supplied test split after removing exact normalized review-text overlap
with training. Test labels were not used for filtering or model selection.

| Test result | Value |
|---|---:|
| Test rows before overlap filtering | 48,438 |
| Exact-text overlaps excluded | 28,943 |
| Unseen-text rows evaluated | 19,495 |
| Selected model | Logistic Regression, TF-IDF + sentiment features + metadata, C=2 |
| Accuracy | 0.879 |
| Macro-F1 | 0.843 |
| Weighted-F1 | 0.877 |
| ROC-AUC | 0.935 |
| Majority-baseline accuracy / macro-F1 / ROC-AUC | 0.726 / 0.420 / 0.500 |

The overlap count is 59.75% of the supplied binary test rows; 40.25% remains for
unseen-text evaluation.

Ratings are noisy proxy labels, not human-annotated sentiment. The corrected full run
used LogisticRegression with 5,000 maximum iterations and LinearSVM with 50,000 maximum
iterations. Every saved candidate and the selected final fit recorded `converged=true`.

For topics, LDA and NMF were evaluated at K=5, 8, and 12 on a reproducible sample of 12,000
unique training reviews. NMF at K=12 had the highest measured c_v coherence (0.621); NMF
at K=8 had c_v 0.584 and top-word diversity 0.854. A repeated-seed top-word stability
check is also included. See the report and the machine-readable output files for details.

## Methods

- **Preprocessing:** CSV/TSV loading, HTML entity decoding, whitespace normalization,
  invalid-row filtering, explicit neutral-label accounting, and duplicate-text hashes.
- **Sentiment labels:** rating >=7 is positive; rating <=4 is negative; ratings 5–6 are
  retained in data-quality outputs but excluded from binary classification.
- **Feature comparison:** word unigram/bigram TF-IDF; VADER lexicon and polarity features;
  deterministic negation, booster, review-form and medicine-aspect features; metadata-only
  and combined feature views.
- **Classifiers:** Logistic Regression and Linear SVM, compared on a validation partition
  with a majority-class baseline. Model selection uses macro-F1, then ROC-AUC.
- **Topic modelling:** LDA on bag-of-words and NMF on TF-IDF; topic counts 5, 8, and 12;
  c_v coherence, top-word diversity, representative review IDs, and repeat-seed stability.
- **Leakage control:** duplicate normalized review texts are kept within one validation
  group. For the final test, test texts found in training are excluded without consulting
  their ratings or sentiment labels.

## Feature ablation

| Feature representation | Best model | C | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|
| TF-IDF only | Logistic Regression | 2.0 | 0.8233 | 0.9206 |
| Sentiment features only | Logistic Regression | 1.0 | 0.6626 | 0.7846 |
| TF-IDF + sentiment features | Logistic Regression | 2.0 | 0.8305 | 0.9275 |
| Metadata only | Logistic Regression | 1.0 | 0.4905 | 0.7044 |
| TF-IDF + metadata | Logistic Regression | 2.0 | 0.8319 | 0.9269 |
| TF-IDF + sentiment features + metadata | Logistic Regression | 2.0 | 0.8387 | 0.9322 |

This is the actual validation ablation. Engineered sentiment features alone are weaker
than TF-IDF but add a modest improvement to TF-IDF (macro-F1 +0.0072 and ROC-AUC +0.0069
against TF-IDF only). Adding metadata to TF-IDF plus sentiment features improves validation
macro-F1 by 0.0082 relative to TF-IDF plus sentiment features. The final selected model
is TF-IDF + sentiment features + metadata because it has the highest validation macro-F1
and ROC-AUC among the six representations.

## Install and run (Windows)

Use the full CSVs already in `data/`, or follow [data/README.md](data/README.md) to obtain
the source files. From the project root:

```powershell
py -m pip install -r requirements.txt
py -m drugnlp.cli info --data "data\drugsComTrain (2).csv"
py -m drugnlp.cli run --train "data\drugsComTrain (2).csv" --test "data\drugsComTest (1).csv" --out "results\submission_run" --processed-out "data\processed_submission_run"
```

The complete pipeline can take a long time on a CPU. The default topic sample is 12,000
reviews. For a quick functional check, use the smaller `data\sample_reviews.csv` through
the test suite; the sample is not suitable for reporting model performance.

See [EXECUTION_GUIDE.md](EXECUTION_GUIDE.md) for all commands, expected outputs, and
submission steps.

## Submission deliverables

- [submission/Project_Report.pdf](submission/Project_Report.pdf) — English academic report.
- [submission/Project_Presentation.pptx](submission/Project_Presentation.pptx) — oral
  presentation slides.
- [submission/FINAL_VERIFICATION.md](submission/FINAL_VERIFICATION.md) — run checks and
  remaining administrative confirmations.
- `drugnlp/`, `tests/`, `requirements.txt`, and this README — source and reproduction
  instructions.
- `results/submission_run/` — metrics, tables, plots, data-quality reports, topic outputs,
  error IDs, and run manifest.

Do not upload the raw dataset unless the UCI licence and course instructions permit it.
Follow the course's required Drive submission process, share with both instructors, and
submit at least seven days before the written exam as specified in the course instructions.

## Tests

```powershell
py -m pytest -q
```

## Important limitations

- The dataset is self-selected online feedback, not representative of all patients.
- Ratings are used as proxy sentiment labels; they are not independent human annotations.
- Removing exact train/test text overlap reduces the final evaluation set substantially.
- The corrected full run recorded converged fits under 5,000 Logistic Regression and
  50,000 Linear SVM iteration ceilings.
- Topic stability is exploratory: LDA varies across seeds, and the NMF initialization used
  here is deterministic. Topic coherence and diversity do not establish clinical validity.
- Topic excerpts and mined terms describe review text and do not establish causality,
  treatment effectiveness, or safety conclusions.

## References

- Kallumadi, S. & Grässer, F. (2018). *Drug Review Dataset (Drugs.com).* UCI Machine
  Learning Repository. https://doi.org/10.24432/C5SK5S
- Grässer, F. et al. (2018). *Aspect-Based Sentiment Analysis of Drug Reviews Applying
  Cross-Domain and Cross-Data Learning.* Proceedings of the 2018 International Conference
  on Digital Health.
- Röder, M., Both, A. & Hinneburg, A. (2015). *Exploring the Space of Topic Coherence
  Measures.* WSDM.

See [LICENSE](LICENSE) for project code licensing.
