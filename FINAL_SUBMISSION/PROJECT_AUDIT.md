# Project Audit

**Project:** Mining Patient Experiences with Medicines: Sentiment Classification and
Topic Modelling of Online Drug Reviews  
**Audit scope:** Existing project archive, checked-out workspace, full train/test CSVs,
documentation, tests, results, figures, and the supplied TM&S project requirements.

## Executive summary

The project idea and dataset are approved by the professor. The repository now contains
the data-quality and preprocessing pipeline, leakage-aware sentiment experiments,
task-specific engineered features, Logistic Regression and Linear SVM comparisons,
genuine LDA and NMF topic modelling, an academic report, and a presentation. The final
technical status is documented below; only the course's administrative team/share
requirements remain external.

The complete dataset splits are available in `data/`. Their dimensions and schema match
the commonly distributed UCI Drugs.com split (161,297 training rows and 53,766 test rows).
The CSV copies in the workspace are byte-identical to the corresponding copies in
Downloads. The source IDs do not overlap. However, **32,131 exact raw review texts occur
in both train and test** (32,630 matching review-and-rating pairs). This must be addressed
explicitly in the evaluation protocol; otherwise identical text can appear on both sides
of the evaluation.

The stored `results/sentiment_metrics.json` is from the 400-row sample and records the
same 400 rows as both training and test data. These are in-sample results and must not be
presented as held-out performance. The README's full-split metrics and charts are not
reproducible evidence until the experiments are run against the supplied full data using a
leakage-aware protocol.

## Inventory reviewed

- `drugnlp/load.py`, `features.py`, `model.py`, `themes.py`, `cli.py`, and `__init__.py`
- `tests/test_load.py`
- `README.md`, `data/README.md`, `requirements.txt`, and `LICENSE`
- `results/sentiment_metrics.json`, `results/negative_themes.json`
- Existing rating, sentiment, themes, and satisfaction figures in `assets/`
- `drug-review-nlp-main.zip` and `drugsCom_raw.zip`
- Full train and test CSV files in `data/` and matching copies in Downloads
- The user-provided 2026–27 TM&S instructions

The supplied project ZIP contains the same baseline package, sample, and figures; it does
not contain additional topic-modelling code, report, or slides. The raw dataset ZIP
contains the tab-separated train/test files.

## Dataset checks

| Check | Training split | Test split |
|---|---:|---:|
| Raw rows | 161,297 | 53,766 |
| Columns | 7 | 7 |
| Missing `condition` | 899 | 295 |
| Scraping-artifact condition rows | 900 | 271 |
| Missing review/rating | 0 / 0 | 0 / 0 |
| Invalid ratings outside 1–10 | 0 | 0 |
| Full-row exact duplicates | 0 | 0 |
| Duplicate raw review text within split | 48,968 | 5,486 |
| HTML-entity-bearing reviews | 104,393 | 34,940 |
| Positive ratings (>=7) | 106,866 | 35,440 |
| Neutral ratings (5–6) | 14,356 | 4,829 |
| Negative ratings (<=4) | 40,075 | 13,497 |

After the current loader removes missing/artifact conditions and neutral ratings, it produces
145,337 training rows (105,749 positive, 39,588 negative) and 48,438 test rows (35,083
positive, 13,355 negative). These counts reproduce the README's stated cleaned split sizes.
The loader uses the expected rating thresholds and excludes neutral examples.

The CSV and TSV files have the same rows, dimensions, and data-quality counts within each
split. Their byte hashes differ because of the file format. The CSV train and test files
are byte-identical to `Downloads/drugsComTrain.csv` and `Downloads/drugsComTest.csv`.
Split IDs are unique within each file and disjoint between files; the data sizes and columns
are consistent with the standard UCI train/test partition. These checks do not independently
prove provenance beyond the supplied source files.

### Duplicate-text and split-integrity concern

The source train and test files have no shared row IDs, but contain 32,131 identical raw
review strings across splits. They also have 32,630 matching review-and-rating pairs.
This likely reflects repeated/copied reviews in the source dataset. Preserving the original
test rows alone would allow the model to encounter exact text during training and final
testing. The implementation must quantify this and use a documented, deterministic,
group-aware strategy so validation/test performance is not inflated by duplicated text.
Any removal or grouping decision must be reported with counts and must not use test labels
for model selection.

## Existing implementation: reusable parts and issues

### Reusable

- `load_reviews` detects CSV versus TSV, decodes HTML entities, normalizes whitespace,
  drops missing/artifact conditions, and derives the agreed binary rating labels.
- `TextFeaturizer` provides a TF-IDF unigram/bigram baseline.
- `StructuredFeaturizer` and `combine` support an optional metadata ablation.
- `model.py` includes a majority baseline and reports accuracy, macro-F1, and ROC-AUC.
- `themes.py` implements weighted log-odds for condition-specific negative-review terms.
  This can remain as a supplementary analysis, clearly separate from topic modelling.
- The project has four existing tests and a clear basic CLI.

### Gaps and correctness risks

1. **No topic model:** weighted log-odds ranks discriminative terms; it is not LDA/NMF topic
   modelling and cannot fulfil the second approved core task.
2. **Sentiment-specific representation was completed:** VADER polarity, lexicon counts,
   negation, booster words, review form, punctuation and medicine-aspect indicators are
   included and compared in a six-way ablation.
   The professor's recommendation calls for measured, task-tailored textual features.
3. **No meaningful classifier comparison:** only logistic regression is implemented;
   Linear SVM and feature ablations are absent.
4. **No validation/model selection:** no validation split or cross-validation is used.
5. **Current sample metrics are invalid for generalization:** the same 400 rows were used
   for training and testing (`n_train == n_test == 400`), causing in-sample evaluation.
6. **Published full-data claims are unverified:** the README states 90.4% accuracy,
   0.876 macro-F1, and 0.954 ROC-AUC, but the persisted metrics JSON is the 400-row
   in-sample result. The README figures/results need regeneration from actual final runs.
7. **Feature transformation consistency:** year imputation currently calculates a median
   separately on each frame, including the test frame; frequency metadata is also derived
   independently per split. Learned transforms and metadata mappings should be fitted on
   training partitions and applied unchanged to validation/test.
8. **Text duplicates:** near 32k exact raw review texts overlap across supplied splits.
   Duplicate groups also occur within each split and require documented treatment.
9. **Metric/report coverage:** weighted F1, precision, recall, confusion matrix, per-class
   report, topic coherence/diversity, and error analysis are not persisted.
10. **Missing deliverables:** there is no report PDF, presentation, audit, execution guide,
    topic output, or final verification report.
11. **Environment is incomplete for requested deliverables:** pandas, NumPy, scikit-learn,
    matplotlib, pytest, and reportlab are installed. Gensim, python-docx, python-pptx, and
    seaborn are not currently installed. Additional dependencies should be added only if
    required by the final implementation.
12. **Data handling/licence:** raw data is present locally but should not be redistributed
    in the final submission unless the applicable dataset terms permit it. The data README
    should give acquisition/licence details and explain where local files belong.
13. **Team requirement:** course instructions state teams of 2–3. The submitted proposal
    names one student; confirm with the instructors whether an individual project is
    permitted.

## Existing results and figure review

- `sentiment_metrics.json` reports 0.98 accuracy and 0.9979 ROC-AUC for text on the
  400-row sample, trained and evaluated on those same rows. It is not a valid test result.
- `negative_themes.json` contains supplementary log-odds terms; it is not evidence of LDA
  or NMF.
- The rating figure has counts consistent with the raw training-file rating counts.
- The sentiment figure labels a held-out test set of 48,438 and reproduces the README
  claims, but its source run/configuration is not included in the repository.
- The themes and satisfaction figures are consistent in subject with the supplementary
  log-odds and condition summaries. They must be regenerated from a reproducible final
  pipeline and documented data split.

## Implementation and verification plan

1. Keep this audit as the baseline record. Preserve the approved title, dataset, and two
   tasks.
2. Add robust CSV/TSV loading, explicit cleaning/data-quality reporting, neutral-label
   accounting, and duplicate-text identifiers. Preserve raw files and the supplied split
   IDs.
3. Specify and implement a leakage-aware duplicate strategy before training. Use a
   group-aware training/validation split. For final evaluation, retain an untouched
   original test partition while ensuring exact duplicate content cannot make the final
   result misleading; report both the original split overlap and the evaluated-row counts.
4. Implement a baseline and TF-IDF word unigram/bigram models with Logistic Regression
   and Linear SVM. Add transparent sentiment-specific lexicon, negation, intensifier,
   aspect, first-person, length, punctuation, and emphasis features; use a documented
   resource rather than inventing sentiment scores.
5. Fit vectorizers, scalers, feature selection, and model selection only within training
   partitions. Do not include rating as an input feature. Do not use the test set for
   hyperparameter, topic-count, or feature decisions.
6. Compare majority baseline, TF-IDF-only, engineered-features-only, TF-IDF plus
   engineered features, and a justified structured-metadata ablation. Compare Logistic
   Regression and Linear SVM with a validation-based selection protocol.
7. Implement LDA on BoW and NMF on TF-IDF with documented topic counts and reproducible
   sampling if needed. Evaluate coherence, topic diversity, stability/sensitivity, top
   terms, representative reviews, and human interpretability using training data only.
8. Produce data-quality reports, actual metrics, error examples, tables, and charts from
   executed experiments. Retain weighted log-odds only as a clearly labelled extra.
9. Add focused tests for loading/cleaning, label boundaries, leakage prevention,
   sentiment-specific features, model output shape, and topic-model output.
10. Update README and requirements; create an execution guide, English report PDF, oral
    presentation, and final verification checklist only after results are actually run.
11. Run the full tests and complete pipeline on the actual supplied splits. Reconcile all
    reported numbers, tables, and figures against the saved outputs.

## Implementation and final-run status

The implementation and full-data run have since been completed. The trained model was
selected on a grouped validation partition and evaluated once on test rows whose exact
normalized review text did not occur in training. Of 48,438 cleaned binary test rows,
28,943 overlapped training text and were excluded; the final metrics use 19,495 rows.

The selected classifier is Logistic Regression with TF-IDF, sentiment features, and metadata
(`C=2.0`): accuracy 0.8787, macro-F1 0.8435, weighted-F1 0.8770, and ROC-AUC 0.9347. The majority
baseline has accuracy 0.7255, macro-F1 0.4205, and ROC-AUC 0.5000.

LDA and NMF were evaluated at K=5, 8, and 12 on 12,000 unique training reviews. NMF at
K=12 had c_v coherence 0.6214. At K=8, matched top-word Jaccard stability across two
alternate seeds was 0.3886 for LDA and 1.0000 for NMF; the latter uses deterministic
initialization and should not be interpreted as clinical validity. The 10-test suite
passes, and the PDF report and nine-slide presentation were generated and checked against
the saved metrics.

The corrected full run used Logistic Regression max_iter=5000 and Linear SVM max_iter=50000.
Every saved candidate and the selected final fit recorded converged=true. Administrative submission is
still pending instructor confirmation about the course's 2–3-person team requirement,
deadline confirmation, and Drive sharing with both instructors.

**Audit status:** Initial audit, implementation, full-data experiments, and deliverable
verification completed. Administrative submission checks remain outstanding.
