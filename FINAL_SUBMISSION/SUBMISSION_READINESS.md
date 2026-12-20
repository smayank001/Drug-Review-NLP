# Submission readiness

## A. Technical requirements completed

- The UCI Drugs.com data is cleaned and documented.
- Sentiment classification uses a duplicate-grouped validation split.
- Exact test text overlapping training text is excluded without using test labels.
- Logistic Regression and Linear SVM are compared across TF-IDF, engineered sentiment,
  metadata, and combined representations.
- The corrected full run used Logistic Regression max_iter=5000 and Linear SVM
  max_iter=50000. All saved candidate and final model rows record converged=true.
- Genuine LDA and NMF topic modelling was run at K=5, 8, and 12.
- The complete test suite passes: 10 tests passed.

## B. Documentation corrections completed

- The saved machine-readable result identifies the final model as
  `tfidf_plus_sentiment_plus_metadata`.
- The report abstract, held-out test table, presentation slide 6, README, and verification
  document now name the full representation:
  TF-IDF + engineered sentiment features + metadata.
- The PDF, slides, README, verification document, overlap percentages, convergence status,
  feature ablation, topic metrics, and stability values were synchronized.
- The report explicitly explains the professor's feature-engineering recommendation and
  reports the actual improvement: engineered features add modest validation benefit to
  TF-IDF and the full combined representation has the highest validation macro-F1.
- The report includes error-analysis output counts and the saved error-analysis file.
- PDF and presentation content were extracted and checked for the final selected model
  and metrics.

## Final sentiment metrics

- Final model: Logistic Regression with TF-IDF + engineered sentiment features + metadata,
  C=2.0.
- Accuracy: 0.8787.
- Macro-F1: 0.8435.
- Weighted-F1: 0.8770.
- ROC-AUC: 0.9347.
- Final fit: converged in 1,421 iterations under the 5,000-iteration ceiling.
- Majority baseline: accuracy 0.7255, macro-F1 0.4205, ROC-AUC 0.5000.

## Duplicate overlap

- Original binary test rows: 48,438.
- Exact training-text overlap: 28,943 (59.75%).
- Unseen-text rows retained: 19,495 (40.25%).

## Feature-ablation comparison

| Representation | Validation macro-F1 | Validation ROC-AUC |
|---|---:|---:|
| TF-IDF only | 0.8233 | 0.9206 |
| Engineered sentiment features only | 0.6626 | 0.7846 |
| TF-IDF + engineered sentiment features | 0.8305 | 0.9275 |
| Metadata only | 0.4905 | 0.7044 |
| TF-IDF + metadata | 0.8319 | 0.9269 |
| TF-IDF + engineered sentiment features + metadata | 0.8387 | 0.9322 |

Engineered features alone do not outperform TF-IDF, but they improve TF-IDF's validation
macro-F1 by 0.0072 and ROC-AUC by 0.0069. The complete combined representation produced
the highest validation macro-F1.

## Topic modelling

- 12,000 unique training reviews, random seed 42.
- LDA/NMF topic counts: 5, 8, and 12.
- Highest c_v coherence: NMF K=12, 0.6214.
- NMF K=8: c_v coherence 0.5845 and top-word diversity 0.8542.
- K=8 alternate-seed matched top-word Jaccard: LDA 0.3886; NMF 1.0000.
- NMF stability reflects deterministic initialization and is not evidence of clinical
  validity. LDA showed lower seed stability.

## Remaining warnings and limitations

- Rating-derived sentiment is a proxy label, not an expert annotation.
- The online reviews are self-selected and do not represent all patients.
- Removing 59.75% of binary test rows due to exact text overlap reduces the
  representative test population for generalization.
- Topic metrics do not replace blinded human or clinical topic evaluation.
- Topic and review themes are descriptive, not causal or medical advice.

## C. Administrative requirements still pending

- Confirm whether the 2-3-person course team rule permits a one-person project.
- Confirm the exam date and the seven-day pre-exam submission deadline.
- Complete the required Drive/Google Sheet process and share access with both instructors.
- Verify both instructors can open all files before the deadline.
- Do not redistribute raw review files unless UCI and course terms explicitly permit it.

## Submission status

The technical implementation and documentation are complete. The project should not be
described as submitted or fully approved until the administrative actions above are
confirmed.
