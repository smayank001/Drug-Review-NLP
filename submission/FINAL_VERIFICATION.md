# Final verification

## Completed and checked

- Full pipeline completed on the supplied data:
  - Training: 161,297 raw rows; 145,337 binary rows after cleaning and neutral exclusion.
  - Test: 53,766 raw rows; 48,438 binary rows after cleaning and neutral exclusion.
  - Exact normalized review text overlap: 28,943 test rows excluded from final scoring.
  - Evaluated test set: 19,495 rows.
- Final selected sentiment model: Logistic Regression with TF-IDF + engineered sentiment
  features + metadata, `C=2.0`.
  - Accuracy: 0.8787; macro-F1: 0.8435; weighted-F1: 0.8770; ROC-AUC: 0.9347.
  - Majority baseline: accuracy 0.7255; macro-F1 0.4205; ROC-AUC 0.5000.
  - Overlap: original test 48,438; overlap 28,943 (59.75%); retained 19,495 (40.25%).
- Feature ablation (validation macro-F1): TF-IDF 0.8233; sentiment features 0.6626;
  TF-IDF + sentiment 0.8305; metadata 0.4905; TF-IDF + metadata 0.8319;
  TF-IDF + sentiment + metadata 0.8387. Engineered features improve TF-IDF modestly
  and reach the highest full ablation macro-F1 when combined with TF-IDF and metadata.
- Convergence: Logistic Regression maximum 5,000 iterations; Linear SVM maximum 50,000.
  Every candidate and the final selected fit recorded `converged=true` and `n_iter` below
  the ceiling. No convergence warnings appeared in the corrected full run.
- Topic experiments: LDA and NMF at K=5, 8, and 12 on 12,000 unique training reviews.
  - Highest c_v coherence: NMF, K=12, 0.6214.
  - Repeat-seed matched top-word Jaccard at K=8: LDA 0.3886; NMF 1.0000.
- Test suite: `py -m pytest -q` — **10 passed**.
- End-to-end sample CLI smoke test completed and emitted metrics, topic outputs, tables, and
  charts.
- Generated deliverables validated:
  - `Project_Report.pdf`: 5 pages; extracted text contains the verified sentiment and
    topic-stability metrics and the convergence caveat.
  - `Project_Presentation.pptx`: 9 slides; extracted slide text contains the verified
    metrics and topic-modelling material.

## Known warnings and limitations

- No target leakage was introduced: duplicate normalized text was grouped within
  validation, and test overlap was removed using only review hashes.
- Test rows with duplicate text were removed without using test labels. The final metrics
  therefore describe unseen-text rows from this supplied test split, not every source test
  row.
- Ratings are proxy sentiment labels, and the online review sample is self-selected.
- The NMF repeat-seed result is 1.0 with the configured deterministic initialization; this
  is not evidence of clinical validity. LDA topics showed lower seed stability.
- Generated topic representative reviews and processed datasets can contain sensitive
  health narratives. Share only the material required by the course, and check data-use
  terms before distributing raw or processed data.

## Before sharing with the instructors

- **Confirm eligibility:** the course instructions specify teams of 2–3, while the
  proposal names one student. Ask whether solo work is allowed, or add approved teammate
  names to the report and slides.
- Confirm the exam date and meet the required deadline: at least seven days before the
  written exam.
- Use the course's required Drive submission process; grant access to both instructors and
  verify the link opens for them.
- Include the English report, slide deck, Python source, README, execution guide, and
  requirements. Do not include raw data unless redistribution is explicitly allowed.

Until these administrative confirmations and the Drive share are complete, the project
files are prepared, but the course submission itself is not yet complete.
