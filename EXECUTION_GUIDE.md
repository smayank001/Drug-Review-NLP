# Execution and submission guide

## What this project does

The program cleans the Drugs.com review splits, derives positive/negative labels from
ratings, compares sentiment classifiers and feature representations, and fits LDA/NMF
topic models on unique training reviews. Ratings are excluded from model features.
Reviews rated 5 or 6 are kept in the cleaned data and quality reports but left out of the
binary sentiment task.

The final sentiment test excludes test reviews whose normalized text is also present in
training. That prevents exact copied text from making the result look better than
generalization to unseen review text. In the completed run, 28,943 of 48,438 cleaned binary
test rows overlapped training text; metrics therefore use 19,495 rows.

## Windows setup and complete run

Open PowerShell in the project root (`D:\drug_nlp\drug_nlp`):

```powershell
py -m pip install -r requirements.txt
py -m pytest -q
py -m drugnlp.cli info --data "data\drugsComTrain (2).csv"
py -m drugnlp.cli run --train "data\drugsComTrain (2).csv" --test "data\drugsComTest (1).csv" --out "results\submission_run" --processed-out "data\processed_submission_run"
```

The full run may take a long time on CPU. Keep the terminal open until the command prints
the selected model and test metrics. Use a new `--out` and `--processed-out` directory if
you want to preserve an earlier run.

For downloaded TSV files, substitute their actual file names, for example:

```powershell
py -m drugnlp.cli run --train "data\drugsComTrain_raw.tsv" --test "data\drugsComTest_raw.tsv" --out "results\my_run" --processed-out "data\processed_my_run"
```

## Reading the outputs

The full pipeline writes:

- `run_manifest.json`: file paths, software versions, row counts, selected model and topic
  sampling protocol.
- `data_quality\`: raw data-quality summaries and cleaned label counts.
- `sentiment\final_metrics.json`: selected classifier, overlap counts, test metrics and
  majority baseline.
- `sentiment\classification_report.json` and `sentiment\error_analysis_ids.csv`: class
  metrics and source IDs for misclassified rows.
- `sentiment\selected_model_coefficients.csv`: highest/lowest linear model coefficients.
- `tables\sentiment_validation_comparison.csv`: all candidate validation scores.
- `tables\feature_ablation.csv`: the six representative validation feature ablations,
  including TF-IDF, engineered sentiment features, metadata, and combined views.
- `tables\topic_model_comparison.csv`: LDA/NMF coherence and top-word diversity at K=5, 8,
  and 12.
- `tables\topic_stability.csv`: matched top-word Jaccard stability for LDA/NMF at K=8
  across two alternate random seeds.
- `tables\topic_word_tables.csv`, `topics\topic_results.json`, and
  `topics\representative_reviews.csv`: topic terms and training-review examples.
- `figures\`: data, sentiment, and topic charts.

Do not treat `results\sentiment_metrics.json` as final held-out evidence; it is a legacy
sample result. Use only a completed full-data run such as `results\submission_run`.

## Submission package

Recommended course submission contents:

1. `submission\Project_Report.pdf`
2. `submission\Project_Presentation.pptx`
3. This README, `EXECUTION_GUIDE.md`, Python package source, tests, and `requirements.txt`
4. The full-data results required to verify the report
5. A link to the data source and the licence, not the raw data files unless redistribution
   is explicitly permitted

The report and presentation are in English. Before sharing:

- Confirm with the instructors whether an individual project is allowed; the course
  instructions state teams of 2–3.
- Add any required teammate names and course metadata.
- Follow the course's stated Drive submission process.
- Share with both instructors and submit at least seven days before the written exam.
- Check that the shared folder permissions allow both instructors to open the files.

The PDF and PowerPoint can be regenerated from a completed `results\submission_run` using:

```powershell
py submission\build_documents.py
```
