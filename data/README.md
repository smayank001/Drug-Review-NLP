# Dataset

This project uses the **Drug Review Dataset (Drugs.com)** from the UCI Machine Learning
Repository:

- Kallumadi, S. & Grässer, F. (2018). https://doi.org/10.24432/C5SK5S
- Dataset page: https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com
- Licence: CC BY 4.0, according to the UCI dataset record.

The full source files are not included as part of this repository's deliverables. Obtain
the train and test splits from UCI and keep the downloaded files in this directory. The
pipeline accepts `.csv` and `.tsv` files with the usual Drugs.com columns.

The checked-out workspace used these supplied CSVs:

- `drugsComTrain (2).csv` — 161,297 raw rows.
- `drugsComTest (1).csv` — 53,766 raw rows.
- `sample_reviews.csv` — small project sample for a quick check only; do not use it to
  report final performance.

The names in a different download may be `drugsComTrain_raw.tsv` and
`drugsComTest_raw.tsv`. Pass the actual paths to the CLI rather than renaming or modifying
the raw files. The full pipeline writes cleaned CSV.GZ copies to the directory passed with
`--processed-out`.

The source train/test splits contain exact review-text overlaps. The pipeline reports the
counts and excludes exact normalized text matches from final test scoring; it does not
change the source files. Review text may include sensitive personal health experiences:
avoid sharing raw review text outside the course requirements and do not redistribute
dataset files without checking the source licence and course policy.
