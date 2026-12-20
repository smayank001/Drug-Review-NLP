"""Command-line entry point for drugnlp.

Examples
--------
  python -m drugnlp.cli info   --data data/sample_reviews.csv
  python -m drugnlp.cli train  --train drugsComTrain_raw.tsv --test drugsComTest_raw.tsv
  python -m drugnlp.cli themes --data drugsComTrain_raw.tsv --top 8
  python -m drugnlp.cli run    --train drugsComTrain_raw.tsv --test drugsComTest_raw.tsv
"""
from __future__ import annotations

import argparse
import json
import sys

from .load import data_quality_report, dataset_summary, load_reviews


def _cmd_info(args: argparse.Namespace) -> None:
    df = load_reviews(args.data)
    print(json.dumps({
        "cleaned_binary_summary": dataset_summary(df),
        "raw_data_quality": data_quality_report(args.data),
    }, indent=2))


def _cmd_train(args: argparse.Namespace) -> None:
    from .model import run
    tr, te = load_reviews(args.train), load_reviews(args.test)
    res = run(tr, te, out_dir=args.out)
    final = res["final"]
    selected = final["selected_model"]
    metrics = final["test_metrics"]
    print(f"Selected on validation: {selected['classifier']} + "
          f"{selected['representation']} (C={selected['C']})")
    print(f"Final unseen-text test : n={final['test_overlap_audit']['evaluated_test_rows']}  "
          f"accuracy {metrics['accuracy']:.3f}  macro-F1 {metrics['macro_f1']:.3f}  "
          f"weighted-F1 {metrics['weighted_f1']:.3f}  ROC-AUC {metrics['roc_auc']:.3f}")
    print(f"Excluded exact-text overlap rows: "
          f"{final['test_overlap_audit']['test_rows_with_training_text_overlap']}")
    print(f"Wrote {args.out}/sentiment/final_metrics.json")


def _cmd_run(args: argparse.Namespace) -> None:
    from .pipeline import run_full_pipeline
    result = run_full_pipeline(
        args.train, args.test, out_dir=args.out, processed_dir=args.processed_out,
        max_topic_documents=args.max_topic_documents, random_state=args.seed,
    )
    final = result["sentiment"]["final"]
    metrics = final["test_metrics"]
    selected = final["selected_model"]
    print(f"Selected classifier: {selected['classifier']} + "
          f"{selected['representation']} (C={selected['C']})")
    print(f"Final unseen-text test: n={final['test_overlap_audit']['evaluated_test_rows']}  "
          f"accuracy={metrics['accuracy']:.3f} macro-F1={metrics['macro_f1']:.3f} "
          f"weighted-F1={metrics['weighted_f1']:.3f} ROC-AUC={metrics['roc_auc']:.3f}")
    print(f"Topic sample: {result['topics']['sampling']['sampled_documents']} unique "
          "training reviews")
    print(f"Outputs: {args.out}")


def _cmd_themes(args: argparse.Namespace) -> None:
    from .themes import distinctive_negative_terms, satisfaction_by_condition
    df = load_reviews(args.data)
    print("Lowest-satisfaction conditions:")
    print(satisfaction_by_condition(df).to_string())
    print("\nDistinctive negative-review terms:")
    for cond, terms in distinctive_negative_terms(df, top_conditions=args.top).items():
        print(f"- {cond}: {', '.join(terms)}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="drugnlp")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("info", help="print dataset summary")
    pi.add_argument("--data", required=True)
    pi.set_defaults(func=_cmd_info)

    pt = sub.add_parser("train", help="train and evaluate sentiment models")
    pt.add_argument("--train", required=True)
    pt.add_argument("--test", required=True)
    pt.add_argument("--out", default="results")
    pt.set_defaults(func=_cmd_train)

    pm = sub.add_parser("themes", help="complaint terms and low-satisfaction conditions")
    pm.add_argument("--data", required=True)
    pm.add_argument("--top", type=int, default=8)
    pm.set_defaults(func=_cmd_themes)

    pr = sub.add_parser("run", help="run preprocessing, sentiment, and topic experiments")
    pr.add_argument("--train", required=True)
    pr.add_argument("--test", required=True)
    pr.add_argument("--out", default="results")
    pr.add_argument("--processed-out", default="data/processed")
    pr.add_argument("--max-topic-documents", type=int, default=12000)
    pr.add_argument("--seed", type=int, default=42)
    pr.set_defaults(func=_cmd_run)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
