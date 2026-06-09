import argparse
from pathlib import Path

from wuziqi_detector.offbeat_book import promote_white_offbeat_book
from wuziqi_detector.opening_book import load_anti_book_entries


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Promote safe white-surprise candidates into the offbeat book.")
    parser.add_argument(
        "--pending",
        action="append",
        default=None,
        help="Pending white-surprise JSONL file. Can be repeated.",
    )
    parser.add_argument(
        "--pending-glob",
        default="data/books/white_surprise_book_batch*_pending.jsonl",
        help="Glob used when --pending is not provided.",
    )
    parser.add_argument("--output", default="data/books/white_offbeat_book.jsonl")
    parser.add_argument("--anti-book", default="data/books/anti_book.jsonl")
    parser.add_argument(
        "--rejected",
        action="append",
        default=["data/books/white_offbeat_book_rejected.jsonl"],
        help="Rejected offbeat candidate JSONL file. Can be repeated.",
    )
    parser.add_argument("--max-popularity", type=int, default=1)
    parser.add_argument("--max-eval-gap", type=int, default=80)
    parser.add_argument("--min-final-score", type=int, default=0)
    parser.add_argument("--promotion-weight", type=int, default=180)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    pending_paths = [Path(path) for path in args.pending] if args.pending else sorted(Path().glob(args.pending_glob))
    summary = promote_white_offbeat_book(
        pending_paths,
        args.output,
        anti_entries=load_anti_book_entries(args.anti_book),
        rejected_paths=args.rejected,
        max_popularity=args.max_popularity,
        max_eval_gap=args.max_eval_gap,
        min_final_score=args.min_final_score,
        promotion_weight=args.promotion_weight,
    )
    print(
        "Promoted {promoted} offbeat rows to {output} "
        "(seen={seen}, existing={existing}, skipped_existing={skipped_existing}, "
        "skipped_rejected={skipped_rejected}, skipped_anti_book={skipped_anti_book}, "
        "skipped_filter={skipped_filter}, removed_rejected={removed_rejected})".format(
            output=args.output,
            **summary.__dict__,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
