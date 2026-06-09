import argparse
from pathlib import Path

from wuziqi_detector.selfplay_triage import (
    format_triage_report,
    load_selfplay_rows,
    make_confirm_jobs,
    write_avoid_book_entries,
    write_confirm_jobs,
    write_triage_report,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Triage selfplay JSONL results.")
    parser.add_argument("--input", required=True, help="Selfplay result JSONL path.")
    parser.add_argument("--report", required=True, help="Markdown triage report path.")
    parser.add_argument("--title", default="Selfplay", help="Report title prefix.")
    parser.add_argument("--jobs-out", default=None, help="Optional confirm-job JSONL output path.")
    parser.add_argument("--source-name", default=None, help="Source label for generated confirm jobs.")
    parser.add_argument("--confirm-max-plies", type=int, default=36)
    parser.add_argument("--confirm-timeout-ms", type=int, default=3000)
    parser.add_argument("--survivor-limit", type=int, default=0)
    parser.add_argument(
        "--avoid-rejected-out",
        default="data/books/white_offbeat_book_rejected.jsonl",
        help="JSONL path for confirmed failed white-offbeat candidates.",
    )
    parser.add_argument(
        "--avoid-anti-book-out",
        default="data/books/anti_book.jsonl",
        help="Anti-Book JSONL path for confirmed bad white moves.",
    )
    parser.add_argument(
        "--no-avoid-book-write",
        action="store_true",
        help="Do not write Avoid For Now rows to rejected/Anti-Book files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rows = load_selfplay_rows(args.input)
    report = format_triage_report(rows, input_label=args.input, title=args.title)
    write_triage_report(args.report, report)
    print(f"Wrote triage report to {args.report}")

    source_name = args.source_name or Path(args.input).stem
    if not args.no_avoid_book_write:
        avoid_summary = write_avoid_book_entries(
            rows,
            rejected_path=args.avoid_rejected_out,
            anti_book_path=args.avoid_anti_book_out,
            source_name=source_name,
            verification_path=args.report,
        )
        print(
            "Wrote Avoid rows "
            f"(candidates={avoid_summary.candidates}, "
            f"rejected_written={avoid_summary.rejected_written}, "
            f"anti_book_written={avoid_summary.anti_book_written}, "
            f"skipped_invalid={avoid_summary.skipped_invalid})"
        )

    if args.jobs_out:
        jobs = make_confirm_jobs(
            rows,
            source_name=source_name,
            max_plies=args.confirm_max_plies,
            timeout_ms=args.confirm_timeout_ms,
            survivor_limit=args.survivor_limit,
        )
        write_confirm_jobs(args.jobs_out, jobs)
        print(f"Wrote {len(jobs)} confirm jobs to {args.jobs_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
