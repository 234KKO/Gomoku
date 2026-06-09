import argparse
from pathlib import Path

from wuziqi_detector.engine import (
    EngineSettings,
    PersistentGomocupEngine,
    apply_engine_settings_to_config_file,
    discover_engine_path,
)
from wuziqi_detector.match_eval import (
    MatchEvalJob,
    load_default_match_eval_books,
    run_match_eval_job,
    write_match_eval_report,
    write_match_eval_results,
)
from wuziqi_detector.opening_candidates import load_opening_candidates


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local match eval with book-hit statistics.")
    parser.add_argument("--games", type=int, default=20, help="Number of games/jobs to run.")
    parser.add_argument(
        "--from-candidates",
        default="data/books/opening_26_candidates.jsonl",
        help="Opening candidate JSONL source.",
    )
    parser.add_argument(
        "--candidate-verdict",
        action="append",
        default=None,
        help="Only run candidate rows with this verdict. Can be repeated.",
    )
    parser.add_argument("--source", action="append", default=None, help="Manual Gomocalc-style prefix.")
    parser.add_argument("--engine", default=None, help="Path to Gomocup/Rapfi executable.")
    parser.add_argument("--output", default="data/selfplay/match_eval_20.jsonl")
    parser.add_argument("--report", default="data/reports/match_eval_20.md")
    parser.add_argument("--max-plies", type=int, default=60)
    parser.add_argument("--timeout-ms", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hash-mb", type=int, default=128)
    parser.add_argument("--candidate-range", default="square3_line4")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    jobs = load_jobs_from_args(args)
    if not jobs:
        raise SystemExit("No match eval jobs. Use --from-candidates or --source.")

    engine_path = Path(args.engine) if args.engine else discover_engine_path(".")
    if engine_path is None:
        raise SystemExit("No engine executable found. Use --engine PATH.")

    settings = EngineSettings(
        thread_num=args.threads,
        hash_mb=args.hash_mb,
        candidate_range=args.candidate_range,
    )
    apply_engine_settings_to_config_file(engine_path, settings)
    book_entries, anti_entries = load_default_match_eval_books(".")

    engine = PersistentGomocupEngine(str(engine_path), settings=settings, timeout_ms=args.timeout_ms)
    try:
        results = [
            run_match_eval_job(
                job,
                engine=engine,
                book_entries=book_entries,
                anti_entries=anti_entries,
                settings=settings,
            )
            for job in jobs[: max(0, args.games)]
        ]
    finally:
        engine.close()

    write_match_eval_results(args.output, results)
    write_match_eval_report(args.report, results)
    print(f"Wrote {len(results)} match eval results to {args.output}")
    print(f"Wrote match eval report to {args.report}")
    return 0


def load_jobs_from_args(args) -> list[MatchEvalJob]:
    jobs: list[MatchEvalJob] = []
    if args.source:
        for index, prefix in enumerate(args.source, start=1):
            jobs.append(
                MatchEvalJob(
                    id=f"source-{index}",
                    source="manual",
                    prefix=prefix,
                    max_plies=args.max_plies,
                    timeout_ms=args.timeout_ms,
                )
            )
    if args.from_candidates:
        verdicts = set(args.candidate_verdict or ["balanced", "black_advantage"])
        for candidate in load_opening_candidates(args.from_candidates):
            if candidate.verdict not in verdicts:
                continue
            jobs.append(
                MatchEvalJob(
                    id=f"candidate-{candidate.prefix_after_black5}",
                    source=f"{candidate.source}:{candidate.verdict}",
                    prefix=candidate.prefix_after_black5,
                    max_plies=args.max_plies,
                    timeout_ms=args.timeout_ms,
                )
            )
    return jobs


if __name__ == "__main__":
    raise SystemExit(main())
