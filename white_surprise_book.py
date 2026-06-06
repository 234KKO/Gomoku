import argparse
from pathlib import Path

from wuziqi_detector.engine import (
    EngineSettings,
    PersistentGomocupEngine,
    apply_engine_settings_to_config_file,
    discover_engine_path,
)
from wuziqi_detector.opening_candidates import load_opening_candidates
from wuziqi_detector.renjunet import iter_renjunet_games
from wuziqi_detector.white_surprise_book import (
    candidate_summary,
    evaluate_white_surprise_filters,
    generate_white_surprise_candidates,
    make_white_surprise_confirm_jobs,
    prefixes_from_opening_candidates,
    write_white_surprise_audit,
    write_white_surprise_confirm_jobs,
    write_white_surprise_pending,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate low-popularity safe white surprise-book candidates."
    )
    parser.add_argument(
        "--candidates",
        default="data/books/opening_26_candidates.jsonl",
        help="Opening candidate JSONL source.",
    )
    parser.add_argument(
        "--output",
        default="data/books/white_surprise_book_pending.jsonl",
        help="Pending safe low-popularity JSONL output.",
    )
    parser.add_argument(
        "--audit-output",
        default="data/books/white_surprise_book_audit.jsonl",
        help="All checked candidates with safe/poison/longest_survival labels.",
    )
    parser.add_argument(
        "--confirm-jobs-output",
        default="data/selfplay/jobs_white_surprise_confirm.jsonl",
        help="Selfplay confirm-job JSONL for second-pass accepted candidates.",
    )
    parser.add_argument("--engine", default=None, help="Path to Gomocup/Rapfi executable.")
    parser.add_argument("--renjunet-db", default="data/renjunet-games.xml.gz")
    parser.add_argument("--renjunet-limit", type=int, default=None)
    parser.add_argument("--candidate-verdict", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of opening prefixes.")
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--low-popularity-max", type=int, default=1)
    parser.add_argument("--renjunet-min-count", type=int, default=1)
    parser.add_argument("--renjunet-high-candidates", type=int, default=6)
    parser.add_argument("--renjunet-low-candidates", type=int, default=6)
    parser.add_argument("--nearby-radius", type=int, default=2)
    parser.add_argument("--white-timeout-ms", type=int, default=3000)
    parser.add_argument("--black-timeout-ms", type=int, default=7000)
    parser.add_argument("--skip-second-pass", action="store_true")
    parser.add_argument("--risk-timeout-ms", type=int, default=7000)
    parser.add_argument("--max-eval-gap", type=int, default=80)
    parser.add_argument("--min-final-score", type=int, default=0)
    parser.add_argument("--confirm-max-plies", type=int, default=36)
    parser.add_argument("--confirm-timeout-ms", type=int, default=3000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hash-mb", type=int, default=128)
    parser.add_argument("--candidate-range", default="square3_line4")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    verdicts = set(args.candidate_verdict) if args.candidate_verdict else None
    prefixes = prefixes_from_opening_candidates(
        load_opening_candidates(args.candidates),
        verdicts=verdicts,
    )
    if args.limit is not None:
        prefixes = prefixes[: max(0, args.limit)]
    if not prefixes:
        raise SystemExit("No opening prefixes to scan.")

    renjunet_db = Path(args.renjunet_db)
    games = iter_renjunet_games(renjunet_db, limit=args.renjunet_limit) if renjunet_db.exists() else []

    engine_path = Path(args.engine) if args.engine else discover_engine_path(".")
    if engine_path is None:
        raise SystemExit("No engine executable found. Use --engine PATH.")

    settings = EngineSettings(
        thread_num=args.threads,
        hash_mb=args.hash_mb,
        candidate_range=args.candidate_range,
    )
    apply_engine_settings_to_config_file(engine_path, settings)

    engine = PersistentGomocupEngine(
        str(engine_path),
        settings=settings,
        timeout_ms=max(args.white_timeout_ms, args.black_timeout_ms),
    )
    try:
        results = generate_white_surprise_candidates(
            prefixes,
            engine,
            settings,
            games=games,
            max_candidates=args.max_candidates,
            low_popularity_max=args.low_popularity_max,
            white_timeout_ms=args.white_timeout_ms,
            black_timeout_ms=args.black_timeout_ms,
            nearby_radius=args.nearby_radius,
            renjunet_min_count=args.renjunet_min_count,
            renjunet_high_candidates=args.renjunet_high_candidates,
            renjunet_low_candidates=args.renjunet_low_candidates,
        )
        filters = []
        if not args.skip_second_pass:
            filters = evaluate_white_surprise_filters(
                results,
                engine,
                settings,
                low_popularity_max=args.low_popularity_max,
                risk_timeout_ms=args.risk_timeout_ms,
            )
    finally:
        engine.close()

    pending_count = write_white_surprise_pending(
        args.output,
        results,
        max_popularity=args.low_popularity_max,
        filters=filters,
    )
    audit_count = write_white_surprise_audit(args.audit_output, results)
    confirm_jobs = make_white_surprise_confirm_jobs(
        filters,
        max_eval_gap=args.max_eval_gap,
        min_final_score=args.min_final_score,
        max_plies=args.confirm_max_plies,
        timeout_ms=args.confirm_timeout_ms,
    )
    confirm_count = write_white_surprise_confirm_jobs(args.confirm_jobs_output, confirm_jobs)
    print(f"Scanned {len(prefixes)} prefixes and {audit_count} white replies.")
    print(f"Summary: {candidate_summary(results)}")
    print(f"Second-pass filters: {len(filters)}")
    print(f"Wrote {pending_count} pending rows to {args.output}")
    print(f"Wrote audit rows to {args.audit_output}")
    print(f"Wrote {confirm_count} confirm jobs to {args.confirm_jobs_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
