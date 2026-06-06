import argparse
import json
from pathlib import Path

from wuziqi_detector.engine import (
    EngineSettings,
    PersistentGomocupEngine,
    apply_engine_settings_to_config_file,
    discover_engine_path,
)
from wuziqi_detector.opening_candidates import load_opening_candidates
from wuziqi_detector.opening_book import load_book_entries, load_counter_book_entries
from wuziqi_detector.selfplay import (
    SelfPlayJob,
    jobs_from_opening_candidates,
    jobs_from_book_entries,
    load_selfplay_jobs,
    run_selfplay_job,
    write_selfplay_report,
    write_selfplay_results,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run offline selfplay opening experiments.")
    parser.add_argument("--jobs", default=None, help="JSONL selfplay job file.")
    parser.add_argument("--from-book", default=None, help="Generate jobs from a main/counter book JSONL file.")
    parser.add_argument("--from-candidates", default=None, help="Generate jobs from opening candidate JSONL file.")
    parser.add_argument(
        "--candidate-verdict",
        action="append",
        default=None,
        help="Only run candidate rows with this verdict. Can be repeated.",
    )
    parser.add_argument("--source", default=None, help="Single Gomocalc-style prefix, e.g. h8g9f9.")
    parser.add_argument("--engine", default=None, help="Path to Gomocup/Rapfi executable.")
    parser.add_argument("--output", default="data/selfplay/results.jsonl", help="Result JSONL output path.")
    parser.add_argument("--report", default="data/reports/selfplay_summary.md", help="Markdown summary output path.")
    parser.add_argument("--max-plies", type=int, default=40, help="Stop each job at this total ply count.")
    parser.add_argument("--timeout-ms", type=int, default=3000, help="Engine time per move.")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hash-mb", type=int, default=128)
    parser.add_argument("--candidate-range", default="square3_line4")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of jobs to run.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    jobs = load_jobs_from_args(args)
    if args.limit is not None:
        jobs = jobs[: max(0, args.limit)]
    if not jobs:
        raise SystemExit("No selfplay jobs. Use --jobs, --from-book, or --source.")

    engine_path = Path(args.engine) if args.engine else discover_engine_path(".")
    if engine_path is None:
        raise SystemExit("No engine executable found. Use --engine PATH.")

    settings = EngineSettings(
        thread_num=args.threads,
        hash_mb=args.hash_mb,
        candidate_range=args.candidate_range,
    )
    apply_engine_settings_to_config_file(engine_path, settings)

    engine = PersistentGomocupEngine(str(engine_path), settings=settings, timeout_ms=args.timeout_ms)
    try:
        results = [run_selfplay_job(job, engine, settings) for job in jobs]
    finally:
        engine.close()

    write_selfplay_results(args.output, results)
    write_selfplay_report(args.report, results)
    print(f"Wrote {len(results)} results to {args.output}")
    print(f"Wrote summary to {args.report}")
    return 0


def load_jobs_from_args(args) -> list[SelfPlayJob]:
    jobs: list[SelfPlayJob] = []
    if args.jobs:
        jobs.extend(load_selfplay_jobs(args.jobs))
    if args.from_book:
        jobs.extend(
            jobs_from_book_entries(
                _load_book_entries_for_jobs(args.from_book),
                max_plies=args.max_plies,
                timeout_ms=args.timeout_ms,
            )
        )
    if args.from_candidates:
        verdicts = set(args.candidate_verdict) if args.candidate_verdict else None
        jobs.extend(
            jobs_from_opening_candidates(
                load_opening_candidates(args.from_candidates),
                max_plies=args.max_plies,
                timeout_ms=args.timeout_ms,
                verdicts=verdicts,
            )
        )
    if args.source:
        jobs.append(
            SelfPlayJob(
                id="source-1",
                source="manual",
                prefix=args.source,
                max_plies=args.max_plies,
                timeout_ms=args.timeout_ms,
            )
        )
    return jobs


def _load_book_entries_for_jobs(path: str | Path):
    source = Path(path)
    if _looks_like_counter_book(source):
        return load_counter_book_entries(source)
    return load_book_entries(source)


def _looks_like_counter_book(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            return "prefix" in row and "reply" in row
    return False


if __name__ == "__main__":
    raise SystemExit(main())
