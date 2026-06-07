import json

from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.opening_book import BookEntry
from wuziqi_detector.selfplay import (
    SelfPlayJob,
    format_selfplay_report,
    jobs_from_opening_candidates,
    jobs_from_book_entries,
    load_selfplay_jobs,
    run_selfplay_job,
    write_selfplay_results,
)


def test_load_selfplay_jobs_reads_jsonl_prefixes(tmp_path):
    jobs_path = tmp_path / "jobs.jsonl"
    jobs_path.write_text(
        json.dumps(
            {
                "id": "job-1",
                "source": "manual",
                "prefix": "h8g9",
                "max_plies": 12,
                "timeout_ms": 3000,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    jobs = load_selfplay_jobs(jobs_path)

    assert jobs == [
        SelfPlayJob(
            id="job-1",
            source="manual",
            prefix="h8g9",
            max_plies=12,
            timeout_ms=3000,
        )
    ]


def test_write_selfplay_results_outputs_jsonl(tmp_path):
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(
                move=(6, 6),
                lines=[EngineLine(depth="10", eval_text="42", pv=[(6, 6)])],
                candidates=[(6, 6)],
            )

    result = run_selfplay_job(
        SelfPlayJob(id="job-1", source="manual", prefix="h8", max_plies=2, timeout_ms=1000),
        FakeEngine(),
        EngineSettings(),
    )
    output = tmp_path / "results.jsonl"

    write_selfplay_results(output, [result])

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["job_id"] == "job-1"
    assert rows[0]["source"] == "manual"
    assert rows[0]["initial_prefix"] == "h8"
    assert rows[0]["final_sequence"].startswith("h8")
    assert rows[0]["stop_reason"] in {"invalid_move", "max_plies"}


def test_run_selfplay_job_alternates_colors_until_ply_cap():
    class FakeEngine:
        def __init__(self):
            self.calls = []
            self.moves = [(6, 6), (6, 7)]

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append((own_color, list(move_history or []), timeout_ms, time_left_ms))
            move = self.moves[len(self.calls) - 1]
            return EngineAnalysis(
                move=move,
                lines=[EngineLine(depth="12", eval_text=str(100 - len(self.calls)), pv=[move])],
                candidates=[move],
            )

    engine = FakeEngine()
    result = run_selfplay_job(
        SelfPlayJob(id="job-1", source="manual", prefix="h8", max_plies=3, timeout_ms=2000),
        engine,
        EngineSettings(thread_num=2, hash_mb=64),
    )

    assert [call[0] for call in engine.calls] == [WHITE, BLACK]
    assert result.stop_reason == "max_plies"
    assert result.final_sequence == "h8g9h9"
    assert [step.move for step in result.steps] == ["g9", "h9"]
    assert all(call[2] == 2000 for call in engine.calls)


def test_run_selfplay_job_stops_on_forced_mate_eval():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(
                move=(6, 6),
                lines=[EngineLine(depth="20", eval_text="+M13", pv=[(6, 6)])],
                candidates=[(6, 6)],
            )

    result = run_selfplay_job(
        SelfPlayJob(id="mate", source="manual", prefix="h8", max_plies=20, timeout_ms=1000),
        FakeEngine(),
        EngineSettings(),
    )

    assert result.stop_reason == "forced_mate"
    assert result.steps[0].eval_text == "+M13"


def test_run_selfplay_job_stops_when_move_completes_five_before_next_analysis():
    class FakeEngine:
        def __init__(self):
            self.calls = 0

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls += 1
            if self.calls == 1:
                return EngineAnalysis(
                    move=(6, 4),
                    lines=[EngineLine(depth="20", eval_text="-612", pv=[(6, 4)])],
                    candidates=[(6, 4)],
                )
            return EngineAnalysis(
                move=(5, 10),
                lines=[EngineLine(depth="38", eval_text="+M31", pv=[(5, 10)])],
                candidates=[(5, 10)],
            )

    engine = FakeEngine()
    result = run_selfplay_job(
        SelfPlayJob(
            id="terminal",
            source="manual",
            prefix="h8h9g9g7f10e11h10f8i10g10i8i9j8k8j10l10j9j7j12j11i11k13h12k9i12g12i13i14g11j14",
            max_plies=66,
            timeout_ms=1000,
        ),
        engine,
        EngineSettings(),
    )

    assert engine.calls == 1
    assert result.stop_reason == "black_win"
    assert result.final_sequence.endswith("e9")
    assert [step.move for step in result.steps] == ["e9"]


def test_jobs_from_book_entries_start_after_verified_reply():
    jobs = jobs_from_book_entries(
        [
            BookEntry("h8", "g9", WHITE, 100, "main", True),
            BookEntry("h8g9", "g10", BLACK, 100, "black", True),
            BookEntry("h8g9", "h10", WHITE, 100, "draft", False),
        ],
        max_plies=40,
        timeout_ms=1500,
    )

    assert jobs == [
        SelfPlayJob(id="book-main-h8-g9", source="main", prefix="h8g9", max_plies=40, timeout_ms=1500)
    ]


def test_format_selfplay_report_summarizes_results():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(
                move=(6, 6),
                lines=[EngineLine(depth="20", eval_text="+M13", pv=[(6, 6)])],
                candidates=[(6, 6)],
            )

    result = run_selfplay_job(
        SelfPlayJob(id="mate", source="manual", prefix="h8", max_plies=20, timeout_ms=1000),
        FakeEngine(),
        EngineSettings(),
    )

    report = format_selfplay_report([result])

    assert "# Selfplay Summary" in report
    assert "mate" in report
    assert "forced_mate" in report
    assert "h8g9" in report


def test_build_arg_parser_accepts_jobs_and_output_paths():
    from selfplay import build_arg_parser

    args = build_arg_parser().parse_args(
        [
            "--jobs",
            "data/selfplay/jobs.jsonl",
            "--output",
            "data/selfplay/results.jsonl",
            "--report",
            "data/reports/selfplay_summary.md",
            "--max-plies",
            "30",
        ]
    )

    assert args.jobs == "data/selfplay/jobs.jsonl"
    assert args.output == "data/selfplay/results.jsonl"
    assert args.report == "data/reports/selfplay_summary.md"
    assert args.max_plies == 30


def test_load_jobs_from_book_accepts_counter_book_format(tmp_path):
    from selfplay import build_arg_parser, load_jobs_from_args

    counter_path = tmp_path / "counter_book.jsonl"
    counter_path.write_text(
        '{"prefix":"h8","reply":"i9","color":"white","source":"loss_review","verified":true}\n',
        encoding="utf-8",
    )
    args = build_arg_parser().parse_args(
        [
            "--from-book",
            str(counter_path),
            "--max-plies",
            "24",
            "--timeout-ms",
            "1200",
        ]
    )

    jobs = load_jobs_from_args(args)

    assert jobs == [
        SelfPlayJob(
            id="book-loss_review-h8-i9",
            source="loss_review",
            prefix="h8i9",
            max_plies=24,
            timeout_ms=1200,
        )
    ]


def test_jobs_from_opening_candidates_filters_by_verdict():
    from wuziqi_detector.opening_candidates import OpeningCandidate

    jobs = jobs_from_opening_candidates(
        [
            OpeningCandidate("寒星", "direct", "h10", "h9", "i10", "g8", "black_win", "user", False),
            OpeningCandidate("长星", "indirect", "j10", "i9", "h9", "j8", "balanced", "user", False),
        ],
        max_plies=24,
        timeout_ms=1200,
        verdicts={"balanced"},
    )

    assert jobs == [
        SelfPlayJob(
            id="candidate-h8i9j10h9j8",
            source="user:balanced",
            prefix="h8i9j10h9j8",
            max_plies=24,
            timeout_ms=1200,
        )
    ]
    assert all(ord(char) < 128 for char in jobs[0].id)


def test_build_arg_parser_accepts_candidate_source_and_verdict_filter():
    from selfplay import build_arg_parser

    args = build_arg_parser().parse_args(
        [
            "--from-candidates",
            "data/books/opening_26_candidates.jsonl",
            "--candidate-verdict",
            "balanced",
            "--candidate-verdict",
            "black_loss",
        ]
    )

    assert args.from_candidates == "data/books/opening_26_candidates.jsonl"
    assert args.candidate_verdict == ["balanced", "black_loss"]
