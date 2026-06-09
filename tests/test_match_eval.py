import json

from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.match_eval import (
    MatchEvalJob,
    format_match_eval_report,
    run_match_eval_job,
    summarize_match_eval_results,
    write_match_eval_results,
)
from wuziqi_detector.opening_book import AntiBookEntry, BookEntry, code_to_move


def test_run_match_eval_job_records_white_book_hit_without_engine_call():
    class FailingEngine:
        def analyze(self, *args, **kwargs):
            raise AssertionError("engine should not be called for a white book hit")

    result = run_match_eval_job(
        MatchEvalJob(id="book-hit", source="fixture", prefix="h8", max_plies=2, timeout_ms=1000),
        FailingEngine(),
        book_entries=[BookEntry("h8", "i9", WHITE, 200, "white_offbeat:fixture", True)],
        anti_entries=[],
        settings=EngineSettings(),
    )

    assert result.initial_prefix == "h8"
    assert result.final_sequence == "h8i9"
    assert result.stop_reason == "max_plies"
    assert [(step.color, step.move, step.source, step.reason) for step in result.steps] == [
        (WHITE, "i9", "opening_book:white_offbeat:fixture", "book_hit")
    ]


def test_run_match_eval_job_records_black_engine_move():
    class FakeEngine:
        def __init__(self):
            self.calls = []

        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            self.calls.append((own_color, list(move_history or []), timeout_ms))
            return EngineAnalysis(
                move=code_to_move("h8"),
                lines=[EngineLine(depth="9", eval_text="37", pv=[code_to_move("h8")])],
                candidates=[code_to_move("h8")],
            )

    engine = FakeEngine()
    result = run_match_eval_job(
        MatchEvalJob(id="black", source="fixture", prefix="", max_plies=1, timeout_ms=1200),
        engine,
        book_entries=[],
        anti_entries=[],
        settings=EngineSettings(thread_num=2),
    )

    assert [call[0] for call in engine.calls] == [BLACK]
    assert result.final_sequence == "h8"
    assert result.steps[0].source == "rapfi"
    assert result.steps[0].reason == "black_engine"
    assert result.steps[0].eval_text == "37"


def test_run_match_eval_job_records_anti_book_blocked_white_engine_move():
    class PoisonEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            assert own_color == WHITE
            return EngineAnalysis(
                move=code_to_move("g9"),
                lines=[EngineLine(depth="8", eval_text="-42", pv=[code_to_move("g9")])],
                candidates=[code_to_move("g9")],
            )

    result = run_match_eval_job(
        MatchEvalJob(id="anti", source="fixture", prefix="h8", max_plies=2, timeout_ms=1000),
        PoisonEngine(),
        book_entries=[],
        anti_entries=[
            AntiBookEntry(
                prefix="h8",
                bad_move="g9",
                reason="known_loss",
                black_eval="+M13",
                source="fixture",
            )
        ],
        settings=EngineSettings(),
    )

    assert result.steps[0].move != "g9"
    assert result.steps[0].source == "fallback"
    assert result.steps[0].reason == "anti_book_blocked_engine"


def test_run_match_eval_job_records_white_engine_fallback_eval():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            assert own_color == WHITE
            return EngineAnalysis(
                move=code_to_move("g9"),
                lines=[EngineLine(depth="8", eval_text="-42", pv=[code_to_move("g9"), code_to_move("i9")])],
                candidates=[code_to_move("g9")],
            )

    result = run_match_eval_job(
        MatchEvalJob(id="white-engine", source="fixture", prefix="h8", max_plies=2, timeout_ms=1000),
        FakeEngine(),
        book_entries=[],
        anti_entries=[],
        settings=EngineSettings(),
    )

    assert result.steps[0].source == "rapfi"
    assert result.steps[0].reason == "engine_fallback"
    assert result.steps[0].eval_text == "-42"
    assert result.steps[0].depth == "8"
    assert result.steps[0].pv == ["g9", "i9"]


def test_write_match_eval_results_outputs_source_and_reason_jsonl(tmp_path):
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return EngineAnalysis(
                move=code_to_move("h8"),
                lines=[EngineLine(depth="9", eval_text="37", pv=[code_to_move("h8")])],
                candidates=[code_to_move("h8")],
            )

    result = run_match_eval_job(
        MatchEvalJob(id="black", source="fixture", prefix="", max_plies=1, timeout_ms=1200),
        FakeEngine(),
        book_entries=[],
        anti_entries=[],
        settings=EngineSettings(),
    )
    output = tmp_path / "match_eval.jsonl"

    write_match_eval_results(output, [result])

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["job_id"] == "black"
    assert rows[0]["steps"][0]["source"] == "rapfi"
    assert rows[0]["steps"][0]["reason"] == "black_engine"


def test_format_match_eval_report_summarizes_sources_and_results():
    class BookEngine:
        def analyze(self, *args, **kwargs):
            raise AssertionError("engine should not be called")

    book_result = run_match_eval_job(
        MatchEvalJob(id="book-hit", source="fixture", prefix="h8", max_plies=2, timeout_ms=1000),
        BookEngine(),
        book_entries=[BookEntry("h8", "i9", WHITE, 200, "white_offbeat:fixture", True)],
        anti_entries=[],
        settings=EngineSettings(),
    )
    summary = summarize_match_eval_results([book_result])
    report = format_match_eval_report([book_result])

    assert summary["total_games"] == 1
    assert summary["book_hits"] == 1
    assert summary["white_offbeat_hits"] == 1
    assert summary["source_counts"]["opening_book:white_offbeat:fixture"] == 1
    assert "# Match Eval Summary" in report
    assert "Book hits: 1" in report
    assert "white_offbeat_hits" in report


def test_cli_arg_parser_accepts_twenty_game_eval_options():
    from match_eval import build_arg_parser

    args = build_arg_parser().parse_args(
        [
            "--games",
            "20",
            "--from-candidates",
            "data/books/opening_26_candidates.jsonl",
            "--candidate-verdict",
            "balanced",
            "--candidate-verdict",
            "black_advantage",
            "--output",
            "data/selfplay/match_eval_20.jsonl",
            "--report",
            "data/reports/match_eval_20.md",
        ]
    )

    assert args.games == 20
    assert args.from_candidates == "data/books/opening_26_candidates.jsonl"
    assert args.candidate_verdict == ["balanced", "black_advantage"]
    assert args.output == "data/selfplay/match_eval_20.jsonl"
    assert args.report == "data/reports/match_eval_20.md"
