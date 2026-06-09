import json
import subprocess
import sys

from wuziqi_detector.selfplay_triage import (
    Signal,
    classify_selfplay_row,
    format_triage_report,
    load_selfplay_rows,
    make_confirm_jobs,
    write_confirm_jobs,
    write_avoid_book_entries,
)


def _row(prefix, color, eval_text, stop_reason="forced_mate", steps=None):
    step_rows = steps if steps is not None else [{"ply": 6, "color": color, "move": "g8", "eval": eval_text}]
    return {
        "job_id": f"job-{prefix}",
        "source": "test",
        "initial_prefix": prefix,
        "final_sequence": prefix + "".join(step["move"] for step in step_rows),
        "stop_reason": stop_reason,
        "steps": step_rows,
    }


def test_classify_selfplay_row_interprets_mate_from_side_to_move():
    assert classify_selfplay_row(_row("a", "white", "+M13")).signal == Signal.WHITE_FORCED_MATE
    assert classify_selfplay_row(_row("b", "black", "+M13")).signal == Signal.BLACK_FORCED_MATE
    assert classify_selfplay_row(_row("c", "white", "-M13")).signal == Signal.WHITE_FORCED_LOSS
    assert classify_selfplay_row(_row("d", "black", "-M13")).signal == Signal.BLACK_FORCED_LOSS


def test_classify_selfplay_row_uses_terminal_win_stop_reason_before_eval_text():
    black_win = classify_selfplay_row(_row("black-terminal", "black", "-612", stop_reason="black_win"))
    white_win = classify_selfplay_row(_row("white-terminal", "white", "-44", stop_reason="white_win"))

    assert black_win.signal == Signal.BLACK_FORCED_MATE
    assert black_win.last_eval == "win"
    assert white_win.signal == Signal.WHITE_FORCED_MATE
    assert white_win.last_eval == "win"


def test_classify_selfplay_row_normalizes_score_to_white_perspective():
    white_score = classify_selfplay_row(_row("a", "white", "-80", stop_reason="max_plies"))
    black_score = classify_selfplay_row(_row("b", "black", "80", stop_reason="max_plies"))

    assert white_score.signal == Signal.NO_FORCED_MATE_SEEN
    assert white_score.white_score == -80
    assert black_score.signal == Signal.NO_FORCED_MATE_SEEN
    assert black_score.white_score == -80


def test_format_triage_report_groups_good_bad_and_study_lines():
    rows = [
        _row("good-white", "white", "+M23"),
        _row("good-black-loss", "black", "-M31", stop_reason="forced_loss"),
        _row("bad-black", "black", "+M27"),
        _row("study", "white", "-59", stop_reason="max_plies"),
    ]

    report = format_triage_report(rows, input_label="input.jsonl", title="Sample")

    assert "# Sample Triage" in report
    assert "- White forced mate: 1" in report
    assert "- Black forced loss: 1" in report
    assert "| `good-white` | `g8` | white-to-move `+M23` |" in report
    assert "| `good-black-loss` | `g8` | black-to-move `-M31` |" in report
    assert "| `bad-black` | black-to-move `+M27` |" in report
    assert "| `study` | `-59` |" in report


def test_format_triage_report_includes_zero_core_signal_counts():
    report = format_triage_report(
        [_row("bad", "black", "+M27")],
        input_label="input.jsonl",
        title="Sample",
    )

    assert "- White forced mate: 0" in report
    assert "- Black forced loss: 0" in report
    assert "- White forced loss: 0" in report
    assert "- Black forced mate: 1" in report
    assert "- No forced mate seen: 0" in report


def test_make_confirm_jobs_uses_good_signals_and_closest_survivors():
    rows = [
        _row("good", "white", "+M23"),
        _row("study-close", "white", "-12", stop_reason="max_plies"),
        _row("study-far", "white", "-500", stop_reason="max_plies"),
        _row("bad", "black", "+M27"),
    ]

    jobs = make_confirm_jobs(
        rows,
        source_name="sample",
        max_plies=36,
        timeout_ms=3000,
        survivor_limit=1,
    )

    assert jobs == [
        {
            "id": "confirm-white-mate-good",
            "source": "triage:sample:white_forced_mate_+M23",
            "prefix": "good",
            "max_plies": 36,
            "timeout_ms": 3000,
        },
        {
            "id": "confirm-survivor-study-close",
            "source": "triage:sample:max_plies_eval_-12",
            "prefix": "study-close",
            "max_plies": 36,
            "timeout_ms": 3000,
        },
    ]


def test_load_rows_and_write_confirm_jobs_jsonl(tmp_path):
    input_path = tmp_path / "results.jsonl"
    jobs_path = tmp_path / "jobs.jsonl"
    input_path.write_text(
        "# comment\n" + json.dumps(_row("good", "white", "+M23")) + "\n",
        encoding="utf-8",
    )

    rows = load_selfplay_rows(input_path)
    jobs = make_confirm_jobs(rows, source_name="sample", max_plies=20, timeout_ms=7000)
    write_confirm_jobs(jobs_path, jobs)

    written = [json.loads(line) for line in jobs_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["initial_prefix"] == "good"
    assert written[0]["prefix"] == "good"
    assert written[0]["timeout_ms"] == 7000


def test_write_avoid_book_entries_appends_rejected_and_anti_book_rows_without_duplicates(tmp_path):
    rejected_path = tmp_path / "white_offbeat_book_rejected.jsonl"
    anti_path = tmp_path / "anti_book.jsonl"
    rows = [
        _row("h8i9j10h10g11h11", "black", "+M55"),
        _row("h8i9j10h10k7j8", "white", "-M60", stop_reason="forced_loss"),
        _row("h8i9g7g9f10i10", "black", "-M64", stop_reason="forced_loss"),
        _row("h8i9j10", "black", "+M31"),
    ]

    summary = write_avoid_book_entries(
        rows,
        rejected_path=rejected_path,
        anti_book_path=anti_path,
        source_name="white_offbeat_expand_confirm",
        verification_path="data/reports/white_offbeat_expand_confirm_triage.md",
    )
    duplicate_summary = write_avoid_book_entries(
        rows,
        rejected_path=rejected_path,
        anti_book_path=anti_path,
        source_name="white_offbeat_expand_confirm",
        verification_path="data/reports/white_offbeat_expand_confirm_triage.md",
    )

    rejected_rows = [json.loads(line) for line in rejected_path.read_text(encoding="utf-8").splitlines()]
    anti_rows = [json.loads(line) for line in anti_path.read_text(encoding="utf-8").splitlines()]
    assert summary.candidates == 2
    assert summary.rejected_written == 2
    assert summary.anti_book_written == 2
    assert summary.skipped_invalid == 1
    assert duplicate_summary.rejected_written == 0
    assert duplicate_summary.anti_book_written == 0
    assert rejected_rows == [
        {
            "prefix": "h8i9j10h10g11",
            "reply": "h11",
            "color": "white",
            "reason": "confirm_black_forced_mate",
            "signal": "black_to_move_+M55",
            "verification": "data/reports/white_offbeat_expand_confirm_triage.md",
            "source": "white_offbeat_expand_confirm",
        },
        {
            "prefix": "h8i9j10h10k7",
            "reply": "j8",
            "color": "white",
            "reason": "confirm_white_forced_loss",
            "signal": "white_to_move_-M60",
            "verification": "data/reports/white_offbeat_expand_confirm_triage.md",
            "source": "white_offbeat_expand_confirm",
        },
    ]
    assert anti_rows == [
        {
            "prefix": "h8i9j10h10g11",
            "bad_move": "h11",
            "reason": "triage_confirm_black_forced_mate",
            "black_eval": "+M55",
            "source": "white_offbeat_expand_confirm",
            "verification": "data/reports/white_offbeat_expand_confirm_triage.md",
        },
        {
            "prefix": "h8i9j10h10k7",
            "bad_move": "j8",
            "reason": "triage_confirm_white_forced_loss",
            "black_eval": "white-to-move -M60",
            "source": "white_offbeat_expand_confirm",
            "verification": "data/reports/white_offbeat_expand_confirm_triage.md",
        },
    ]


def test_triage_selfplay_cli_writes_avoid_rows_to_books(tmp_path):
    input_path = tmp_path / "results.jsonl"
    report_path = tmp_path / "triage.md"
    rejected_path = tmp_path / "white_offbeat_book_rejected.jsonl"
    anti_path = tmp_path / "anti_book.jsonl"
    input_path.write_text(
        json.dumps(_row("h8i9j10h10g11h11", "black", "+M55")) + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "triage_selfplay.py",
            "--input",
            str(input_path),
            "--report",
            str(report_path),
            "--title",
            "CLI Avoid",
            "--source-name",
            "cli_avoid",
            "--avoid-rejected-out",
            str(rejected_path),
            "--avoid-anti-book-out",
            str(anti_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    rejected_rows = [json.loads(line) for line in rejected_path.read_text(encoding="utf-8").splitlines()]
    anti_rows = [json.loads(line) for line in anti_path.read_text(encoding="utf-8").splitlines()]
    assert "rejected_written=1" in result.stdout
    assert "anti_book_written=1" in result.stdout
    assert rejected_rows[0]["prefix"] == "h8i9j10h10g11"
    assert rejected_rows[0]["reply"] == "h11"
    assert anti_rows[0]["prefix"] == "h8i9j10h10g11"
    assert anti_rows[0]["bad_move"] == "h11"
