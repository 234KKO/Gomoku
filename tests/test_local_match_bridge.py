import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.local_match_bridge import (
    LocalBridgeDecision,
    decide_white_move,
    handle_white_move_payload,
    handle_match_event_payload,
    load_default_book_entries,
    sequence_to_history,
)
from wuziqi_detector.opening_book import AntiBookEntry, BookEntry, code_to_move


def test_sequence_to_history_converts_gomocalc_sequence_to_stones():
    history = sequence_to_history("h8i9j10")

    assert history == [
        (7, 7, BLACK),
        (6, 8, WHITE),
        (5, 9, BLACK),
    ]


def test_decide_white_move_uses_verified_book_reply_before_engine():
    class FailingEngine:
        def analyze(self, *args, **kwargs):
            raise AssertionError("engine should not be called on a book hit")

    result = decide_white_move(
        "h8",
        engine=FailingEngine(),
        book_entries=[
            BookEntry("h8", "i9", WHITE, 100, "fixture", True),
        ],
        anti_entries=[],
    )

    assert result == LocalBridgeDecision(
        move="i9",
        source="opening_book:fixture",
        reason="book_hit",
        sequence="h8",
    )


def test_decide_white_move_rejects_anti_book_move_and_uses_fallback_engine():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            assert own_color == WHITE
            assert board[7, 7] == BLACK
            return type(
                "Analysis",
                (),
                {
                    "move": code_to_move("g9"),
                    "lines": [],
                    "candidates": [],
                    "raw_output": "",
                },
            )()

    result = decide_white_move(
        "h8",
        engine=FakeEngine(),
        book_entries=[
            BookEntry("h8", "i9", WHITE, 100, "poisoned", True),
        ],
        anti_entries=[
            type(
                "Anti",
                (),
                {
                    "prefix": "h8",
                    "bad_move": "i9",
                    "reason": "test_poison",
                    "black_eval": "+M13",
                    "source": "fixture",
                },
            )()
        ],
    )

    assert result.move == "g9"
    assert result.source == "rapfi"
    assert result.reason == "engine_fallback"


def test_decide_white_move_rejects_anti_book_engine_fallback_move():
    class PoisonEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return type(
                "Analysis",
                (),
                {
                    "move": code_to_move("g9"),
                    "lines": [],
                    "candidates": [],
                    "raw_output": "",
                },
            )()

    result = decide_white_move(
        "h8",
        engine=PoisonEngine(),
        book_entries=[],
        anti_entries=[
            type(
                "Anti",
                (),
                {
                    "prefix": "h8",
                    "bad_move": "g9",
                    "reason": "known_loss",
                    "black_eval": "-M44",
                    "source": "fixture",
                },
            )()
        ],
    )

    assert result.move != "g9"
    assert result.source == "fallback"
    assert result.reason == "anti_book_blocked_engine"


def test_decide_white_move_rejects_symmetric_anti_book_engine_fallback_move():
    class PoisonEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            return type(
                "Analysis",
                (),
                {
                    "move": code_to_move("h10"),
                    "lines": [],
                    "candidates": [],
                    "raw_output": "",
                },
            )()

    result = decide_white_move(
        "h8i9i10",
        engine=PoisonEngine(),
        book_entries=[],
        anti_entries=[
            AntiBookEntry(
                prefix="h8g9g10",
                bad_move="h10",
                reason="known_loss",
                black_eval="-M44",
                source="fixture",
            )
        ],
    )

    assert result.move != "h10"
    assert result.source == "fallback"
    assert result.reason == "anti_book_blocked_engine"


def test_handle_white_move_payload_returns_json_ready_dict():
    result = handle_white_move_payload(
        {"sequence": "h8", "color": "white"},
        decide=lambda sequence: LocalBridgeDecision(
            move="i9",
            source="fixture",
            reason="book_hit",
            sequence=sequence,
        ),
    )

    assert result == {
        "ok": True,
        "move": "i9",
        "source": "fixture",
        "reason": "book_hit",
        "sequence": "h8",
    }


def test_handle_white_move_payload_rejects_black_turn():
    result = handle_white_move_payload(
        {"sequence": "h8i9", "color": "white"},
        decide=lambda sequence: None,
    )

    assert result["ok"] is False
    assert result["error"] == "not_white_turn"


def test_handle_match_event_payload_records_and_mines_after_white_move(tmp_path):
    calls = []

    result = handle_match_event_payload(
        {"sequence": "h8g9"},
        log_path=tmp_path / "positions.jsonl",
        mine=lambda sequence: calls.append(sequence) or {"accepted": True, "reason": "accepted"},
    )

    assert result == {
        "ok": True,
        "sequence": "h8g9",
        "move_count": 2,
        "mining": {"accepted": True, "reason": "accepted"},
    }
    assert calls == ["h8g9"]


def test_handle_match_event_payload_does_not_mine_after_black_move(tmp_path):
    calls = []

    result = handle_match_event_payload(
        {"sequence": "h8"},
        log_path=tmp_path / "positions.jsonl",
        mine=lambda sequence: calls.append(sequence),
    )

    assert result["ok"] is True
    assert result["move_count"] == 1
    assert result["mining"] is None
    assert calls == []


def test_load_default_book_entries_includes_white_offbeat_book(tmp_path):
    book_dir = tmp_path / "data" / "books"
    book_dir.mkdir(parents=True)
    for name in [
        "main_book.jsonl",
        "counter_book.jsonl",
        "white_surprise_book_pending.jsonl",
        "white_surprise_book_mined_pending.jsonl",
        "anti_book.jsonl",
    ]:
        (book_dir / name).write_text("", encoding="utf-8")
    (book_dir / "white_offbeat_book.jsonl").write_text(
        '{"prefix":"h8","reply":"j9","color":"white","weight":180,"source":"white_offbeat:test","verified":true}\n',
        encoding="utf-8",
    )

    entries, anti_entries = load_default_book_entries(tmp_path)

    assert anti_entries == []
    assert [(entry.sequence, entry.next, entry.source) for entry in entries] == [
        ("h8", "j9", "white_offbeat:test")
    ]


def test_module_cli_help_invokes_arg_parser():
    result = subprocess.run(
        [sys.executable, "-m", "wuziqi_detector.local_match_bridge", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Serve local white-move decisions for Gomocalc" in result.stdout
    assert "--port" in result.stdout
