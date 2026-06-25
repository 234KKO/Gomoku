import json
from datetime import datetime, timezone

from wuziqi_detector.failure_games import (
    FailureGameRecord,
    append_failure_record,
    board_at_ply,
    create_failure_record,
    history_from_sequence,
    import_failure_sequence,
    load_failure_records,
)
from wuziqi_detector.game_logic import BLACK, EMPTY, WHITE


def test_history_from_sequence_assigns_colors_by_turn():
    assert history_from_sequence("j9g9h7") == [
        (6, 9, BLACK),
        (6, 6, WHITE),
        (8, 7, BLACK),
    ]


def test_board_at_ply_rebuilds_partial_position():
    history = history_from_sequence("j9g9h7")

    board = board_at_ply(history, 2)

    assert board.shape == (15, 15)
    assert int(board[6, 9]) == BLACK
    assert int(board[6, 6]) == WHITE
    assert int(board[8, 7]) == EMPTY


def test_create_failure_record_uses_compact_sequence_and_metadata():
    clock = lambda: datetime(2026, 6, 24, 20, 31, 2, tzinfo=timezone.utc)

    record = create_failure_record(
        [(6, 9, BLACK), (6, 6, WHITE)],
        reason="forced_loss",
        own_color=WHITE,
        eval_text="-M5",
        source="auto",
        now=clock,
    )

    assert record.sequence == "j9g9"
    assert record.id == "20260624-203102-0002"
    assert record.move_count == 2
    assert record.reason == "forced_loss"
    assert record.own_color == WHITE
    assert record.eval == "-M5"
    assert record.source == "auto"


def test_append_and_load_failure_records_jsonl(tmp_path):
    path = tmp_path / "failure_games.jsonl"
    record = FailureGameRecord(
        id="r1",
        sequence="j9g9",
        reason="manual",
        own_color=WHITE,
        move_count=2,
        eval="",
        created_at="2026-06-24T20:31:02+00:00",
        source="manual",
    )

    appended = append_failure_record(path, record)
    records = load_failure_records(path)

    assert appended is True
    assert records == [record]


def test_append_failure_record_skips_duplicate_sequence(tmp_path):
    path = tmp_path / "failure_games.jsonl"
    record = FailureGameRecord(
        id="r1",
        sequence="j9g9",
        reason="manual",
        own_color=WHITE,
        move_count=2,
        eval="",
        created_at="2026-06-24T20:31:02+00:00",
        source="manual",
    )

    assert append_failure_record(path, record) is True
    assert append_failure_record(path, record) is False

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["sequence"] == "j9g9"


def test_load_failure_records_skips_invalid_json_and_invalid_sequence(tmp_path):
    path = tmp_path / "failure_games.jsonl"
    path.write_text(
        "\n".join(
            [
                "{bad json",
                json.dumps(
                    {
                        "id": "bad-sequence",
                        "sequence": "bad",
                        "reason": "manual",
                        "own_color": WHITE,
                        "move_count": 1,
                        "eval": "",
                        "created_at": "2026-06-24T20:31:02+00:00",
                        "source": "manual",
                    }
                ),
                json.dumps(
                    {
                        "id": "ok",
                        "sequence": "j9",
                        "reason": "manual",
                        "own_color": BLACK,
                        "move_count": 1,
                        "eval": "",
                        "created_at": "2026-06-24T20:31:02+00:00",
                        "source": "manual",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    records = load_failure_records(path)

    assert records == [
        FailureGameRecord(
            id="ok",
            sequence="j9",
            reason="manual",
            own_color=BLACK,
            move_count=1,
            eval="",
            created_at="2026-06-24T20:31:02+00:00",
            source="manual",
        )
    ]


def test_import_failure_sequence_saves_normalized_record(tmp_path):
    path = tmp_path / "failure_games.jsonl"
    clock = lambda: datetime(2026, 6, 25, 9, 10, 11, tzinfo=timezone.utc)

    record, appended = import_failure_sequence(
        path,
        "J9G9H7",
        own_color=WHITE,
        now=clock,
    )

    assert appended is True
    assert record.sequence == "j9g9h7"
    assert record.reason == "imported"
    assert record.source == "import"
    assert record.move_count == 3
    assert record.id == "20260625-091011-0003"
    assert load_failure_records(path) == [record]


def test_import_failure_sequence_skips_duplicate(tmp_path):
    path = tmp_path / "failure_games.jsonl"

    first, first_appended = import_failure_sequence(path, "j9g9", own_color=WHITE)
    second, second_appended = import_failure_sequence(path, "j9g9", own_color=WHITE)

    assert first.sequence == second.sequence
    assert first_appended is True
    assert second_appended is False
    assert len(load_failure_records(path)) == 1


def test_import_failure_sequence_rejects_empty_sequence(tmp_path):
    path = tmp_path / "failure_games.jsonl"

    try:
        import_failure_sequence(path, "   ", own_color=WHITE)
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty sequence should be rejected")
