import json

from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.local_match_mining import (
    LocalMatchMiningConfig,
    handle_match_event_payload,
    mine_white_reply,
)
from wuziqi_detector.opening_book import code_to_move


def _analysis(move, eval_text="0"):
    return EngineAnalysis(
        move=move,
        lines=[EngineLine(depth="10", eval_text=eval_text, pv=[move])] if move is not None else [],
        candidates=[move] if move is not None else [],
    )


def test_handle_match_event_payload_records_position_jsonl(tmp_path):
    log_path = tmp_path / "positions.jsonl"

    result = handle_match_event_payload(
        {"sequence": "h8g9", "source": "gomocalc_local"},
        log_path=log_path,
    )

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert result == {"ok": True, "sequence": "h8g9", "move_count": 2}
    assert rows == [
        {
            "event": "position",
            "source": "gomocalc_local",
            "sequence": "h8g9",
            "move_count": 2,
            "last_move": "g9",
            "last_color": "white",
        }
    ]


def test_handle_match_event_payload_records_terminal_metadata(tmp_path):
    log_path = tmp_path / "positions.jsonl"

    result = handle_match_event_payload(
        {
            "sequence": "h8g9f9g8g7",
            "source": "gomocalc_local",
            "result": "loss",
            "winner": "black",
            "batchIndex": 3,
            "batchTarget": 20,
        },
        log_path=log_path,
    )

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert result == {"ok": True, "sequence": "h8g9f9g8g7", "move_count": 5}
    assert rows[0]["result"] == "loss"
    assert rows[0]["winner"] == "black"
    assert rows[0]["batch_index"] == 3
    assert rows[0]["batch_target"] == 20


def test_handle_match_event_payload_keeps_repeated_terminal_sequence_across_batch_games(tmp_path):
    log_path = tmp_path / "positions.jsonl"
    payload = {
        "sequence": "h8h9g9g8f7",
        "source": "gomocalc_local",
        "result": "loss",
        "winner": "black",
        "batchTarget": 20,
    }

    handle_match_event_payload({**payload, "batchIndex": 7}, log_path=log_path)
    handle_match_event_payload({**payload, "batchIndex": 19}, log_path=log_path)
    handle_match_event_payload({**payload, "batchIndex": 19}, log_path=log_path)

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [row["batch_index"] for row in rows] == [7, 19]
    assert [row["sequence"] for row in rows] == [payload["sequence"], payload["sequence"]]


def test_mine_white_reply_appends_low_popularity_safe_pending_and_confirm_job(tmp_path):
    reply = code_to_move("g9")
    black_reply = code_to_move("h9")

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE and board[reply] == 0:
                return EngineAnalysis(
                    move=reply,
                    lines=[EngineLine(depth="10", eval_text="-100", pv=[reply])],
                    candidates=[reply, code_to_move("i9")],
                )
            if own_color == BLACK:
                return _analysis(black_reply, "15")
            return _analysis(code_to_move("i9"), "-110")

    pending = tmp_path / "white_surprise_book_mined_pending.jsonl"
    jobs = tmp_path / "jobs_white_surprise_mined_confirm.jsonl"

    result = mine_white_reply(
        "h8g9",
        engine=FakeEngine(),
        settings=EngineSettings(),
        games=[],
        config=LocalMatchMiningConfig(
            pending_path=pending,
            confirm_jobs_path=jobs,
            black_timeout_ms=7000,
            risk_timeout_ms=7000,
        ),
    )

    pending_rows = [json.loads(line) for line in pending.read_text(encoding="utf-8").splitlines()]
    job_rows = [json.loads(line) for line in jobs.read_text(encoding="utf-8").splitlines()]
    assert result.accepted is True
    assert result.reason == "accepted"
    assert result.pending_written is True
    assert pending_rows[0]["prefix"] == "h8"
    assert pending_rows[0]["reply"] == "g9"
    assert pending_rows[0]["category"] == "safe"
    assert pending_rows[0]["popularity_count"] == 0
    assert pending_rows[0]["risk"] == "safe"
    assert pending_rows[0]["source"] == "white_surprise:local_gomocalc:gomocalc_local"
    assert job_rows == [
        {
            "id": "confirm-white-surprise-h8-g9",
            "source": f"white_surprise:gomocalc_local:score_{pending_rows[0]['final_score']}_gap_10",
            "prefix": "h8g9",
            "max_plies": 36,
            "timeout_ms": 3000,
        }
    ]

    duplicate = mine_white_reply(
        "h8g9",
        engine=FakeEngine(),
        settings=EngineSettings(),
        games=[],
        config=LocalMatchMiningConfig(
            pending_path=pending,
            confirm_jobs_path=jobs,
            black_timeout_ms=7000,
            risk_timeout_ms=7000,
        ),
    )

    assert duplicate.accepted is True
    assert duplicate.pending_written is False
    assert len(pending.read_text(encoding="utf-8").splitlines()) == 1
    assert len(jobs.read_text(encoding="utf-8").splitlines()) == 1


def test_mine_white_reply_skips_poison_candidate(tmp_path):
    reply = code_to_move("g9")

    class PoisonEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE and board[reply] == 0:
                return _analysis(reply, "-100")
            return _analysis(code_to_move("h9"), "+M7")

    pending = tmp_path / "white_surprise_book_mined_pending.jsonl"
    jobs = tmp_path / "jobs_white_surprise_mined_confirm.jsonl"

    result = mine_white_reply(
        "h8g9",
        engine=PoisonEngine(),
        settings=EngineSettings(),
        games=[],
        config=LocalMatchMiningConfig(pending_path=pending, confirm_jobs_path=jobs),
    )

    assert result.accepted is False
    assert result.reason == "poison"
    assert not pending.exists()
    assert not jobs.exists()


def test_mine_white_reply_skips_candidate_already_rejected_by_confirmation(tmp_path):
    class FailingEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            raise AssertionError("rejected candidate should be skipped before engine analysis")

    pending = tmp_path / "white_surprise_book_mined_pending.jsonl"
    jobs = tmp_path / "jobs_white_surprise_mined_confirm.jsonl"
    rejected = tmp_path / "white_surprise_book_mined_rejected.jsonl"
    rejected.write_text(
        '{"prefix":"h8","reply":"g9","color":"white","reason":"confirm_white_forced_loss"}\n',
        encoding="utf-8",
    )

    result = mine_white_reply(
        "h8g9",
        engine=FailingEngine(),
        settings=EngineSettings(),
        games=[],
        config=LocalMatchMiningConfig(
            pending_path=pending,
            confirm_jobs_path=jobs,
            rejected_path=rejected,
        ),
    )

    assert result.accepted is False
    assert result.reason == "rejected"
    assert not pending.exists()
    assert not jobs.exists()


def test_mine_white_reply_skips_immediate_black_win_without_engine_eval(tmp_path):
    class FailingEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            raise AssertionError("immediate black win should be rejected before engine analysis")

    pending = tmp_path / "white_surprise_book_mined_pending.jsonl"
    jobs = tmp_path / "jobs_white_surprise_mined_confirm.jsonl"

    result = mine_white_reply(
        "d8i9e8i10f8i11g8j9",
        engine=FailingEngine(),
        settings=EngineSettings(),
        games=[],
        config=LocalMatchMiningConfig(pending_path=pending, confirm_jobs_path=jobs),
    )

    assert result.accepted is False
    assert result.reason == "poison"
    assert not pending.exists()
    assert not jobs.exists()
