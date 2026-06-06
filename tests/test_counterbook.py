import numpy as np

from wuziqi_detector.counterbook import (
    build_board,
    check_white_candidate,
    candidate_moves,
    format_opening_book_entry,
    latest_eval_text,
    load_renjunet_extra_candidates_provider,
    parse_gomocalc_moves,
    renjunet_extra_candidates_provider,
    scan_counterbook,
    select_counterbook_move,
)
from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.renjunet import RenjuNetGame


LOSING_URL = (
    "https://www.gomocalc.com/#/"
    "h8g9f9g8g7f6h10g11g10h11h6f11i11e11d11h9i10j10i7d5"
    "i5f7e6f8f4j8g5e3h4h5i4i8g4e4j4"
)


def test_parse_gomocalc_moves_uses_gomocalc_board_orientation():
    history = parse_gomocalc_moves(LOSING_URL)

    assert history[:6] == [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
        (8, 6, BLACK),
        (9, 5, WHITE),
    ]
    assert history[-1] == (11, 9, BLACK)
    assert len(history) == 35


def test_candidate_moves_prioritizes_engine_actual_and_nearby_empty_points():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[6, 6] = WHITE
    analysis = EngineAnalysis(move=(8, 8), lines=[], candidates=[(8, 8), (6, 6), (7, 8)])

    moves = candidate_moves(board, analysis=analysis, actual_move=(7, 6), max_candidates=6)

    assert moves[:3] == [(8, 8), (7, 8), (7, 6)]
    assert (6, 6) not in moves
    assert len(moves) == 6


def test_candidate_moves_includes_external_opening_candidates_before_actual_move():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[6, 6] = WHITE
    analysis = EngineAnalysis(move=(8, 8), lines=[], candidates=[])

    moves = candidate_moves(
        board,
        analysis=analysis,
        extra_candidates=[(7, 6), (6, 6), (8, 8)],
        actual_move=(7, 8),
        max_candidates=4,
    )

    assert moves[:3] == [(8, 8), (7, 6), (7, 8)]
    assert (6, 6) not in moves


def test_check_white_candidate_marks_black_forced_mate_as_poison():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            assert own_color == BLACK
            assert board[8, 8] == WHITE
            return EngineAnalysis(
                move=(9, 9),
                lines=[EngineLine(depth="18-1", eval_text="+M13", pv=[(9, 9)])],
                candidates=[(9, 9)],
            )

    history = [(7, 7, BLACK), (6, 6, WHITE), (6, 5, BLACK)]
    result = check_white_candidate(
        build_board(history),
        history,
        (8, 8),
        FakeEngine(),
        EngineSettings(),
        black_timeout_ms=7000,
    )

    assert result.move == (8, 8)
    assert result.safe is False
    assert result.forced_mate_distance == 13
    assert result.opponent_move == (9, 9)


def test_check_white_candidate_marks_immediate_black_win_as_poison_without_engine_eval():
    class FailingEngine:
        def analyze(self, *args, **kwargs):
            raise AssertionError("immediate black win should be detected before engine analysis")

    history = [
        (7, 3, BLACK),
        (8, 8, WHITE),
        (7, 4, BLACK),
        (8, 9, WHITE),
        (7, 5, BLACK),
        (8, 10, WHITE),
        (7, 6, BLACK),
    ]
    result = check_white_candidate(
        build_board(history),
        history,
        (9, 9),
        FailingEngine(),
        EngineSettings(),
        black_timeout_ms=7000,
    )

    assert result.move == (9, 9)
    assert result.safe is False
    assert result.forced_mate_distance == 1
    assert result.opponent_move in {(7, 2), (7, 7)}
    assert result.opponent_eval == "+M1"
    assert latest_eval_text(result.analysis) == "+M1"


def test_scan_counterbook_finds_safe_reply_with_fake_engine():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE:
                return EngineAnalysis(move=(8, 8), lines=[], candidates=[(8, 8), (7, 6)])
            if board[8, 8] == WHITE:
                return EngineAnalysis(
                    move=(9, 9),
                    lines=[EngineLine(depth="18-1", eval_text="+M13", pv=[(9, 9)])],
                    candidates=[(9, 9)],
                )
            return EngineAnalysis(
                move=(9, 9),
                lines=[EngineLine(depth="18-1", eval_text="42", pv=[(9, 9)])],
                candidates=[(9, 9)],
            )

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
    ]

    results = scan_counterbook(
        history,
        FakeEngine(),
        EngineSettings(),
        start_ply=4,
        end_ply=4,
        max_candidates=2,
    )

    assert len(results) == 1
    assert results[0].ply == 4
    assert select_counterbook_move(results[0]) == (7, 6)
    assert [check.safe for check in results[0].checks] == [False, True]


def test_scan_counterbook_checks_external_opening_candidates():
    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE:
                return EngineAnalysis(move=(8, 8), lines=[], candidates=[])
            if board[8, 8] == WHITE:
                return EngineAnalysis(
                    move=(9, 9),
                    lines=[EngineLine(depth="18-1", eval_text="+M9", pv=[(9, 9)])],
                    candidates=[(9, 9)],
                )
            return EngineAnalysis(
                move=(9, 9),
                lines=[EngineLine(depth="18-1", eval_text="42", pv=[(9, 9)])],
                candidates=[(9, 9)],
            )

    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (8, 8, WHITE),
    ]

    results = scan_counterbook(
        history,
        FakeEngine(),
        EngineSettings(),
        start_ply=4,
        end_ply=4,
        max_candidates=2,
        extra_candidates_provider=lambda prefix: [(7, 6)],
    )

    assert [check.move for check in results[0].checks] == [(8, 8), (7, 6)]
    assert select_counterbook_move(results[0]) == (7, 6)


def test_renjunet_extra_candidates_provider_returns_ranked_moves_only():
    prefix = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
    ]
    games = [
        RenjuNetGame("1", {}, "", [*prefix, (7, 6, WHITE)]),
        RenjuNetGame("2", {}, "", [*prefix, (7, 6, WHITE)]),
        RenjuNetGame("3", {}, "", [*prefix, (6, 8, WHITE)]),
    ]

    provider = renjunet_extra_candidates_provider(games, min_count=1, max_candidates=1)

    assert provider(prefix) == [(7, 6)]


def test_load_renjunet_extra_candidates_provider_reads_local_database(tmp_path):
    xml_path = tmp_path / "renjunet.xml"
    xml_path.write_text(
        """<database><games>
  <game id="1"><move>h8 g9 f9 g8</move></game>
  <game id="2"><move>h8 g9 f9 g8</move></game>
  <game id="3"><move>h8 g9 f9 i9</move></game>
</games></database>""",
        encoding="utf-8",
    )
    prefix = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
    ]

    provider = load_renjunet_extra_candidates_provider(
        xml_path,
        min_count=1,
        max_candidates=2,
    )

    assert provider(prefix) == [(7, 6), (6, 8)]


def test_format_opening_book_entry_outputs_python_snippet():
    prefix = [(7, 7, BLACK), (6, 6, WHITE), (6, 5, BLACK)]

    snippet = format_opening_book_entry(prefix, (7, 6))

    assert "(7, 7, BLACK)," in snippet
    assert "(6, 6, WHITE)," in snippet
    assert "): (7, 6)," in snippet
