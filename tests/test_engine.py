import threading
import time
from unittest.mock import patch

import numpy as np

from wuziqi_detector.engine import (
    ENGINE_THINK_TIMEOUT_MS,
    TOTAL_THINK_BUDGET_MS,
    EngineSettings,
    EngineAnalysis,
    EngineLine,
    GomocupEngine,
    PersistentGomocupEngine,
    _build_board_payload,
    apply_engine_settings_to_config_text,
    board_to_gomocup_lines,
    discover_engine_path,
    move_history_to_gomocup_lines,
    parse_analysis_lines,
    parse_engine_move,
)
from wuziqi_detector.game_logic import BLACK, WHITE


def test_board_to_gomocup_lines_maps_white_as_own_and_black_as_opponent_by_default():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 8] = BLACK
    board[7, 9] = WHITE

    lines = board_to_gomocup_lines(board)

    assert "8,7,2" in lines
    assert "9,7,1" in lines


def test_board_to_gomocup_lines_maps_black_as_own_when_requested():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 8] = BLACK
    board[7, 9] = WHITE

    lines = board_to_gomocup_lines(board, own_color=BLACK)

    assert "8,7,1" in lines
    assert "9,7,2" in lines


def test_move_history_to_gomocup_lines_preserves_play_order():
    history = [
        (8, 10, BLACK),
        (5, 11, WHITE),
        (3, 9, BLACK),
    ]

    lines = move_history_to_gomocup_lines(history, own_color=BLACK)

    assert lines == ["10,8,1", "11,5,2", "9,3,1"]


def test_build_board_payload_uses_move_history_when_available():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[3, 9] = BLACK
    board[5, 11] = WHITE
    board[8, 10] = BLACK
    history = [
        (8, 10, BLACK),
        (5, 11, WHITE),
        (3, 9, BLACK),
    ]

    payload = _build_board_payload(
        board,
        own_color=BLACK,
        timeout_ms=ENGINE_THINK_TIMEOUT_MS,
        settings=EngineSettings(),
        include_start=False,
        move_history=history,
    )

    assert payload.splitlines()[-4:] == ["10,8,1", "11,5,2", "9,3,1", "DONE"]


def test_parse_engine_move_reads_x_y_as_row_col():
    assert parse_engine_move("9,7") == (7, 9)
    assert parse_engine_move("MESSAGE thinking\n9,7\n") == (7, 9)


def test_parse_analysis_lines_reads_latest_eval_and_principal_variation():
    output = "\n".join(
        [
            "MESSAGE depth 13-10 ev +M11 n 11K n/ms 1027 tm 11 pv H10 E8 G10",
            "MESSAGE depth 20-8 ev 913 n 4417 n/ms 1104 tm 4 pv F8 E8 G7",
            "7,9",
        ]
    )

    analysis = parse_analysis_lines(output.splitlines())

    assert analysis.move == (9, 7)
    assert analysis.lines[0] == EngineLine(depth="20-8", eval_text="913", pv=[(7, 5), (7, 4), (6, 6)])
    assert analysis.lines[1] == EngineLine(depth="13-10", eval_text="+M11", pv=[(9, 7), (7, 4), (9, 6)])
    assert analysis.candidates == [(7, 5), (9, 7)]


def test_parse_analysis_lines_reads_real_rapfi_pipe_format():
    output = "\n".join(
        [
            "MESSAGE Depth 20-26 | Eval -436 | Time 1611ms | H7 G7 I10",
            "MESSAGE Depth 21-30 | Eval -380 | Time 2545ms | G9 I10 H10",
            "6,8",
        ]
    )

    analysis = parse_analysis_lines(output.splitlines())

    assert analysis.move == (8, 6)
    assert analysis.lines[0] == EngineLine(depth="21-30", eval_text="-380", pv=[(8, 6), (9, 8), (9, 7)])
    assert analysis.lines[1] == EngineLine(depth="20-26", eval_text="-436", pv=[(6, 7), (6, 6), (9, 8)])
    assert analysis.candidates == [(8, 6), (6, 7)]


def test_persistent_board_payload_does_not_send_extra_begin_after_done():
    payload = _build_board_payload(
        np.zeros((15, 15), dtype=np.uint8),
        own_color=WHITE,
        timeout_ms=ENGINE_THINK_TIMEOUT_MS,
        settings=EngineSettings(),
        include_start=False,
    )

    assert payload.splitlines()[-2:] == ["BOARD", "DONE"]
    assert "BEGIN" not in payload.splitlines()


def test_engine_defaults_to_12_second_search_inside_15_second_budget():
    engine = GomocupEngine("engine.exe")

    assert TOTAL_THINK_BUDGET_MS == 20000
    assert ENGINE_THINK_TIMEOUT_MS == 17000
    assert engine.timeout_ms == ENGINE_THINK_TIMEOUT_MS


def test_engine_uses_outer_timeout_long_enough_for_engine_budget(tmp_path):
    engine_path = tmp_path / "engine.exe"
    engine_path.write_text("", encoding="utf-8")
    engine = GomocupEngine(str(engine_path))

    with patch("wuziqi_detector.engine.subprocess.run") as run:
        run.return_value.stdout = "9,7\n"
        run.return_value.stderr = ""

        assert engine.recommend(np.zeros((15, 15), dtype=np.uint8)) == (7, 9)

    assert run.call_args.kwargs["timeout"] >= 14
    assert run.call_args.kwargs["timeout"] < 20


def test_engine_settings_update_rapfi_config_text():
    config = "\n".join(
        [
            'default_thread_num = 1',
            'default_candidate_range = "square3_line4"',
            "default_tt_size_kb = 32768",
        ]
    )
    settings = EngineSettings(thread_num=8, hash_mb=128, candidate_range="square3_line4")

    updated = apply_engine_settings_to_config_text(config, settings)

    assert "default_thread_num = 8" in updated
    assert 'default_candidate_range = "square3_line4"' in updated
    assert "default_tt_size_kb = 131072" in updated


def test_engine_recommend_sends_runtime_settings_to_gomocup(tmp_path):
    engine_path = tmp_path / "engine.exe"
    engine_path.write_text("", encoding="utf-8")
    settings = EngineSettings(thread_num=8, hash_mb=128, candidate_range="square3_line4")
    engine = GomocupEngine(str(engine_path), settings=settings)

    with patch("wuziqi_detector.engine.subprocess.run") as run:
        run.return_value.stdout = "9,7\n"
        run.return_value.stderr = ""

        engine.recommend(np.zeros((15, 15), dtype=np.uint8))

    payload = run.call_args.kwargs["input"]
    assert "INFO timeout_turn 17000" in payload
    assert "INFO thread_num 8" in payload
    assert "INFO max_memory 134217728" in payload
    assert "INFO hash_size 131072" in payload
    assert "INFO caution_factor 3" in payload
    assert "INFO strength 100" in payload


def test_engine_analyze_returns_structured_result_from_subprocess_output(tmp_path):
    engine_path = tmp_path / "engine.exe"
    engine_path.write_text("", encoding="utf-8")
    engine = GomocupEngine(str(engine_path))

    with patch("wuziqi_detector.engine.subprocess.run") as run:
        run.return_value.stdout = "MESSAGE depth 20-8 ev 913 n 1 tm 1 pv F8 E8 G7\n7,9\n"
        run.return_value.stderr = ""

        analysis = engine.analyze(np.zeros((15, 15), dtype=np.uint8))

    assert isinstance(analysis, EngineAnalysis)
    assert analysis.move == (9, 7)
    assert analysis.lines[0].pv[0] == (7, 5)


def test_persistent_engine_waits_through_empty_startup_poll_until_ok():
    engine = PersistentGomocupEngine("engine.exe")

    def delayed_ready():
        time.sleep(0.25)
        engine._lines.put("OK")

    thread = threading.Thread(target=delayed_ready)
    thread.start()

    engine._read_until_start_ready()

    thread.join(timeout=1)


def test_engine_raises_clear_error_when_path_missing():
    engine = GomocupEngine("missing-engine.exe")

    try:
        engine.recommend(np.zeros((15, 15), dtype=np.uint8))
    except FileNotFoundError as exc:
        assert "missing-engine.exe" in str(exc)
    else:
        raise AssertionError("expected missing engine path to fail")


def test_discover_engine_path_prefers_rapfi_windows_avx2(tmp_path):
    engine_dir = tmp_path / "Rapfi-engine"
    engine_dir.mkdir()
    sse = engine_dir / "pbrain-rapfi-windows-sse.exe"
    avx2 = engine_dir / "pbrain-rapfi-windows-avx2.exe"
    other = tmp_path / "other.exe"
    sse.write_text("", encoding="utf-8")
    avx2.write_text("", encoding="utf-8")
    other.write_text("", encoding="utf-8")

    assert discover_engine_path(tmp_path) == avx2


def test_discover_engine_path_falls_back_to_any_exe(tmp_path):
    engine = tmp_path / "engine.exe"
    engine.write_text("", encoding="utf-8")

    assert discover_engine_path(tmp_path) == engine
