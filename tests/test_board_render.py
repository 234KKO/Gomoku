import numpy as np

from wuziqi_detector.board_render import compose_detection_with_trusted_board, render_trusted_board
from wuziqi_detector.game_logic import BLACK, WHITE


def test_render_trusted_board_draws_board_and_stones():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    board[6, 8] = WHITE

    image = render_trusted_board(board, size=360)

    assert image.shape == (360, 360, 3)
    assert image.dtype == np.uint8
    assert np.unique(image.reshape(-1, 3), axis=0).shape[0] > 3


def test_render_trusted_board_uses_warm_board_color_in_bgr():
    board = np.zeros((15, 15), dtype=np.uint8)

    image = render_trusted_board(board, size=360)
    background = image[10, 10]

    assert int(background[2]) > int(background[0])


def test_render_trusted_board_marks_observation_differences():
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK
    observation = board.copy()
    observation[0, 0] = WHITE

    clean = render_trusted_board(board, size=360)
    marked = render_trusted_board(board, observation=observation, size=360)

    assert not np.array_equal(clean, marked)


def test_compose_detection_with_trusted_board_appends_panel_on_right():
    detection = np.zeros((240, 320, 3), dtype=np.uint8)
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    composed = compose_detection_with_trusted_board(detection, board)

    assert composed.shape[0] == 240
    assert composed.shape[1] > 320
    assert composed.shape[2] == 3
