import cv2
import numpy as np

from wuziqi_detector.detector import _select_regular_grid, detect_board


def make_synthetic_board(size=720, margin=70, grid=15):
    image = np.full((size, size, 3), (202, 176, 118), dtype=np.uint8)
    step = (size - margin * 2) // (grid - 1)
    end = margin + step * (grid - 1)

    for i in range(grid):
        pos = margin + i * step
        cv2.line(image, (margin, pos), (end, pos), (35, 32, 26), 2, cv2.LINE_AA)
        cv2.line(image, (pos, margin), (pos, end), (35, 32, 26), 2, cv2.LINE_AA)

    return image, margin, end


def test_detects_15_by_15_intersections_on_clean_board():
    image, margin, end = make_synthetic_board()

    result = detect_board(image)

    assert result.found is True
    assert len(result.horizontal_lines) == 15
    assert len(result.vertical_lines) == 15
    assert result.intersections.shape == (15, 15, 2)

    top_left = result.intersections[0, 0]
    bottom_right = result.intersections[-1, -1]
    assert np.linalg.norm(top_left - np.array([margin, margin])) < 5
    assert np.linalg.norm(bottom_right - np.array([end, end])) < 5


def test_detects_board_when_stones_cover_grid_lines():
    image, margin, end = make_synthetic_board()
    step = (end - margin) // 14
    stones = [
        (7, 7, (0, 0, 0)),
        (8, 7, (0, 0, 0)),
        (6, 7, (255, 255, 255)),
        (7, 8, (0, 0, 0)),
        (8, 8, (255, 255, 255)),
        (9, 8, (0, 0, 0)),
        (7, 6, (255, 255, 255)),
        (6, 8, (0, 0, 0)),
        (10, 9, (0, 0, 0)),
        (9, 10, (255, 255, 255)),
    ]
    for col, row, color in stones:
        center = (margin + col * step, margin + row * step)
        outline = (0, 0, 0)
        cv2.circle(image, center, 22, outline, -1, cv2.LINE_AA)
        cv2.circle(image, center, 20, color, -1, cv2.LINE_AA)

    result = detect_board(image)

    assert result.found is True
    assert len(result.horizontal_lines) == 15
    assert len(result.vertical_lines) == 15


def test_detects_black_and_white_stone_positions():
    image, margin, end = make_synthetic_board()
    step = (end - margin) // 14
    stones = [
        (7, 7, 1),
        (8, 7, 1),
        (6, 7, 2),
        (7, 8, 1),
        (8, 8, 2),
        (9, 8, 1),
    ]
    for col, row, stone in stones:
        center = (margin + col * step, margin + row * step)
        if stone == 1:
            cv2.circle(image, center, 22, (0, 0, 0), -1, cv2.LINE_AA)
        else:
            cv2.circle(image, center, 22, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(image, center, 20, (255, 255, 255), -1, cv2.LINE_AA)

    result = detect_board(image)

    assert result.found is True
    assert result.stones.shape == (15, 15)
    assert result.stones[7, 7] == 1
    assert result.stones[7, 8] == 1
    assert result.stones[7, 6] == 2
    assert result.stones[8, 7] == 1
    assert result.stones[8, 8] == 2
    assert result.stones[8, 9] == 1
    assert int((result.stones == 1).sum()) == 4
    assert int((result.stones == 2).sum()) == 2
    assert result.stones[0, 0] == 0


def test_returns_not_found_when_image_has_no_grid():
    image = np.full((360, 480, 3), 180, dtype=np.uint8)

    result = detect_board(image)

    assert result.found is False
    assert result.intersections.size == 0


def test_select_regular_grid_rejects_clustered_false_positive_lines():
    candidates = [70, 111, 152, 193, 234, 275, 316, 350, 357, 364, 398, 439, 480, 521, 562]

    result = _select_regular_grid(candidates, expected_count=15)

    assert result == []


def test_select_regular_grid_ignores_extra_clustered_lines():
    candidates = [70, 111, 152, 193, 234, 275, 316, 350, 357, 364, 398, 439, 480, 521, 562, 603, 644]

    result = _select_regular_grid(candidates, expected_count=15)

    assert result == [70, 111, 152, 193, 234, 275, 316, 357, 398, 439, 480, 521, 562, 603, 644]
