import cv2
import numpy as np

from wuziqi_detector.detector import (
    UNKNOWN_STONE,
    BoardDetectionResult,
    _select_regular_grid,
    detect_board,
    draw_detection,
    sample_board_state,
)
from wuziqi_detector.vision.profile import get_board_profile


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


def test_sample_board_state_reuses_locked_grid_geometry():
    image, margin, end = make_synthetic_board()
    locked = detect_board(image)
    assert locked.found is True

    updated = image.copy()
    step = (end - margin) // 14
    cv2.circle(updated, (margin + 8 * step, margin + 7 * step), 22, (0, 0, 0), -1, cv2.LINE_AA)

    sampled = sample_board_state(updated, locked)

    assert sampled.found is True
    assert sampled.method == "sampled"
    assert sampled.horizontal_lines == locked.horizontal_lines
    assert sampled.vertical_lines == locked.vertical_lines
    assert np.array_equal(sampled.intersections, locked.intersections)
    assert sampled.stones[7, 8] == 1


def test_sample_board_state_rejects_locked_grid_outside_current_image():
    image, _margin, _end = make_synthetic_board(size=720)
    locked = detect_board(image)
    assert locked.found is True

    smaller_frame = np.full((360, 360, 3), (202, 176, 118), dtype=np.uint8)

    sampled = sample_board_state(smaller_frame, locked)

    assert sampled.found is False
    assert sampled.method == "sampled_out_of_bounds"


def test_sample_board_state_rejects_new_platform_frame_after_old_board_lock():
    old_board = cv2.imread(r"img/image copy 5.png")
    new_platform_frame = cv2.imread(r"img/image copy 4.png")
    assert old_board is not None
    assert new_platform_frame is not None
    locked = detect_board(old_board)
    assert locked.found is True

    sampled = sample_board_state(new_platform_frame, locked)

    assert sampled.found is False
    assert sampled.method == "sampled_out_of_bounds"


def test_detect_board_finds_new_platform_board_when_cropped_to_region():
    image = cv2.imread(r"img/image copy 4.png")
    assert image is not None
    crop = image[:, 450:]

    result = detect_board(crop)

    assert result.found is True
    assert result.intersections.shape == (15, 15, 2)
    assert int(np.count_nonzero(result.stones == 1)) == 3


def test_sample_board_state_uses_locked_intersections_without_grid_search():
    clean, margin, end = make_synthetic_board()
    reference = detect_board(clean)
    step = (end - margin) // 14
    image = np.full_like(clean, (202, 176, 118))
    cv2.circle(image, (margin + 7 * step, margin + 7 * step), 22, (0, 0, 0), -1, cv2.LINE_AA)

    result = sample_board_state(image, reference)

    assert result.found is True
    assert result.method == "sampled"
    assert np.array_equal(result.intersections, reference.intersections)
    assert result.stones[7, 7] == 1


def test_sample_board_state_treats_clean_grid_intersections_as_empty():
    image, _margin, _end = make_synthetic_board()
    reference = detect_board(image)

    result = sample_board_state(image, reference)

    assert result.found is True
    assert int(np.count_nonzero(result.stones == 1)) == 0
    assert int(np.count_nonzero(result.stones == UNKNOWN_STONE)) == 0
    assert np.all(result.stones == 0)


def test_sample_board_state_ignores_star_points_on_empty_board():
    image, margin, end = make_synthetic_board()
    reference = detect_board(image)
    step = (end - margin) // 14
    star_points = [(3, 3), (3, 7), (3, 11), (7, 3), (7, 7), (7, 11), (11, 3), (11, 7), (11, 11)]
    for row, col in star_points:
        cv2.circle(image, (margin + col * step, margin + row * step), 5, (35, 32, 26), -1, cv2.LINE_AA)

    result = sample_board_state(image, reference)

    assert result.found is True
    assert int(np.count_nonzero(result.stones == 1)) == 0
    assert all(result.stones[row, col] == 0 for row, col in star_points)


def test_sample_board_state_marks_colored_obstruction_unknown():
    image, margin, end = make_synthetic_board()
    reference = detect_board(image)
    step = (end - margin) // 14
    center = (margin + 7 * step, margin + 7 * step)
    cv2.rectangle(image, (center[0] - 10, center[1] - 10), (center[0] + 10, center[1] + 10), (40, 180, 40), -1)

    result = sample_board_state(image, reference)

    assert result.stones[7, 7] == UNKNOWN_STONE


def test_sample_board_state_ignores_empty_colored_hint_box():
    image, margin, end = make_synthetic_board()
    reference = detect_board(image)
    step = (end - margin) // 14
    center = (margin + 7 * step, margin + 7 * step)
    cv2.rectangle(image, (center[0] - 16, center[1] - 16), (center[0] + 16, center[1] + 16), (0, 0, 255), 3, cv2.LINE_AA)
    cv2.rectangle(image, (center[0] + step - 16, center[1] - step - 16), (center[0] + step + 16, center[1] - step + 16), (40, 180, 40), 3, cv2.LINE_AA)

    result = sample_board_state(image, reference)

    assert result.stones[7, 7] == 0
    assert result.stones[6, 8] == 0
    assert int(np.count_nonzero(result.stones == UNKNOWN_STONE)) == 0


def test_draw_detection_does_not_render_unknown_points_as_stones():
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    lines = [float(10 + index * 7) for index in range(15)]
    intersections = np.array([[[x, y] for x in lines] for y in lines], dtype=np.float32)
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = UNKNOWN_STONE
    result = BoardDetectionResult(
        found=True,
        horizontal_lines=[],
        vertical_lines=[],
        intersections=intersections,
        stones=stones,
    )

    output = draw_detection(image, result)

    assert not np.any(np.all(output == np.array([255, 0, 255], dtype=np.uint8), axis=2))
    assert not np.any(np.all(output == np.array([255, 255, 0], dtype=np.uint8), axis=2))


def test_returns_not_found_when_image_has_no_grid():
    image = np.full((360, 480, 3), 180, dtype=np.uint8)

    result = detect_board(image)

    assert result.found is False
    assert result.intersections.size == 0


def test_profile_specific_detection_keeps_wechat_counts_and_improves_qq_white_stones():
    wechat1 = cv2.imread(r"img/image copy.png")
    wechat2 = cv2.imread(r"img/image copy 2.png")
    qq = cv2.imread(r"img/image copy 5.png")
    assert wechat1 is not None
    assert wechat2 is not None
    assert qq is not None

    wechat1_result = detect_board(wechat1, profile=get_board_profile("wechat_small_program_1"))
    wechat2_result = detect_board(wechat2, profile=get_board_profile("wechat_small_program_2"))
    qq_result = detect_board(qq, profile=get_board_profile("qq_platform"))

    assert int(np.count_nonzero(wechat1_result.stones == 1)) == 2
    assert int(np.count_nonzero(wechat1_result.stones == 2)) == 2
    assert int(np.count_nonzero(wechat2_result.stones == 1)) == 1
    assert int(np.count_nonzero(wechat2_result.stones == 2)) == 1
    assert int(np.count_nonzero(qq_result.stones == 2)) >= 3


def test_qq_detection_keeps_shadowed_white_stones_in_platform_view():
    screenshot = cv2.imread(r"img/image copy 9.png")
    assert screenshot is not None
    board_crop = screenshot[:, : screenshot.shape[1] // 2]

    result = detect_board(board_crop, profile=get_board_profile("qq_platform"))

    assert result.found is True
    assert int(np.count_nonzero(result.stones == 1)) == 9
    assert int(np.count_nonzero(result.stones == 2)) >= 5
    assert result.stones[8, 5] == 2
    assert result.stones[8, 6] == 2


def test_select_regular_grid_rejects_clustered_false_positive_lines():
    candidates = [70, 111, 152, 193, 234, 275, 316, 350, 357, 364, 398, 439, 480, 521, 562]

    result = _select_regular_grid(candidates, expected_count=15)

    assert result == []


def test_select_regular_grid_ignores_extra_clustered_lines():
    candidates = [70, 111, 152, 193, 234, 275, 316, 350, 357, 364, 398, 439, 480, 521, 562, 603, 644]

    result = _select_regular_grid(candidates, expected_count=15)

    assert result == [70, 111, 152, 193, 234, 275, 316, 357, 398, 439, 480, 521, 562, 603, 644]
