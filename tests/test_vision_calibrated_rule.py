import cv2
import numpy as np

from wuziqi_detector.detector import BoardDetectionResult
from wuziqi_detector.vision.calibrated_rule import (
    BLACK,
    CalibratedRuleVision,
    EMPTY,
    UNKNOWN,
    WHITE,
    CellEvidence,
    GridRuleSampler,
)
from wuziqi_detector.vision.manual_quad import save_board_quad
from wuziqi_detector.vision.observation import BoardStatePrediction
from wuziqi_detector.vision.profile import get_board_profile


def _blank_board() -> np.ndarray:
    return np.full((512, 512, 3), (170, 190, 150), dtype=np.uint8)


def _grid_points() -> np.ndarray:
    return np.linspace(0, 511, 15)


def _draw_disc(
    board: np.ndarray,
    row: int,
    col: int,
    color: tuple[int, int, int],
    radius: int = 13,
) -> None:
    points = _grid_points()
    center = (int(round(points[col])), int(round(points[row])))
    cv2.circle(board, center, radius, color, thickness=-1, lineType=cv2.LINE_AA)


def _draw_grid_frame(size: int = 180, start: int = 20, end: int = 160) -> tuple[np.ndarray, np.ndarray]:
    frame = np.full((size, size, 3), (170, 190, 150), dtype=np.uint8)
    lines = np.linspace(start, end, 15, dtype=np.float32)
    for value in lines:
        point = int(round(float(value)))
        cv2.line(frame, (point, start), (point, end), (90, 80, 65), 2, cv2.LINE_AA)
        cv2.line(frame, (start, point), (end, point), (90, 80, 65), 2, cv2.LINE_AA)
    return frame, lines


def _draw_glare_frame(size: int = 420, start: int = 30, end: int = 390) -> tuple[np.ndarray, np.ndarray]:
    frame = np.full((size, size, 3), (170, 190, 150), dtype=np.uint8)
    lines = np.linspace(start, end, 15, dtype=np.float32)
    cv2.ellipse(
        frame,
        ((start + end) // 2 + 60, (start + end) // 2 + 35),
        (145, 92),
        0,
        0,
        360,
        (238, 238, 230),
        -1,
        cv2.LINE_AA,
    )
    for value in lines:
        point = int(round(float(value)))
        cv2.line(frame, (start, point), (end, point), (90, 80, 65), 2, cv2.LINE_AA)
        cv2.line(frame, (point, start), (point, end), (90, 80, 65), 2, cv2.LINE_AA)

    for row, col, color in ((7, 7, BLACK), (8, 6, BLACK), (8, 8, WHITE)):
        center = (int(round(float(lines[col]))), int(round(float(lines[row]))))
        if color == BLACK:
            cv2.circle(frame, center, 13, (15, 15, 15), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, center, 15, (80, 80, 80), -1, cv2.LINE_AA)
            cv2.circle(frame, center, 13, (245, 245, 245), -1, cv2.LINE_AA)

    return frame, lines


def _detection_from_lines(lines: np.ndarray, stones: np.ndarray | None = None) -> BoardDetectionResult:
    intersections = np.array([[[x, y] for x in lines] for y in lines], dtype=np.float32)
    if stones is None:
        stones = np.zeros((15, 15), dtype=np.uint8)
    return BoardDetectionResult(
        found=True,
        horizontal_lines=[float(value) for value in lines],
        vertical_lines=[float(value) for value in lines],
        intersections=intersections,
        stones=stones.copy(),
    )


def test_grid_rule_sampler_classifies_empty_black_and_white_cells() -> None:
    board = _blank_board()
    _draw_disc(board, 7, 6, (20, 20, 20))
    _draw_disc(board, 7, 8, (245, 245, 245))

    prediction = GridRuleSampler(patch_radius_ratio=0.34).sample(board)

    assert prediction.stones.shape == (15, 15)
    assert prediction.confidence.shape == (15, 15)
    assert prediction.stones[0, 0] == EMPTY
    assert prediction.stones[7, 6] == BLACK
    assert prediction.stones[7, 8] == WHITE
    assert prediction.confidence[7, 6] >= np.float32(0.82)
    assert prediction.confidence[7, 8] >= np.float32(0.82)
    assert prediction.unknown_mask[7, 6] == np.bool_(False)


def test_grid_rule_sampler_prioritizes_dark_stone_signal_over_colored_overlay() -> None:
    board = _blank_board()
    _draw_disc(board, 7, 7, (0, 0, 255), radius=16)

    prediction = GridRuleSampler(patch_radius_ratio=0.34).sample(board)

    assert prediction.stones[7, 7] == BLACK
    assert prediction.confidence[7, 7] >= np.float32(0.82)
    assert prediction.unknown_mask[7, 7] == np.bool_(False)


def test_grid_rule_sampler_ignores_empty_colored_hint_box() -> None:
    board = _blank_board()
    points = _grid_points()
    center = (int(round(points[7])), int(round(points[7])))
    cv2.rectangle(board, (center[0] - 16, center[1] - 16), (center[0] + 16, center[1] + 16), (0, 0, 255), 3, cv2.LINE_AA)
    cv2.rectangle(board, (center[0] + 20, center[1] - 52), (center[0] + 52, center[1] - 20), (40, 180, 40), 3, cv2.LINE_AA)

    prediction = GridRuleSampler(patch_radius_ratio=0.34).sample(board)

    assert prediction.stones[7, 7] == EMPTY
    assert prediction.stones[6, 8] == EMPTY
    assert prediction.unknown_mask[7, 7] == np.bool_(False)
    assert prediction.unknown_mask[6, 8] == np.bool_(False)


def test_cell_evidence_converts_to_stone_and_confidence() -> None:
    evidence = CellEvidence(
        dark_ratio=0.60,
        bright_ratio=0.01,
        mean_value=50.0,
        vivid_ratio=0.0,
        vivid_core_ratio=0.0,
        edge_ratio=0.10,
    )

    stone, confidence = evidence.to_stone()

    assert stone == BLACK
    assert confidence >= np.float32(0.82)


def test_cell_evidence_keeps_shadowed_qq_white_stone() -> None:
    evidence = CellEvidence(
        dark_ratio=0.01,
        bright_ratio=0.26,
        mean_value=182.0,
        vivid_ratio=0.0,
        vivid_core_ratio=0.0,
        edge_ratio=0.10,
        highlight_ratio=0.44,
        strong_highlight_ratio=0.36,
        highlight_peak=237.0,
    )

    stone, confidence = evidence.to_stone(get_board_profile("qq_platform"))

    assert stone == WHITE
    assert confidence >= np.float32(0.82)


def test_calibrated_rule_vision_observes_from_saved_quad(tmp_path) -> None:
    quad_path = tmp_path / "board_quad.json"
    quad = np.array([[20, 30], [531, 30], [531, 541], [20, 541]], dtype=np.float32)
    save_board_quad(quad_path, quad)
    frame = np.full((572, 552, 3), (170, 190, 150), dtype=np.uint8)
    cv2.circle(frame, (276, 285), 13, (20, 20, 20), thickness=-1, lineType=cv2.LINE_AA)
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    observation = vision.observe(frame)

    assert observation.found is True
    assert observation.source == "calibrated_rule"
    assert observation.method == "calibrated_rule"
    assert observation.frame_id == 1
    assert observation.normalized_image.shape == (512, 512, 3)
    assert observation.stones[7, 7] == BLACK
    assert observation.confidence[7, 7] >= np.float32(0.82)
    assert np.allclose(observation.board_quad, quad)
    assert observation.intersections.shape == (15, 15, 2)
    assert np.allclose(observation.intersections[0, 0], [20, 30])
    assert np.allclose(observation.intersections[-1, -1], [531, 541])


def test_calibrated_rule_vision_treats_saved_quad_as_authoritative_when_other_grid_is_visible(tmp_path) -> None:
    quad_path = tmp_path / "board_quad.json"
    quad = np.array([[220, 220], [350, 220], [350, 350], [220, 350]], dtype=np.float32)
    save_board_quad(quad_path, quad)
    frame = np.full((400, 400, 3), (170, 190, 150), dtype=np.uint8)

    false_lines = np.linspace(20, 160, 15, dtype=np.float32)
    for value in false_lines:
        point = int(round(float(value)))
        cv2.line(frame, (point, 20), (point, 160), (90, 80, 65), 2, cv2.LINE_AA)
        cv2.line(frame, (20, point), (160, point), (90, 80, 65), 2, cv2.LINE_AA)

    cv2.circle(frame, (285, 285), 10, (20, 20, 20), thickness=-1, lineType=cv2.LINE_AA)
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    observation = vision.observe(frame)

    assert observation.found is True
    assert observation.method == "calibrated_rule"
    assert observation.stones[7, 7] == BLACK
    assert np.allclose(observation.intersections[0, 0], quad[0])
    assert np.allclose(observation.intersections[-1, -1], quad[2])


def test_calibrated_rule_vision_refines_saved_quad_to_visible_grid_lines(tmp_path) -> None:
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[5, 5], [145, 5], [145, 145], [5, 145]], dtype=np.float32),
    )
    frame, lines = _draw_grid_frame()
    center = int(round(float(lines[7])))
    cv2.circle(frame, (center, center), 8, (20, 20, 20), thickness=-1, lineType=cv2.LINE_AA)
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    observation = vision.observe(frame)

    assert observation.found is True
    assert observation.method == "calibrated_rule_opencv_grid"
    assert np.allclose(observation.intersections[0, 0], [lines[0], lines[0]], atol=2.0)
    assert np.allclose(observation.intersections[-1, -1], [lines[-1], lines[-1]], atol=2.0)
    assert observation.stones[7, 7] == BLACK


def test_calibrated_rule_vision_ignores_saved_quad_outside_current_frame(tmp_path) -> None:
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[29, 23], [766, 23], [772, 763], [34, 760]], dtype=np.float32),
    )
    frame, lines = _draw_grid_frame(size=420, start=30, end=390)
    for row, col, color in ((7, 7, BLACK), (7, 8, BLACK), (6, 8, WHITE), (7, 9, WHITE)):
        center = (int(round(float(lines[col]))), int(round(float(lines[row]))))
        if color == BLACK:
            cv2.circle(frame, center, 13, (15, 15, 15), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, center, 15, (80, 80, 80), -1, cv2.LINE_AA)
            cv2.circle(frame, center, 13, (245, 245, 245), -1, cv2.LINE_AA)
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    observation = vision.observe(frame)

    assert observation.method == "calibrated_rule_opencv_grid"
    assert int(np.count_nonzero(observation.stones == BLACK)) == 2
    assert int(np.count_nonzero(observation.stones == WHITE)) == 2
    assert observation.stones[7, 7] == BLACK
    assert observation.stones[7, 8] == BLACK
    assert observation.stones[6, 8] == WHITE
    assert observation.stones[7, 9] == WHITE


def test_calibrated_rule_vision_does_not_turn_glare_into_stone_flood(tmp_path) -> None:
    quad_path = tmp_path / "board_quad.json"
    frame, lines = _draw_glare_frame()
    save_board_quad(
        quad_path,
        np.array([[lines[0], lines[0]], [lines[-1], lines[0]], [lines[-1], lines[-1]], [lines[0], lines[-1]]]),
    )
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    observation = vision.observe(frame)

    assert observation.method == "calibrated_rule_opencv_grid"
    assert int(np.count_nonzero(observation.stones == BLACK)) == 2
    assert int(np.count_nonzero(observation.stones == WHITE)) == 1
    assert observation.stones[7, 7] == BLACK
    assert observation.stones[8, 6] == BLACK
    assert observation.stones[8, 8] == WHITE


def test_calibrated_rule_vision_uses_visible_grid_when_saved_quad_read_floods(tmp_path, monkeypatch) -> None:
    import wuziqi_detector.vision.calibrated_rule as calibrated_rule

    quad_path = tmp_path / "board_quad.json"
    saved_quad = np.array([[250, 250], [410, 250], [410, 410], [250, 410]], dtype=np.float32)
    save_board_quad(quad_path, saved_quad)
    frame, lines = _draw_grid_frame(size=420, start=30, end=390)
    cv2.rectangle(frame, (250, 250), (410, 410), (0, 0, 0), -1)
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = BLACK
    stones[7, 8] = WHITE
    grid_result = _detection_from_lines(lines, stones)
    monkeypatch.setattr(calibrated_rule, "detect_board", lambda _frame: grid_result)
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    observation = vision.observe(frame)

    assert observation.method == "calibrated_rule_opencv_grid"
    assert int(np.count_nonzero(observation.stones == BLACK)) == 1
    assert int(np.count_nonzero(observation.stones == WHITE)) == 1
    assert observation.stones[7, 7] == BLACK
    assert observation.stones[7, 8] == WHITE


def test_calibrated_rule_vision_prefers_visible_grid_when_saved_quad_is_stale(tmp_path) -> None:
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array(
            [
                [29.0, 23.0],
                [766.0, 23.0],
                [772.0, 763.0],
                [34.0, 760.0],
            ],
            dtype=np.float32,
        ),
    )
    frame = cv2.imread(r"img/image copy 5.png")
    assert frame is not None
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    observation = vision.observe(frame)

    assert observation.method == "calibrated_rule_opencv_grid"
    assert observation.intersections is not None
    assert float(observation.intersections[-1, -1, 0]) > 1000
    assert float(observation.intersections[-1, -1, 1]) > 1000
    assert int(np.count_nonzero(observation.stones == BLACK)) == 4
    assert int(np.count_nonzero(observation.stones == WHITE)) == 2


def test_calibrated_rule_vision_discards_locked_grid_read_flooded_with_single_color(tmp_path, monkeypatch) -> None:
    import wuziqi_detector.vision.calibrated_rule as calibrated_rule

    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[5, 5], [145, 5], [145, 145], [5, 145]], dtype=np.float32),
    )
    frame, _lines = _draw_grid_frame()
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    first = vision.observe(frame)
    assert first.method == "calibrated_rule_opencv_grid"
    assert vision._locked_grid_result is not None

    first_detection = vision._locked_grid_result
    all_black = type(first_detection)(
        found=True,
        horizontal_lines=list(first_detection.horizontal_lines),
        vertical_lines=list(first_detection.vertical_lines),
        intersections=first_detection.intersections.copy(),
        stones=np.full((15, 15), BLACK, dtype=np.uint8),
        confidence=np.ones((15, 15), dtype=np.float32),
    )
    monkeypatch.setattr(calibrated_rule, "sample_board_state", lambda *_args, **_kwargs: all_black)

    blank = np.full_like(frame, (170, 190, 150))
    second = vision.observe(blank)

    assert not bool(np.all(second.stones == BLACK))
    assert vision._locked_grid_result is None


def test_calibrated_rule_vision_keeps_locked_grid_read_with_single_black_stone(tmp_path, monkeypatch) -> None:
    import wuziqi_detector.vision.calibrated_rule as calibrated_rule

    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[5, 5], [145, 5], [145, 145], [5, 145]], dtype=np.float32),
    )
    frame, _lines = _draw_grid_frame()
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    first = vision.observe(frame)
    assert first.method == "calibrated_rule_opencv_grid"
    assert vision._locked_grid_result is not None

    first_detection = vision._locked_grid_result
    one_black = np.zeros((15, 15), dtype=np.uint8)
    one_black[7, 7] = BLACK
    one_black_result = type(first_detection)(
        found=True,
        horizontal_lines=list(first_detection.horizontal_lines),
        vertical_lines=list(first_detection.vertical_lines),
        intersections=first_detection.intersections.copy(),
        stones=one_black,
        confidence=np.ones((15, 15), dtype=np.float32),
    )
    monkeypatch.setattr(calibrated_rule, "sample_board_state", lambda *_args, **_kwargs: one_black_result)

    blank = np.full_like(frame, (170, 190, 150))
    second = vision.observe(blank)

    assert second.method == "calibrated_rule_locked_grid"
    assert second.stones[7, 7] == BLACK
    assert vision._locked_grid_result is not None


def test_calibrated_rule_vision_discards_locked_grid_read_flooded_with_all_white(tmp_path, monkeypatch) -> None:
    import wuziqi_detector.vision.calibrated_rule as calibrated_rule

    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[5, 5], [145, 5], [145, 145], [5, 145]], dtype=np.float32),
    )
    frame, _lines = _draw_grid_frame()
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    first = vision.observe(frame)
    assert first.method == "calibrated_rule_opencv_grid"
    assert vision._locked_grid_result is not None

    first_detection = vision._locked_grid_result
    all_white = type(first_detection)(
        found=True,
        horizontal_lines=list(first_detection.horizontal_lines),
        vertical_lines=list(first_detection.vertical_lines),
        intersections=first_detection.intersections.copy(),
        stones=np.full((15, 15), WHITE, dtype=np.uint8),
        confidence=np.ones((15, 15), dtype=np.float32),
    )
    monkeypatch.setattr(calibrated_rule, "sample_board_state", lambda *_args, **_kwargs: all_white)

    blank = np.full_like(frame, (170, 190, 150))
    second = vision.observe(blank)

    assert not bool(np.all(second.stones == WHITE))
    assert vision._locked_grid_result is None


def test_calibrated_rule_vision_keeps_locked_grid_with_mixed_colors(tmp_path, monkeypatch) -> None:
    import wuziqi_detector.vision.calibrated_rule as calibrated_rule

    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[5, 5], [145, 5], [145, 145], [5, 145]], dtype=np.float32),
    )
    frame, _lines = _draw_grid_frame()
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    first = vision.observe(frame)
    assert first.method == "calibrated_rule_opencv_grid"
    assert vision._locked_grid_result is not None

    first_detection = vision._locked_grid_result
    mixed = first_detection.stones.copy()
    mixed[7, 7] = BLACK
    mixed[7, 8] = WHITE
    mixed_result = type(first_detection)(
        found=True,
        horizontal_lines=list(first_detection.horizontal_lines),
        vertical_lines=list(first_detection.vertical_lines),
        intersections=first_detection.intersections.copy(),
        stones=mixed,
        confidence=np.ones((15, 15), dtype=np.float32),
    )

    call_count = [0]
    def fake_sample(*_args, **_kwargs):
        call_count[0] += 1
        return mixed_result if call_count[0] == 1 else first_detection

    monkeypatch.setattr(calibrated_rule, "sample_board_state", fake_sample)

    blank = np.full_like(frame, (170, 190, 150))
    second = vision.observe(blank)

    assert second.method == "calibrated_rule_locked_grid"
    assert vision._locked_grid_result is not None


def test_calibrated_rule_vision_reuses_locked_grid_after_initial_detection(tmp_path) -> None:
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[5, 5], [145, 5], [145, 145], [5, 145]], dtype=np.float32),
    )
    frame, lines = _draw_grid_frame()
    vision = CalibratedRuleVision(quad_path=quad_path, output_size=512)

    first = vision.observe(frame)
    blank = np.full_like(frame, (170, 190, 150))
    second = vision.observe(blank)

    assert first.method == "calibrated_rule_opencv_grid"
    assert second.found is True
    assert second.method == "calibrated_rule_locked_grid"
    assert np.array_equal(second.intersections, first.intersections)
    assert second.horizontal_lines == first.horizontal_lines
    assert second.vertical_lines == first.vertical_lines
    assert np.allclose(second.intersections[0, 0], [lines[0], lines[0]], atol=2.0)


def test_calibrated_rule_vision_prefers_fresh_grid_when_current_frame_has_detectable_grid() -> None:
    profile = get_board_profile("qq_platform")
    vision = CalibratedRuleVision(profile=profile, output_size=512)
    first_frame = cv2.imread(r"img/image copy 7.png")
    second_frame = cv2.imread(r"img/image copy 8.png")
    assert first_frame is not None
    assert second_frame is not None

    first = vision.observe(first_frame)
    second = vision.observe(second_frame)

    assert first.method == "calibrated_rule_opencv_grid"
    assert second.method == "calibrated_rule_opencv_grid"
    assert int(np.count_nonzero(second.stones == WHITE)) >= 4


def test_calibrated_rule_vision_rejects_saved_quad_outside_frame_without_visible_grid(tmp_path) -> None:
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[45, 42], [1033, 42], [1033, 1030], [45, 1030]], dtype=np.float32),
    )
    frame = cv2.imread(r"img/image copy 11.png")
    assert frame is not None
    vision = CalibratedRuleVision(
        quad_path=quad_path,
        profile=get_board_profile("qq_platform"),
        output_size=512,
    )

    observation = vision.observe(frame)

    assert observation.found is False
    assert observation.stones is None


def test_calibrated_rule_vision_rejects_implausible_mixed_stone_flood_from_fallback(tmp_path) -> None:
    class FloodSampler:
        def sample(self, _normalized_bgr):
            stones = np.zeros((15, 15), dtype=np.uint8)
            stones.flat[:169] = BLACK
            stones.flat[169:206] = WHITE
            return BoardStatePrediction(
                stones=stones,
                confidence=np.ones((15, 15), dtype=np.float32),
                class_probs=None,
                unknown_mask=np.zeros((15, 15), dtype=bool),
                source="unit_flood",
            )

    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[20, 20], [280, 20], [280, 280], [20, 280]], dtype=np.float32),
    )
    frame = np.full((320, 320, 3), (170, 190, 150), dtype=np.uint8)
    vision = CalibratedRuleVision(
        quad_path=quad_path,
        output_size=512,
        sampler=FloodSampler(),
    )

    observation = vision.observe(frame)

    assert observation.found is False
    assert observation.stones is None
