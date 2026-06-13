import cv2
import numpy as np

from wuziqi_detector.vision.calibrated_rule import (
    BLACK,
    EMPTY,
    UNKNOWN,
    WHITE,
    CellEvidence,
    GridRuleSampler,
)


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


def test_grid_rule_sampler_marks_colored_overlay_as_unknown() -> None:
    board = _blank_board()
    _draw_disc(board, 7, 7, (0, 0, 255), radius=16)

    prediction = GridRuleSampler(patch_radius_ratio=0.34).sample(board)

    assert prediction.stones[7, 7] == UNKNOWN
    assert prediction.confidence[7, 7] == np.float32(0.0)
    assert prediction.unknown_mask[7, 7] == np.bool_(True)


def test_cell_evidence_converts_to_stone_and_confidence() -> None:
    evidence = CellEvidence(
        dark_ratio=0.60,
        bright_ratio=0.01,
        mean_value=50.0,
        vivid_ratio=0.0,
        edge_ratio=0.10,
    )

    stone, confidence = evidence.to_stone()

    assert stone == BLACK
    assert confidence >= np.float32(0.82)
