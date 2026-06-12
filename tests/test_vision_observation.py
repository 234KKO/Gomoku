import numpy as np

from wuziqi_detector.vision.observation import (
    BoardLocation,
    BoardObservation,
    BoardStatePrediction,
)


def test_board_observation_accepts_15x15_state_and_confidence():
    stones = np.zeros((15, 15), dtype=np.uint8)
    confidence = np.ones((15, 15), dtype=np.float32)
    unknown_mask = np.zeros((15, 15), dtype=bool)
    quad = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)

    observation = BoardObservation(
        found=True,
        stones=stones,
        confidence=confidence,
        unknown_mask=unknown_mask,
        board_quad=quad,
        frame_id=7,
        source="test",
    )

    assert observation.found is True
    assert observation.stones.shape == (15, 15)
    assert observation.confidence.shape == (15, 15)
    assert observation.unknown_mask.dtype == bool
    assert observation.board_quad.shape == (4, 2)


def test_board_observation_missing_board_has_no_state_arrays():
    observation = BoardObservation.missing(frame_id=3, source="unit")

    assert observation.found is False
    assert observation.stones is None
    assert observation.confidence is None
    assert observation.unknown_mask is None
    assert observation.board_quad is None
    assert observation.frame_id == 3
    assert observation.source == "unit"


def test_board_state_prediction_builds_unknown_mask_from_stones():
    stones = np.zeros((15, 15), dtype=np.uint8)
    stones[7, 7] = 3
    confidence = np.full((15, 15), 0.9, dtype=np.float32)

    prediction = BoardStatePrediction.from_stones(
        stones=stones,
        confidence=confidence,
        source="unit",
    )

    assert bool(prediction.unknown_mask[7, 7]) is True
    assert bool(prediction.unknown_mask[0, 0]) is False
