import numpy as np

from wuziqi_detector.services.vision.state_mapper import detection_snapshot_from_observation


class FakeObservation:
    def __init__(self):
        self.found = True
        self.stones = np.zeros((15, 15), dtype=np.uint8)
        self.confidence = np.ones((15, 15), dtype=np.float32)
        self.unknown_mask = np.zeros((15, 15), dtype=bool)
        self.method = "fake-method"


def test_detection_snapshot_from_observation_copies_arrays():
    observation = FakeObservation()

    snapshot = detection_snapshot_from_observation(observation)
    observation.stones[0, 0] = 1
    observation.confidence[0, 0] = 0.0
    observation.unknown_mask[0, 0] = True

    assert snapshot.found is True
    assert snapshot.method == "fake-method"
    assert snapshot.stones[0, 0] == 0
    assert snapshot.confidence[0, 0] == 1.0
    assert snapshot.unknown_mask[0, 0] is np.False_


def test_detection_snapshot_uses_source_when_method_is_missing():
    observation = FakeObservation()
    del observation.method
    observation.source = "vision-source"

    snapshot = detection_snapshot_from_observation(observation)

    assert snapshot.method == "vision-source"
