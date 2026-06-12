import json

import numpy as np

from wuziqi_detector.vision.observation import BoardObservation
from wuziqi_detector.vision.recorder import VisionRecorder


def test_recorder_writes_frame_and_observation_jsonl(tmp_path):
    recorder = VisionRecorder(root_dir=tmp_path)
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    stones = np.zeros((15, 15), dtype=np.uint8)
    confidence = np.ones((15, 15), dtype=np.float32)

    observation = BoardObservation(
        found=True,
        stones=stones,
        confidence=confidence,
        unknown_mask=np.zeros((15, 15), dtype=bool),
        board_quad=None,
        frame_id=1,
        source="unit",
    )

    recorder.record_observation(frame, observation, event="unit_event")

    session_dirs = list(tmp_path.iterdir())
    assert len(session_dirs) == 1
    assert (session_dirs[0] / "frames" / "000001.png").exists()
    records = (session_dirs[0] / "observations.jsonl").read_text(encoding="utf-8").splitlines()
    payload = json.loads(records[0])
    assert payload["frame_id"] == 1
    assert payload["source"] == "unit"
    assert payload["event"] == "unit_event"
    assert payload["stones"][7][7] == 0
