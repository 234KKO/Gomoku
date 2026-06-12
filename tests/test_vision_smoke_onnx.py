import json

import cv2
import numpy as np

from wuziqi_detector.vision.observation import BoardObservation
from wuziqi_detector.vision.smoke_onnx import run_smoke


class FakeVision:
    def observe(self, frame_bgr):
        stones = np.zeros((15, 15), dtype=np.uint8)
        stones[7, 7] = 1
        stones[7, 8] = 2
        confidence = np.full((15, 15), 0.91, dtype=np.float32)
        normalized = np.zeros((32, 32, 3), dtype=np.uint8)
        normalized[:, :] = frame_bgr[0, 0]
        return BoardObservation(
            found=True,
            stones=stones,
            confidence=confidence,
            unknown_mask=np.zeros((15, 15), dtype=bool),
            board_quad=np.zeros((4, 2), dtype=np.float32),
            frame_id=1,
            source="fake",
            normalized_image=normalized,
        )


def test_run_smoke_writes_summary_matrix_and_normalized_image(tmp_path):
    image_path = tmp_path / "frame.png"
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)
    cv2.imwrite(str(image_path), image)
    output_dir = tmp_path / "smoke"

    summary = run_smoke(
        image_path=image_path,
        output_dir=output_dir,
        model_path=tmp_path / "model.onnx",
        quad_path=tmp_path / "board_quad.json",
        metadata_path=tmp_path / "metadata.json",
        vision_factory=lambda **_kwargs: FakeVision(),
    )

    assert summary["found"] is True
    assert summary["source"] == "fake"
    assert summary["black_count"] == 1
    assert summary["white_count"] == 1
    assert summary["unknown_count"] == 0
    assert (output_dir / "normalized.png").exists()
    assert (output_dir / "stones.txt").read_text(encoding="utf-8").splitlines()[7][7:9] == "12"
    saved_summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["confidence_mean"] == summary["confidence_mean"]
