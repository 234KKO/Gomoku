import json

import cv2
import numpy as np

from wuziqi_detector.vision.manual_quad import save_board_quad
from wuziqi_detector.vision.metadata import load_model_metadata
from wuziqi_detector.vision.recognizer import OnnxPatchStateRecognizer
from wuziqi_detector.vision.train_patch_model import (
    build_weak_patch_dataset,
    train_and_export_patch_model,
)


def test_build_weak_patch_dataset_uses_quad_and_labeler(tmp_path):
    image_path = tmp_path / "sample.png"
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(64, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    quad_path = tmp_path / "board_quad.json"
    save_board_quad(
        quad_path,
        np.array([[0, 0], [63, 0], [63, 63], [0, 63]], dtype=np.float32),
    )

    def labeler(_image_bgr):
        labels = np.zeros((15, 15), dtype=np.uint8)
        labels[0, 0] = 3
        labels[7, 7] = 1
        return labels

    dataset = build_weak_patch_dataset(
        image_paths=[image_path],
        quad_path=quad_path,
        output_size=64,
        patch_size=8,
        labeler=labeler,
        include_unknown=False,
    )

    assert dataset.patches.shape == (224, 8, 8, 3)
    assert dataset.labels.shape == (224,)
    assert 1 in dataset.labels.tolist()
    assert 3 not in dataset.labels.tolist()
    assert dataset.source_images == [str(image_path)]
    assert dataset.raw_class_counts[3] == 1


def test_train_and_export_patch_model_writes_onnx_and_metadata(tmp_path):
    patches = np.zeros((16, 8, 8, 3), dtype=np.uint8)
    labels = np.array([0, 1, 2, 3] * 4, dtype=np.uint8)
    for index, label in enumerate(labels):
        patches[index, :, :, :] = int(label) * 60

    model_path = tmp_path / "board_state_patch_v1.onnx"
    metadata_path = tmp_path / "metadata.json"
    report_path = tmp_path / "training_report.json"

    summary = train_and_export_patch_model(
        patches=patches,
        labels=labels,
        model_path=model_path,
        metadata_path=metadata_path,
        report_path=report_path,
        patch_size=8,
        epochs=1,
        batch_size=4,
        seed=3,
    )

    assert model_path.exists()
    assert metadata_path.exists()
    assert report_path.exists()
    assert summary["patch_count"] == 16
    assert summary["class_counts"] == {"empty": 4, "black": 4, "white": 4, "unknown": 4}
    metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata_payload["input_layout"] == "NCHW"
    assert metadata_payload["color_order"] == "RGB"

    metadata = load_model_metadata(metadata_path)
    recognizer = OnnxPatchStateRecognizer(model_path=model_path, metadata=metadata)
    prediction = recognizer.recognize(np.zeros((64, 64, 3), dtype=np.uint8))

    assert prediction.stones.shape == (15, 15)
    assert prediction.confidence.shape == (15, 15)
