import numpy as np
import pytest

from wuziqi_detector.vision.metadata import VisionModelMetadata
from wuziqi_detector.vision.recognizer import OnnxPatchStateRecognizer, PatchGridExtractor


def test_patch_grid_extractor_returns_225_patches():
    image = np.zeros((448, 448, 3), dtype=np.uint8)
    extractor = PatchGridExtractor(patch_size=32)

    patches = extractor.extract(image)

    assert patches.shape == (225, 32, 32, 3)


def test_patch_grid_extractor_keeps_center_pixel_near_middle_patch():
    image = np.zeros((448, 448, 3), dtype=np.uint8)
    image[224, 224] = (1, 2, 3)
    extractor = PatchGridExtractor(patch_size=32)

    patches = extractor.extract(image)
    center_patch = patches[7 * 15 + 7]

    assert center_patch[16, 16].tolist() == [1, 2, 3]


def test_onnx_recognizer_reports_missing_model(tmp_path):
    missing_model = tmp_path / "missing.onnx"

    with pytest.raises(FileNotFoundError):
        OnnxPatchStateRecognizer(model_path=missing_model)


class FakeInput:
    name = "patches"


class FakeSession:
    def __init__(self):
        self.feed = None

    def get_inputs(self):
        return [FakeInput()]

    def run(self, _outputs, feed):
        self.feed = feed["patches"]
        logits = np.zeros((225, 4), dtype=np.float32)
        logits[:, 1] = 6.0
        return [logits]


def test_onnx_recognizer_uses_metadata_for_layout_and_color_order(tmp_path):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"fake")
    session = FakeSession()
    metadata = VisionModelMetadata(
        patch_size=4,
        input_layout="NCHW",
        color_order="RGB",
        normalization="scale_0_1",
        confidence_threshold=0.50,
    )
    recognizer = OnnxPatchStateRecognizer(
        model_path=model_path,
        metadata=metadata,
        session=session,
    )
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)

    prediction = recognizer.recognize(image)

    assert session.feed.shape == (225, 3, 4, 4)
    assert np.allclose(session.feed[0, :, 0, 0], [30 / 255, 20 / 255, 10 / 255])
    assert prediction.stones.shape == (15, 15)
    assert prediction.stones[0, 0] == 1
    assert prediction.confidence[0, 0] > 0.90
