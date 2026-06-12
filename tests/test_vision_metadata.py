import json

from wuziqi_detector.vision.metadata import VisionModelMetadata, load_model_metadata


def test_load_model_metadata_uses_defaults_when_file_is_missing(tmp_path):
    metadata = load_model_metadata(tmp_path / "missing.json")

    assert metadata == VisionModelMetadata()


def test_load_model_metadata_reads_patch_model_contract(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text(
        json.dumps(
            {
                "name": "board_state_patch_v1",
                "input_size": [32, 32],
                "input_layout": "NCHW",
                "color_order": "RGB",
                "normalization": "imagenet",
                "classes": ["empty", "black", "white", "unknown"],
                "confidence_threshold": 0.74,
            }
        ),
        encoding="utf-8",
    )

    metadata = load_model_metadata(path)

    assert metadata.name == "board_state_patch_v1"
    assert metadata.patch_size == 32
    assert metadata.input_layout == "NCHW"
    assert metadata.color_order == "RGB"
    assert metadata.normalization == "imagenet"
    assert metadata.classes == ("empty", "black", "white", "unknown")
    assert metadata.confidence_threshold == 0.74
