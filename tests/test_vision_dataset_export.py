import json

from wuziqi_detector.vision.dataset_export import export_training_manifest


def test_export_training_manifest_filters_found_observations(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    (session / "observations.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"found": False, "frame": "frames/1.png"}),
                json.dumps(
                    {
                        "found": True,
                        "frame": "frames/2.png",
                        "normalized": "normalized/2.png",
                        "stones": [[0] * 15 for _ in range(15)],
                        "confidence": [[1.0] * 15 for _ in range(15)],
                        "unknown_mask": [[False] * 15 for _ in range(15)],
                        "board_quad": [[0, 0], [10, 0], [10, 10], [0, 10]],
                        "event": "unknown_points",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "manifest.jsonl"

    count = export_training_manifest(tmp_path, output)

    assert count == 1
    rows = output.read_text(encoding="utf-8").splitlines()
    payload = json.loads(rows[0])
    assert payload["image"].endswith("normalized/2.png")
    assert payload["frame"].endswith("frames/2.png")
    assert payload["event"] == "unknown_points"
    assert payload["confidence"][0][0] == 1.0
    assert payload["unknown_mask"][0][0] is False
    assert payload["board_quad"] == [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_export_training_manifest_can_include_unlabeled_failures(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    (session / "observations.jsonl").write_text(
        json.dumps(
            {
                "found": False,
                "frame": "frames/1.png",
                "stones": None,
                "event": "not_found",
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "manifest.jsonl"

    count = export_training_manifest(tmp_path, output, include_unlabeled=True)

    assert count == 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["image"].endswith("frames/1.png")
    assert payload["event"] == "not_found"
    assert payload["stones"] is None
