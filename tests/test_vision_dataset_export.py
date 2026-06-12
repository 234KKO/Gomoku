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
