import json
from pathlib import Path


def export_training_manifest(root_dir: str | Path, output_path: str | Path) -> int:
    root = Path(root_dir)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as out:
        for observations_path in sorted(root.glob("*/observations.jsonl")):
            session_dir = observations_path.parent
            for line in observations_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                if not payload.get("found"):
                    continue
                image = payload.get("normalized") or payload.get("frame")
                if image is None or payload.get("stones") is None:
                    continue
                row = {
                    "image": (session_dir / image).as_posix(),
                    "stones": payload["stones"],
                    "source_session": session_dir.name,
                    "frame_id": payload.get("frame_id"),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    return count
