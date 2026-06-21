import argparse
import json
from pathlib import Path


def export_training_manifest(
    root_dir: str | Path,
    output_path: str | Path,
    include_unlabeled: bool = False,
) -> int:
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
                if not payload.get("found") and not include_unlabeled:
                    continue
                frame = payload.get("frame")
                normalized = payload.get("normalized")
                image = normalized or frame
                stones = payload.get("stones")
                if image is None or (stones is None and not include_unlabeled):
                    continue
                row = {
                    "image": (session_dir / image).as_posix(),
                    "frame": (session_dir / frame).as_posix() if frame else None,
                    "stones": stones,
                    "confidence": payload.get("confidence"),
                    "unknown_mask": payload.get("unknown_mask"),
                    "board_quad": payload.get("board_quad"),
                    "event": payload.get("event"),
                    "source_session": session_dir.name,
                    "frame_id": payload.get("frame_id"),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export recorded vision sessions to a JSONL training manifest.")
    parser.add_argument("--root", default="data/vision_sessions", help="Directory containing recorded vision sessions.")
    parser.add_argument("--output", default="data/vision/training_manifest.jsonl", help="Output JSONL manifest path.")
    parser.add_argument(
        "--include-unlabeled",
        action="store_true",
        help="Include not_found rows without stones for manual review.",
    )
    args = parser.parse_args(argv)

    count = export_training_manifest(args.root, args.output, include_unlabeled=args.include_unlabeled)
    print(f"wrote {count} manifest rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
