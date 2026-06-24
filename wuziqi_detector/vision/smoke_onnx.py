import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .engine import DEFAULT_ONNX_MODEL_PATH
from .onnx_backend import OnnxPatchVision
from .profile import DEFAULT_BOARD_PROFILE_NAME, get_board_profile


DEFAULT_METADATA_PATH = DEFAULT_ONNX_MODEL_PATH.parent / "metadata.json"


def run_smoke(
    image_path: str | Path,
    output_dir: str | Path,
    model_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
    quad_path: str | Path | None = None,
    profile_name: str = DEFAULT_BOARD_PROFILE_NAME,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    vision_factory=None,
) -> dict:
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise FileNotFoundError(str(image_path))

    profile = get_board_profile(profile_name)
    factory = vision_factory or _default_vision_factory
    vision = factory(
        model_path=Path(model_path),
        quad_path=Path(quad_path) if quad_path is not None else profile.board_quad_path,
        profile=profile,
        metadata_path=Path(metadata_path),
    )
    observation = vision.observe(frame_bgr)
    summary = _observation_summary(observation)

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if observation.stones is not None:
        (output_dir / "stones.txt").write_text(
            "\n".join(_stones_to_lines(observation.stones)) + "\n",
            encoding="utf-8",
        )
    if observation.normalized_image is not None:
        cv2.imwrite(str(output_dir / "normalized.png"), observation.normalized_image)
    return summary


def _default_vision_factory(**kwargs):
    return OnnxPatchVision(**kwargs)


def _observation_summary(observation) -> dict:
    stones = observation.stones
    confidence = observation.confidence
    summary = {
        "found": bool(observation.found),
        "source": observation.source,
        "frame_id": int(observation.frame_id),
        "black_count": int(np.count_nonzero(stones == 1)) if stones is not None else 0,
        "white_count": int(np.count_nonzero(stones == 2)) if stones is not None else 0,
        "unknown_count": int(np.count_nonzero(observation.unknown_mask)) if observation.unknown_mask is not None else 0,
        "confidence_min": None,
        "confidence_mean": None,
        "confidence_max": None,
    }
    if confidence is not None:
        summary["confidence_min"] = float(np.min(confidence))
        summary["confidence_mean"] = float(np.mean(confidence))
        summary["confidence_max"] = float(np.max(confidence))
    return summary


def _stones_to_lines(stones: np.ndarray) -> list[str]:
    return ["".join(str(int(value)) for value in row) for row in stones]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run ONNX patch vision on one image and write debug outputs.")
    parser.add_argument("--image", required=True, help="Input screenshot/image path.")
    parser.add_argument("--output-dir", default="data/vision/smoke", help="Directory for summary and debug images.")
    parser.add_argument("--model", default=str(DEFAULT_ONNX_MODEL_PATH), help="ONNX model path.")
    parser.add_argument("--profile", default=DEFAULT_BOARD_PROFILE_NAME, help="Board profile name.")
    parser.add_argument("--quad", default=None, help="Override board_quad.json path.")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA_PATH), help="metadata.json path.")
    args = parser.parse_args(argv)

    summary = run_smoke(
        image_path=args.image,
        output_dir=args.output_dir,
        model_path=args.model,
        quad_path=args.quad,
        profile_name=args.profile,
        metadata_path=args.metadata,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
