from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .observation import BoardObservation


class VisionRecorder:
    def __init__(self, root_dir: str | Path = "data/vision_sessions"):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.session_dir = Path(root_dir) / timestamp
        self.frames_dir = self.session_dir / "frames"
        self.normalized_dir = self.session_dir / "normalized"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.normalized_dir.mkdir(parents=True, exist_ok=True)
        self.observations_path = self.session_dir / "observations.jsonl"

    def record_observation(
        self,
        frame_bgr: np.ndarray,
        observation: BoardObservation,
        event: str,
    ) -> None:
        frame_name = f"{observation.frame_id:06d}.png"
        cv2.imwrite(str(self.frames_dir / frame_name), frame_bgr)

        normalized_name = None
        if observation.normalized_image is not None:
            normalized_name = frame_name
            cv2.imwrite(str(self.normalized_dir / normalized_name), observation.normalized_image)

        payload = {
            "frame_id": observation.frame_id,
            "source": observation.source,
            "event": event,
            "found": observation.found,
            "frame": f"frames/{frame_name}",
            "normalized": f"normalized/{normalized_name}" if normalized_name else None,
            "stones": observation.stones.tolist() if observation.stones is not None else None,
            "confidence": observation.confidence.tolist() if observation.confidence is not None else None,
            "unknown_mask": observation.unknown_mask.astype(bool).tolist()
            if observation.unknown_mask is not None
            else None,
            "board_quad": observation.board_quad.tolist() if observation.board_quad is not None else None,
        }
        with self.observations_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
