import json
from pathlib import Path

import numpy as np


def save_board_quad(path: str | Path, quad: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"quad": np.asarray(quad, dtype=np.float32).tolist()}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_board_quad(path: str | Path) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    quad = np.asarray(payload["quad"], dtype=np.float32)
    if quad.shape != (4, 2):
        raise ValueError(f"board quad must have shape (4, 2), got {quad.shape}")
    return quad
