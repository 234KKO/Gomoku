import json
from pathlib import Path

import numpy as np

from .profile import BoardProfile


def order_board_quad(quad: np.ndarray) -> np.ndarray:
    points = np.asarray(quad, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError(f"board quad must have shape (4, 2), got {points.shape}")

    sums = points.sum(axis=1)
    diffs = points[:, 0] - points[:, 1]
    ordered = np.array(
        [
            points[int(np.argmin(sums))],
            points[int(np.argmax(diffs))],
            points[int(np.argmax(sums))],
            points[int(np.argmin(diffs))],
        ],
        dtype=np.float32,
    )
    if len({tuple(point.tolist()) for point in points}) != 4:
        return points.copy()
    return ordered


def save_board_quad(path: str | Path, quad: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"quad": order_board_quad(quad).tolist()}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_board_quad_for_profile(profile: BoardProfile, quad: np.ndarray) -> None:
    save_board_quad(profile.board_quad_path, quad)


def load_board_quad(path: str | Path) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    quad = np.asarray(payload["quad"], dtype=np.float32)
    if quad.shape != (4, 2):
        raise ValueError(f"board quad must have shape (4, 2), got {quad.shape}")
    return quad
