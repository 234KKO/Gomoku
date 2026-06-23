import cv2
import numpy as np

from .detector import UNKNOWN_STONE
from .game_logic import BLACK, WHITE


def render_trusted_board(
    board: np.ndarray | None,
    observation: np.ndarray | None = None,
    recommended_move: tuple[int, int] | None = None,
    candidate_moves: list[tuple[int, int]] | None = None,
    size: int = 520,
) -> np.ndarray:
    size = max(240, int(size))
    image = np.full((size, size, 3), (119, 178, 204), dtype=np.uint8)
    margin = max(24, int(round(size * 0.08)))
    grid_size = board.shape[0] if board is not None else 15
    step = (size - margin * 2) / (grid_size - 1)

    for index in range(grid_size):
        pos = int(round(margin + index * step))
        cv2.line(image, (margin, pos), (size - margin, pos), (45, 38, 28), 1, cv2.LINE_AA)
        cv2.line(image, (pos, margin), (pos, size - margin), (45, 38, 28), 1, cv2.LINE_AA)

    for row, col in _star_points(grid_size):
        center = _point(row, col, margin, step)
        cv2.circle(image, center, max(2, int(round(step * 0.08))), (45, 38, 28), -1, cv2.LINE_AA)

    if candidate_moves:
        for row, col in candidate_moves:
            if _in_board(row, col, grid_size):
                cv2.circle(image, _point(row, col, margin, step), max(3, int(round(step * 0.14))), (0, 185, 255), 1, cv2.LINE_AA)

    if board is not None:
        radius = max(5, int(round(step * 0.36)))
        for row, col in np.argwhere((board == BLACK) | (board == WHITE)):
            center = _point(int(row), int(col), margin, step)
            if board[row, col] == BLACK:
                cv2.circle(image, center, radius, (18, 18, 18), -1, cv2.LINE_AA)
                cv2.circle(image, center, radius, (0, 0, 0), 1, cv2.LINE_AA)
            else:
                cv2.circle(image, center, radius, (244, 244, 238), -1, cv2.LINE_AA)
                cv2.circle(image, center, radius, (55, 55, 55), 1, cv2.LINE_AA)

    if observation is not None and board is not None and observation.shape == board.shape:
        for row, col in np.argwhere((observation != board) & (observation != UNKNOWN_STONE)):
            center = _point(int(row), int(col), margin, step)
            marker_radius = max(6, int(round(step * 0.43)))
            cv2.rectangle(
                image,
                (center[0] - marker_radius, center[1] - marker_radius),
                (center[0] + marker_radius, center[1] + marker_radius),
                (0, 0, 255),
                max(1, int(round(step * 0.06))),
                cv2.LINE_AA,
            )

    if recommended_move is not None and _in_board(recommended_move[0], recommended_move[1], grid_size):
        center = _point(recommended_move[0], recommended_move[1], margin, step)
        cv2.circle(image, center, max(7, int(round(step * 0.45))), (0, 220, 0), 2, cv2.LINE_AA)

    return image


def compose_detection_with_trusted_board(
    detection_image: np.ndarray,
    board: np.ndarray | None,
    observation: np.ndarray | None = None,
    recommended_move: tuple[int, int] | None = None,
    candidate_moves: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    if detection_image is None or board is None:
        return detection_image
    height = detection_image.shape[0]
    panel = render_trusted_board(
        board,
        observation=observation,
        recommended_move=recommended_move,
        candidate_moves=candidate_moves,
        size=height,
    )
    if panel.shape[0] != height:
        panel = cv2.resize(panel, (height, height), interpolation=cv2.INTER_AREA)
    separator = np.full((height, max(8, height // 60), 3), (28, 28, 28), dtype=np.uint8)
    return np.hstack([detection_image, separator, panel])


def _point(row: int, col: int, margin: int, step: float) -> tuple[int, int]:
    return (int(round(margin + col * step)), int(round(margin + row * step)))


def _in_board(row: int, col: int, grid_size: int) -> bool:
    return 0 <= row < grid_size and 0 <= col < grid_size


def _star_points(grid_size: int) -> list[tuple[int, int]]:
    if grid_size != 15:
        return []
    return [
        (3, 3),
        (3, 7),
        (3, 11),
        (7, 3),
        (7, 7),
        (7, 11),
        (11, 3),
        (11, 7),
        (11, 11),
    ]
