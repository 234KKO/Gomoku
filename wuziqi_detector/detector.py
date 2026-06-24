from dataclasses import dataclass
import logging

import cv2
import numpy as np

from wuziqi_detector.vision.profile import BoardProfile, DEFAULT_BOARD_PROFILE_NAME, get_board_profile

logger = logging.getLogger(__name__)

UNKNOWN_STONE = 3


@dataclass(frozen=True)
class BoardDetectionResult:
    found: bool
    horizontal_lines: list[float]
    vertical_lines: list[float]
    intersections: np.ndarray | None
    debug_edges: np.ndarray | None = None
    method: str = ""
    stones: np.ndarray | None = None
    confidence: np.ndarray | None = None
    unknown_mask: np.ndarray | None = None


def _cluster_positions(values: list[float], tolerance: float) -> list[float]:
    if not values:
        return []

    clusters: list[list[float]] = []
    for value in sorted(values):
        if not clusters or abs(value - np.mean(clusters[-1])) > tolerance:
            clusters.append([value])
        else:
            clusters[-1].append(value)

    return [float(np.mean(cluster)) for cluster in clusters]


def _select_regular_grid(candidates: list[float], expected_count: int = 15) -> list[float]:
    if len(candidates) < expected_count:
        return []

    values = np.array(sorted(candidates), dtype=np.float32)
    best: np.ndarray | None = None
    best_error = float("inf")

    for start_index in range(0, len(values) - expected_count + 1):
        for end_index in range(start_index + expected_count - 1, len(values)):
            start = float(values[start_index])
            end = float(values[end_index])
            step = (end - start) / (expected_count - 1)
            if step < 8:
                continue

            ideal = np.linspace(start, end, expected_count)
            tolerance = max(3.0, step * 0.16)
            matched: list[float] = []
            used_indexes: set[int] = set()

            for target in ideal:
                distances = np.abs(values - target)
                order = np.argsort(distances)
                nearest = None
                for candidate_index in order:
                    candidate_index = int(candidate_index)
                    if candidate_index not in used_indexes:
                        nearest = candidate_index
                        break
                if nearest is None or distances[nearest] > tolerance:
                    matched = []
                    break

                used_indexes.add(nearest)
                matched.append(float(values[nearest]))

            if len(matched) != expected_count:
                continue

            matched_values = np.array(matched, dtype=np.float32)
            spacing = np.diff(matched_values)
            if float(np.min(spacing)) < step * 0.72 or float(np.max(spacing)) > step * 1.28:
                continue

            error = float(np.mean(np.abs(matched_values - ideal)) / step)
            if error < best_error:
                best_error = error
                best = matched_values

    if best is None or best_error > 0.08:
        return []

    return [float(v) for v in best]


def _projection_candidates(mask: np.ndarray, axis: int, ratio: float) -> list[float]:
    projection = mask.sum(axis=axis)
    if projection.size == 0 or projection.max() <= 0:
        return []

    threshold = projection.max() * ratio
    indexes = np.where(projection >= threshold)[0]
    clusters: list[list[int]] = []
    for index in indexes:
        if not clusters or index - clusters[-1][-1] > 3:
            clusters.append([int(index)])
        else:
            clusters[-1].append(int(index))

    return [float(np.mean(cluster)) for cluster in clusters]


def _projection_grid(mask: np.ndarray, grid_size: int) -> tuple[list[float], list[float]]:
    for ratio in (0.22, 0.20, 0.18, 0.16, 0.14, 0.12, 0.10, 0.08):
        horizontal_candidates = _projection_candidates(mask, axis=1, ratio=ratio)
        vertical_candidates = _projection_candidates(mask, axis=0, ratio=ratio)
        horizontal = _select_regular_grid(horizontal_candidates, grid_size)
        vertical = _select_regular_grid(vertical_candidates, grid_size)
        logger.debug(
            "projection ratio=%.2f horizontal_candidates=%s vertical_candidates=%s selected_h=%s selected_v=%s",
            ratio,
            [round(v, 2) for v in horizontal_candidates],
            [round(v, 2) for v in vertical_candidates],
            [round(v, 2) for v in horizontal],
            [round(v, 2) for v in vertical],
        )
        if len(horizontal) == grid_size and len(vertical) == grid_size:
            return horizontal, vertical
    return [], []


def _detect_by_projection(gray: np.ndarray, grid_size: int) -> tuple[list[float], list[float]]:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    thresholds = [45, 55, 65, 80, 95, 110]
    thresholds.extend(int(np.percentile(blurred, percentile)) for percentile in (3, 5, 8, 10, 12))

    for threshold in sorted(set(thresholds)):
        dark_mask = (blurred <= threshold).astype(np.uint8)
        logger.debug("projection threshold=%s dark_pixels=%s", threshold, int(dark_mask.sum()))
        horizontal, vertical = _projection_grid(dark_mask, grid_size)
        if len(horizontal) == grid_size and len(vertical) == grid_size:
            logger.debug("projection success threshold=%s", threshold)
            return horizontal, vertical

    return [], []


def _intersections(horizontal_lines: list[float], vertical_lines: list[float]) -> np.ndarray:
    return np.array(
        [[[x, y] for x in vertical_lines] for y in horizontal_lines],
        dtype=np.float32,
    )


def _estimate_grid_step(horizontal_lines: list[float], vertical_lines: list[float]) -> float:
    spacings: list[float] = []
    if len(horizontal_lines) > 1:
        spacings.extend(np.diff(np.array(horizontal_lines, dtype=np.float32)).tolist())
    if len(vertical_lines) > 1:
        spacings.extend(np.diff(np.array(vertical_lines, dtype=np.float32)).tolist())
    if not spacings:
        return 20.0
    return float(np.median(spacings))


def _classify_stone(gray_roi: np.ndarray, circle_mask: np.ndarray, profile: BoardProfile) -> int:
    pixels = gray_roi[circle_mask > 0]
    if pixels.size == 0:
        return 0

    dark_ratio = float(np.mean(pixels < 85))
    bright_ratio = float(np.mean(pixels > 225))
    highlight_ratio = float(np.mean(pixels > 200))
    strong_highlight_ratio = float(np.mean(pixels > 210))
    highlight_peak = float(np.percentile(pixels, 85))
    mean_value = float(np.mean(pixels))

    if dark_ratio > profile.black_dark_ratio_threshold and mean_value < profile.black_mean_threshold:
        return 1
    if (
        bright_ratio > profile.white_bright_ratio_threshold
        and dark_ratio < 0.20
        and mean_value > profile.white_mean_threshold
    ):
        return 2
    if (
        profile.name == "qq_platform"
        and dark_ratio < 0.08
        and bright_ratio > 0.22
        and highlight_ratio > 0.40
        and strong_highlight_ratio > 0.34
        and highlight_peak > 232.0
        and mean_value > 175.0
    ):
        return 2
    return 0


def _has_colored_obstruction(bgr_roi: np.ndarray, circle_mask: np.ndarray, profile: BoardProfile) -> bool:
    mask_bool = circle_mask > 0
    pixels = bgr_roi[mask_bool]
    if pixels.size == 0:
        return False

    hsv_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    hue = hsv_roi[:, :, 0]
    saturation = hsv_roi[:, :, 1]
    value = hsv_roi[:, :, 2]

    vivid = (saturation > profile.obstruction_saturation) & (value > 70) & (value < 245)
    board_or_grid_hue = (hue >= 85) & (hue <= 115)
    obstruction = vivid & ~board_or_grid_hue & mask_bool
    if float(np.mean(obstruction[mask_bool])) <= 0.18:
        return False

    ys, xs = np.nonzero(mask_bool)
    center_y = float(np.mean(ys))
    center_x = float(np.mean(xs))
    radius = max(1.0, min(float(np.max(xs) - np.min(xs)), float(np.max(ys) - np.min(ys))) / 2.0)
    yy, xx = np.indices(mask_bool.shape)
    core_mask = mask_bool & (((xx - center_x) ** 2 + (yy - center_y) ** 2) <= (radius * 0.45) ** 2)
    if np.any(core_mask) and float(np.mean(obstruction[core_mask])) < 0.08:
        return False
    return True


def _detect_stones(
    image: np.ndarray,
    intersections: np.ndarray,
    horizontal_lines: list[float],
    vertical_lines: list[float],
    profile: BoardProfile,
) -> np.ndarray:
    grid_size = intersections.shape[0]
    stones = np.zeros((grid_size, grid_size), dtype=np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    color_image = image if image.ndim == 3 else None
    step = _estimate_grid_step(horizontal_lines, vertical_lines)
    radius = max(6, int(round(step * profile.patch_radius_ratio)))
    height, width = gray.shape[:2]

    for row in range(grid_size):
        for col in range(grid_size):
            x, y = intersections[row, col]
            center_x = int(round(float(x)))
            center_y = int(round(float(y)))
            left = max(0, center_x - radius)
            right = min(width, center_x + radius + 1)
            top = max(0, center_y - radius)
            bottom = min(height, center_y + radius + 1)
            if right <= left or bottom <= top:
                continue

            roi = gray[top:bottom, left:right]
            mask = np.zeros(roi.shape, dtype=np.uint8)
            cv2.circle(mask, (center_x - left, center_y - top), radius, 255, -1, cv2.LINE_AA)
            stone = _classify_stone(roi, mask, profile)
            if stone == 0 and color_image is not None:
                color_roi = color_image[top:bottom, left:right]
                if _has_colored_obstruction(color_roi, mask, profile):
                    stone = UNKNOWN_STONE
            stones[row, col] = stone

    black_positions = np.argwhere(stones == 1).tolist()
    white_positions = np.argwhere(stones == 2).tolist()
    logger.debug(
        "stones detected black_count=%s white_count=%s black_positions=%s white_positions=%s radius=%s",
        len(black_positions),
        len(white_positions),
        black_positions,
        white_positions,
        radius,
    )
    return stones


def _detect_by_hough(gray: np.ndarray, grid_size: int) -> tuple[list[float], list[float], np.ndarray | None]:
    gray = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120, apertureSize=3)

    min_dim = min(gray.shape[:2])
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(50, min_dim // 8),
        minLineLength=max(40, int(min_dim * 0.45)),
        maxLineGap=max(8, int(min_dim * 0.03)),
    )

    if lines is None:
        logger.debug("hough found no lines")
        return [], [], edges

    horizontal: list[float] = []
    vertical: list[float] = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = [float(v) for v in line]
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 1 and abs(dy) < 1:
            continue

        angle = abs(np.degrees(np.arctan2(dy, dx)))
        angle = min(angle, 180 - angle)
        if angle <= 12:
            horizontal.append((y1 + y2) / 2)
        elif angle >= 78:
            vertical.append((x1 + x2) / 2)

    tolerance = max(4.0, min_dim / 120)
    horizontal_lines = _select_regular_grid(_cluster_positions(horizontal, tolerance), grid_size)
    vertical_lines = _select_regular_grid(_cluster_positions(vertical, tolerance), grid_size)
    logger.debug(
        "hough selected_h=%s selected_v=%s raw_h=%s raw_v=%s",
        [round(v, 2) for v in horizontal_lines],
        [round(v, 2) for v in vertical_lines],
        len(horizontal),
        len(vertical),
    )
    return horizontal_lines, vertical_lines, edges


def detect_board(
    image: np.ndarray,
    grid_size: int | None = None,
    profile: BoardProfile | None = None,
) -> BoardDetectionResult:
    profile = profile or get_board_profile(DEFAULT_BOARD_PROFILE_NAME)
    grid_size = profile.grid_size if grid_size is None else int(grid_size)
    if image is None or image.size == 0:
        logger.debug("detect_board empty image")
        return BoardDetectionResult(False, [], [], np.empty((0, 0, 2), dtype=np.float32), method="empty")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    logger.debug("detect_board image_shape=%s grid_size=%s", image.shape, grid_size)
    horizontal_lines, vertical_lines = _detect_by_projection(gray, grid_size)
    debug_edges = None
    method = "projection"
    if len(horizontal_lines) != grid_size or len(vertical_lines) != grid_size:
        logger.debug("projection incomplete; falling back to hough")
        horizontal_lines, vertical_lines, debug_edges = _detect_by_hough(gray, grid_size)
        method = "hough"

    found = len(horizontal_lines) == grid_size and len(vertical_lines) == grid_size
    logger.debug(
        "detect_board result found=%s method=%s horizontal=%s vertical=%s",
        found,
        method,
        [round(v, 2) for v in horizontal_lines],
        [round(v, 2) for v in vertical_lines],
    )
    if not found:
        return BoardDetectionResult(
            False,
            horizontal_lines,
            vertical_lines,
            np.empty((0, 0, 2), dtype=np.float32),
            debug_edges,
            method,
        )

    intersections = _intersections(horizontal_lines, vertical_lines)
    stones = _detect_stones(image, intersections, horizontal_lines, vertical_lines, profile)
    return BoardDetectionResult(
        True,
        horizontal_lines,
        vertical_lines,
        intersections,
        debug_edges,
        method,
        stones,
    )


def sample_board_state(
    image: np.ndarray,
    locked_result: BoardDetectionResult,
    profile: BoardProfile | None = None,
) -> BoardDetectionResult:
    profile = profile or get_board_profile(DEFAULT_BOARD_PROFILE_NAME)
    if image is None or image.size == 0:
        logger.debug("sample_board_state empty image")
        return BoardDetectionResult(False, [], [], np.empty((0, 0, 2), dtype=np.float32), method="sampled_empty")
    if not locked_result.found or locked_result.intersections.size == 0:
        logger.debug("sample_board_state invalid locked result")
        return BoardDetectionResult(False, [], [], np.empty((0, 0, 2), dtype=np.float32), method="sampled_invalid")
    height, width = image.shape[:2]
    xs = locked_result.intersections[:, :, 0]
    ys = locked_result.intersections[:, :, 1]
    if (
        float(np.min(xs)) < 0
        or float(np.max(xs)) >= width
        or float(np.min(ys)) < 0
        or float(np.max(ys)) >= height
    ):
        logger.debug(
            "sample_board_state locked grid outside current frame frame_shape=%s x_range=(%.1f, %.1f) y_range=(%.1f, %.1f)",
            image.shape,
            float(np.min(xs)),
            float(np.max(xs)),
            float(np.min(ys)),
            float(np.max(ys)),
        )
        return BoardDetectionResult(
            False,
            list(locked_result.horizontal_lines),
            list(locked_result.vertical_lines),
            np.empty((0, 0, 2), dtype=np.float32),
            locked_result.debug_edges,
            "sampled_out_of_bounds",
        )

    stones = _detect_stones(
        image,
        locked_result.intersections,
        locked_result.horizontal_lines,
        locked_result.vertical_lines,
        profile,
    )
    confidence = np.ones(stones.shape, dtype=np.float32)
    unknown_mask = stones == UNKNOWN_STONE
    confidence[unknown_mask] = 0.0
    return BoardDetectionResult(
        True,
        list(locked_result.horizontal_lines),
        list(locked_result.vertical_lines),
        locked_result.intersections.copy(),
        locked_result.debug_edges,
        "sampled",
        stones,
        confidence,
        unknown_mask,
    )


def draw_detection(
    image: np.ndarray,
    result: BoardDetectionResult,
    recommended_move: tuple[int, int] | None = None,
    candidate_moves: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    output = image.copy()

    h, w = output.shape[:2]
    line_color = (38, 170, 75) if result.found else (0, 165, 255)
    for y in result.horizontal_lines:
        cv2.line(output, (0, int(round(y))), (w - 1, int(round(y))), line_color, 2)
    for x in result.vertical_lines:
        cv2.line(output, (int(round(x)), 0), (int(round(x)), h - 1), line_color, 2)

    if not result.found:
        return output

    if result.intersections is None:
        return output

    for point in result.intersections.reshape(-1, 2):
        cv2.circle(output, tuple(np.round(point).astype(int)), 4, (0, 0, 255), -1, cv2.LINE_AA)

    if result.stones is not None:
        step = _estimate_grid_step(result.horizontal_lines, result.vertical_lines)
        radius = max(8, int(round(step * 0.28)))
        known_stones = (result.stones == 1) | (result.stones == 2)
        for row, col in np.argwhere(known_stones):
            center = tuple(np.round(result.intersections[row, col]).astype(int))
            color = (255, 255, 0) if result.stones[row, col] == 1 else (255, 0, 255)
            cv2.circle(output, center, radius, color, 3, cv2.LINE_AA)

    step = _estimate_grid_step(result.horizontal_lines, result.vertical_lines)
    marker_radius = max(10, int(round(step * 0.32)))

    if candidate_moves:
        for rank, move in enumerate(candidate_moves[1:6], start=2):
            row, col = move
            if move == recommended_move:
                continue
            if 0 <= row < result.intersections.shape[0] and 0 <= col < result.intersections.shape[1]:
                center = tuple(np.round(result.intersections[row, col]).astype(int))
                small_r = max(6, marker_radius - 4)
                cv2.circle(output, center, small_r, (0, 180, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    output,
                    str(rank),
                    (center[0] - 5, center[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 180, 255),
                    1,
                    cv2.LINE_AA,
                )

    if recommended_move is not None:
        row, col = recommended_move
        if 0 <= row < result.intersections.shape[0] and 0 <= col < result.intersections.shape[1]:
            center = tuple(np.round(result.intersections[row, col]).astype(int))
            cv2.circle(output, center, marker_radius, (255, 80, 0), 4, cv2.LINE_AA)
            cv2.drawMarker(
                output,
                center,
                (255, 80, 0),
                markerType=cv2.MARKER_CROSS,
                markerSize=marker_radius * 2,
                thickness=3,
                line_type=cv2.LINE_AA,
            )

    return output
