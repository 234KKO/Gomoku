from dataclasses import dataclass
import logging
from pathlib import Path

import cv2
import numpy as np

from wuziqi_detector.detector import detect_board, sample_board_state

from .manual_quad import load_board_quad
from .normalizer import BoardNormalizer
from .observation import BoardObservation, BoardStatePrediction
from .profile import BoardProfile, DEFAULT_BOARD_PROFILE_NAME, get_board_profile

EMPTY = 0
BLACK = 1
WHITE = 2
UNKNOWN = 3
STONE_FLOOD_MIN_OCCUPANCY_RATIO = 0.50
MIXED_STONE_FLOOD_MIN_OCCUPANCY_RATIO = 0.70

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CellEvidence:
    dark_ratio: float
    bright_ratio: float
    mean_value: float
    vivid_ratio: float
    vivid_core_ratio: float
    edge_ratio: float
    highlight_ratio: float = 0.0
    strong_highlight_ratio: float = 0.0
    highlight_peak: float = 0.0

    def to_stone(self, profile: BoardProfile | None = None) -> tuple[int, np.float32]:
        profile = profile or get_board_profile(DEFAULT_BOARD_PROFILE_NAME)
        # 优先判定明显的黑白子，避免动画/光标等鲜艳像素被误判为遮挡物
        if self.dark_ratio > profile.black_dark_ratio_threshold and self.mean_value < profile.black_mean_threshold:
            confidence = min(0.99, 0.70 + float(self.dark_ratio) * 0.35)
            return BLACK, np.float32(confidence)
        if (
            self.bright_ratio > profile.white_bright_ratio_threshold
            and self.dark_ratio < 0.20
            and self.mean_value > profile.white_mean_threshold
        ):
            confidence = min(0.99, 0.65 + float(self.bright_ratio) * 0.35)
            return WHITE, np.float32(confidence)
        if (
            profile.name == "qq_platform"
            and self.dark_ratio < 0.08
            and self.bright_ratio > 0.22
            and self.highlight_ratio > 0.40
            and self.strong_highlight_ratio > 0.34
            and self.highlight_peak > 232.0
            and self.mean_value > 175.0
        ):
            confidence = min(0.99, 0.72 + float(self.highlight_ratio) * 0.30)
            return WHITE, np.float32(confidence)

        # 仅当黑白子特征不明显时，才按遮挡物/边缘处理
        if self.vivid_ratio > 0.18 and self.vivid_core_ratio >= 0.08:
            return UNKNOWN, np.float32(0.0)
        if self.edge_ratio > 0.45:
            return UNKNOWN, np.float32(0.0)
        return EMPTY, np.float32(0.90)


class GridRuleSampler:
    def __init__(
        self,
        grid_size: int = 15,
        patch_radius_ratio: float = 0.34,
        obstruction_saturation: int = 130,
        profile: BoardProfile | None = None,
    ) -> None:
        self.profile = profile or get_board_profile(DEFAULT_BOARD_PROFILE_NAME)
        self.grid_size = int(grid_size if grid_size != 15 or profile is None else self.profile.grid_size)
        self.patch_radius_ratio = float(
            patch_radius_ratio if patch_radius_ratio != 0.34 or profile is None else self.profile.patch_radius_ratio
        )
        self.obstruction_saturation = int(
            obstruction_saturation if obstruction_saturation != 130 or profile is None else self.profile.obstruction_saturation
        )

    def sample(self, normalized_bgr: np.ndarray) -> BoardStatePrediction:
        stones = np.full((self.grid_size, self.grid_size), EMPTY, dtype=np.uint8)
        confidence = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        height, width = normalized_bgr.shape[:2]
        gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
        xs = np.linspace(0, width - 1, self.grid_size)
        ys = np.linspace(0, height - 1, self.grid_size)
        step = min(width, height) / max(1, self.grid_size - 1)
        radius = max(5, int(round(step * self.patch_radius_ratio)))

        for row, y in enumerate(ys):
            for col, x in enumerate(xs):
                evidence = self._cell_evidence(
                    normalized_bgr,
                    gray,
                    x=x,
                    y=y,
                    radius=radius,
                )
                stone, cell_confidence = evidence.to_stone(self.profile)
                stones[row, col] = stone
                confidence[row, col] = np.float32(cell_confidence)

        return BoardStatePrediction(
            stones=stones,
            confidence=confidence,
            class_probs=None,
            unknown_mask=(stones == UNKNOWN),
            source="calibrated_rule",
        )

    def _cell_evidence(
        self,
        image_bgr: np.ndarray,
        gray: np.ndarray,
        x: float,
        y: float,
        radius: int,
    ) -> CellEvidence:
        height, width = image_bgr.shape[:2]
        center_x = int(round(x))
        center_y = int(round(y))
        x0 = max(0, center_x - radius)
        x1 = min(width, center_x + radius + 1)
        y0 = max(0, center_y - radius)
        y1 = min(height, center_y + radius + 1)

        roi_bgr = image_bgr[y0:y1, x0:x1]
        gray_roi = gray[y0:y1, x0:x1]
        mask = np.zeros(gray_roi.shape, dtype=np.uint8)
        cv2.circle(
            mask,
            (center_x - x0, center_y - y0),
            int(radius),
            255,
            -1,
            cv2.LINE_AA,
        )
        mask_bool = mask > 0
        if roi_bgr.size == 0 or not np.any(mask_bool):
            return CellEvidence(0.0, 0.0, 255.0, 0.0, 0.0, 0.0)

        pixels = gray_roi[mask_bool]
        if pixels.size == 0:
            return CellEvidence(0.0, 0.0, 255.0, 0.0, 0.0, 0.0)

        dark_ratio = float(np.mean(pixels < 85))
        bright_ratio = float(np.mean(pixels > 225))

        return CellEvidence(
            dark_ratio=dark_ratio,
            bright_ratio=bright_ratio,
            mean_value=float(np.mean(pixels)),
            vivid_ratio=self._vivid_obstruction_ratio(roi_bgr, mask_bool),
            vivid_core_ratio=self._vivid_obstruction_core_ratio(roi_bgr, mask_bool),
            edge_ratio=self._edge_ratio(gray_roi, mask_bool),
            highlight_ratio=float(np.mean(pixels > 200)),
            strong_highlight_ratio=float(np.mean(pixels > 210)),
            highlight_peak=float(np.percentile(pixels, 85)),
        )

    def _vivid_obstruction_ratio(self, roi_bgr: np.ndarray, mask: np.ndarray) -> float:
        obstruction = self._vivid_obstruction_mask(roi_bgr, mask)
        if not np.any(mask):
            return 0.0
        return float(np.mean(obstruction[mask]))

    def _vivid_obstruction_core_ratio(self, roi_bgr: np.ndarray, mask: np.ndarray) -> float:
        obstruction = self._vivid_obstruction_mask(roi_bgr, mask)
        if not np.any(mask):
            return 0.0

        ys, xs = np.nonzero(mask)
        center_y = float(np.mean(ys))
        center_x = float(np.mean(xs))
        radius = max(1.0, min(float(np.max(xs) - np.min(xs)), float(np.max(ys) - np.min(ys))) / 2.0)
        yy, xx = np.indices(mask.shape)
        core_mask = mask & (((xx - center_x) ** 2 + (yy - center_y) ** 2) <= (radius * 0.45) ** 2)
        if not np.any(core_mask):
            return 0.0
        return float(np.mean(obstruction[core_mask]))

    def _vivid_obstruction_mask(self, roi_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if roi_bgr.size == 0 or not np.any(mask):
            return np.zeros(mask.shape, dtype=bool)

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        vivid = (
            (saturation > self.obstruction_saturation)
            & (value > 70)
        )
        board_like_hue = (hue >= 35) & (hue <= 95)
        return vivid & ~board_like_hue & mask

    def _edge_ratio(self, gray_roi: np.ndarray, mask: np.ndarray) -> float:
        if gray_roi.size == 0 or not np.any(mask):
            return 0.0

        edges = cv2.Canny(gray_roi, 40, 120)
        return float(np.mean(edges[mask] > 0))


class CalibratedRuleVision:
    def __init__(
        self,
        quad_path: str | Path | None = None,
        profile: BoardProfile | None = None,
        output_size: int = 512,
        sampler: GridRuleSampler | None = None,
    ) -> None:
        self.profile = profile or get_board_profile(DEFAULT_BOARD_PROFILE_NAME)
        self.quad_path = Path(quad_path) if quad_path is not None else self.profile.board_quad_path
        self.normalizer = BoardNormalizer(output_size=output_size)
        self.sampler = sampler if sampler is not None else GridRuleSampler(profile=self.profile)
        self._frame_id = 0
        self._locked_grid_result = None

    def reset_lock(self) -> None:
        self._locked_grid_result = None

    def observe(self, frame_bgr: np.ndarray) -> BoardObservation:
        self._frame_id += 1
        if not self.quad_path.exists():
            return BoardObservation.missing(
                frame_id=self._frame_id,
                source="calibrated_rule",
            )

        quad = load_board_quad(self.quad_path)
        try:
            grid_result = detect_board(frame_bgr, profile=self.profile)
        except TypeError:
            grid_result = detect_board(frame_bgr)
        if (
            grid_result.found
            and grid_result.stones is not None
            and self._grid_matches_saved_quad(grid_result, quad)
        ):
            self._locked_grid_result = grid_result
            return self._observation_from_grid_result(grid_result, quad)

        if (
            grid_result.found
            and grid_result.stones is not None
            and (
                not self._quad_fits_frame(quad, frame_bgr.shape)
                or self._saved_quad_is_stale_for_detected_grid(grid_result, quad)
            )
        ):
            self._locked_grid_result = grid_result
            return self._observation_from_grid_result(
                grid_result,
                self._quad_from_grid_result(grid_result),
            )

        if self._locked_grid_result is not None:
            sampled = self._observe_locked_grid(frame_bgr, quad)
            if sampled is not None:
                return sampled

        if not self._quad_fits_frame(quad, frame_bgr.shape):
            self._locked_grid_result = None
            logger.info(
                "calibrated rule skipped fallback because saved quad is outside current frame frame_shape=%s",
                frame_bgr.shape,
            )
            return BoardObservation.missing(
                frame_id=self._frame_id,
                source="calibrated_rule",
            )

        normalized = self.normalizer.normalize(frame_bgr, quad)
        prediction = self.sampler.sample(normalized)
        if (
            grid_result.found
            and grid_result.stones is not None
            and self._is_single_color_flood(prediction.stones)
            and not self._is_single_color_flood(grid_result.stones)
        ):
            self._locked_grid_result = grid_result
            return self._observation_from_grid_result(grid_result, self._quad_from_grid_result(grid_result))
        if self._is_implausible_stone_flood(prediction.stones):
            self._locked_grid_result = None
            logger.info(
                "calibrated rule skipped fallback because sampled board looks flooded known_count=%s black_count=%s white_count=%s",
                int(np.count_nonzero((prediction.stones == BLACK) | (prediction.stones == WHITE))),
                int(np.count_nonzero(prediction.stones == BLACK)),
                int(np.count_nonzero(prediction.stones == WHITE)),
            )
            return BoardObservation.missing(
                frame_id=self._frame_id,
                source="calibrated_rule",
            )
        self._locked_grid_result = None
        return BoardObservation(
            found=True,
            stones=prediction.stones.copy(),
            confidence=prediction.confidence.copy(),
            unknown_mask=prediction.unknown_mask.copy(),
            board_quad=quad.copy(),
            frame_id=self._frame_id,
            source="calibrated_rule",
            normalized_image=normalized,
            intersections=self._project_standard_intersections(quad),
            method="calibrated_rule",
        )

    def _observation_from_grid_result(self, grid_result, quad: np.ndarray) -> BoardObservation:
        confidence = np.ones(grid_result.stones.shape, dtype=np.float32)
        unknown_mask = grid_result.stones == UNKNOWN
        confidence[unknown_mask] = 0.0
        return BoardObservation(
            found=True,
            stones=grid_result.stones.copy(),
            confidence=confidence,
            unknown_mask=unknown_mask,
            board_quad=quad.copy(),
            frame_id=self._frame_id,
            source="calibrated_rule",
            debug_image=grid_result.debug_edges,
            intersections=grid_result.intersections.copy() if grid_result.intersections is not None else None,
            horizontal_lines=list(grid_result.horizontal_lines),
            vertical_lines=list(grid_result.vertical_lines),
            method="calibrated_rule_opencv_grid",
        )

    def _quad_fits_frame(self, quad: np.ndarray, frame_shape: tuple[int, ...]) -> bool:
        height, width = int(frame_shape[0]), int(frame_shape[1])
        points = np.asarray(quad, dtype=np.float32)
        if points.shape != (4, 2):
            return False
        return bool(
            np.all(points[:, 0] >= 0)
            and np.all(points[:, 1] >= 0)
            and np.all(points[:, 0] <= width - 1)
            and np.all(points[:, 1] <= height - 1)
        )

    def _quad_from_grid_result(self, grid_result) -> np.ndarray:
        intersections = np.asarray(grid_result.intersections, dtype=np.float32)
        return np.array(
            [
                intersections[0, 0],
                intersections[0, -1],
                intersections[-1, -1],
                intersections[-1, 0],
            ],
            dtype=np.float32,
        )

    def _saved_quad_is_stale_for_detected_grid(self, grid_result, quad: np.ndarray) -> bool:
        if grid_result.intersections is None:
            return False

        saved_bbox = self._quad_bbox(quad)
        detected_bbox = self._quad_bbox(self._quad_from_grid_result(grid_result))
        saved_area = self._bbox_area(saved_bbox)
        detected_area = self._bbox_area(detected_bbox)
        if saved_area <= 0.0 or detected_area <= 0.0:
            return False

        overlap_area = self._bbox_intersection_area(saved_bbox, detected_bbox)
        saved_overlap = overlap_area / saved_area
        area_ratio = saved_area / detected_area
        return bool(saved_overlap >= 0.70 and area_ratio <= 0.85)

    def _quad_bbox(self, quad: np.ndarray) -> tuple[float, float, float, float]:
        points = np.asarray(quad, dtype=np.float32)
        return (
            float(np.min(points[:, 0])),
            float(np.min(points[:, 1])),
            float(np.max(points[:, 0])),
            float(np.max(points[:, 1])),
        )

    def _bbox_area(self, bbox: tuple[float, float, float, float]) -> float:
        return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])

    def _bbox_intersection_area(
        self,
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        x0 = max(first[0], second[0])
        y0 = max(first[1], second[1])
        x1 = min(first[2], second[2])
        y1 = min(first[3], second[3])
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)

    def _grid_matches_saved_quad(self, grid_result, quad: np.ndarray) -> bool:
        if grid_result.intersections is None:
            return False
        intersections = np.asarray(grid_result.intersections, dtype=np.float32)
        if intersections.shape[0] < 15 or intersections.shape[1] < 15:
            return False

        detected = np.array(
            [
                intersections[0, 0],
                intersections[0, -1],
                intersections[-1, -1],
                intersections[-1, 0],
            ],
            dtype=np.float32,
        )
        expected = np.asarray(quad, dtype=np.float32)
        if expected.shape != (4, 2):
            return False

        side_lengths = [
            np.linalg.norm(expected[1] - expected[0]),
            np.linalg.norm(expected[2] - expected[1]),
            np.linalg.norm(expected[2] - expected[3]),
            np.linalg.norm(expected[3] - expected[0]),
        ]
        tolerance = max(12.0, min(side_lengths) * 0.20)
        return bool(np.max(np.linalg.norm(detected - expected, axis=1)) <= tolerance)

    def _observe_locked_grid(self, frame_bgr: np.ndarray, quad: np.ndarray) -> BoardObservation | None:
        locked = self._locked_grid_result
        if locked is None or not locked.found or locked.intersections is None:
            return None

        result = sample_board_state(frame_bgr, locked, profile=self.profile)
        if not result.found or result.stones is None:
            self._locked_grid_result = None
            return None

        stones = result.stones.copy()
        if self._is_single_color_flood(stones):
            self._locked_grid_result = None
            return None
        confidence = np.ones(stones.shape, dtype=np.float32)
        unknown_mask = stones == UNKNOWN
        confidence[unknown_mask] = 0.0
        return BoardObservation(
            found=True,
            stones=stones,
            confidence=confidence,
            unknown_mask=unknown_mask,
            board_quad=quad.copy(),
            frame_id=self._frame_id,
            source="calibrated_rule",
            intersections=locked.intersections.copy(),
            horizontal_lines=list(locked.horizontal_lines),
            vertical_lines=list(locked.vertical_lines),
            method="calibrated_rule_locked_grid",
        )

    def _is_single_color_flood(self, stones: np.ndarray) -> bool:
        known_mask = (stones == BLACK) | (stones == WHITE)
        non_empty = stones[known_mask]
        minimum = max(12, int(stones.size * STONE_FLOOD_MIN_OCCUPANCY_RATIO))
        if non_empty.size < minimum:
            return False
        return bool(np.all(non_empty == non_empty[0]))

    def _is_implausible_stone_flood(self, stones: np.ndarray) -> bool:
        known_count = int(np.count_nonzero((stones == BLACK) | (stones == WHITE)))
        minimum = max(12, int(stones.size * MIXED_STONE_FLOOD_MIN_OCCUPANCY_RATIO))
        return known_count >= minimum

    def _project_standard_intersections(self, quad: np.ndarray) -> np.ndarray:
        source = np.array(
            [
                [0, 0],
                [self.normalizer.output_size - 1, 0],
                [self.normalizer.output_size - 1, self.normalizer.output_size - 1],
                [0, self.normalizer.output_size - 1],
            ],
            dtype=np.float32,
        )
        target = np.asarray(quad, dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(source, target)
        points = self.normalizer.standard_intersections().reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(points, matrix)
        return projected.reshape(15, 15, 2).astype(np.float32, copy=False)
