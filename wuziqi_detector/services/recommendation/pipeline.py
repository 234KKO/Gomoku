from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from wuziqi_detector.domain.model import RecommendationResult
from wuziqi_detector.engine import (
    MATCH_BUDGET_MS,
    EngineSettings,
    apply_engine_settings_to_config_file,
)
from wuziqi_detector.game_logic import BLACK, TacticalRecommendation, tactical_recommendation
from wuziqi_detector.services.recommendation.poison_guard import (
    move_is_poisoned,
    select_non_poisoned_engine_move,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecommendationThinkMode:
    key: str = "balanced"
    label: str = "稳健战斗"
    engine_timeout_ms: int = 7000
    total_budget_ms: int = 18000
    poison_style: str = "adaptive"
    max_poison_candidates: int = 3
    allow_expanded_poison_check: bool = True


DEFAULT_RECOMMENDATION_THINK_MODE = RecommendationThinkMode()


EngineFactory = Callable[[str | None], Any | None]
RecommendationSourceText = Callable[[str, str | None], str]
TacticalRecommendationFn = Callable[[np.ndarray, tuple[int, int] | None, int, float | None], TacticalRecommendation]


def _is_empty_board_point(board, move: tuple[int, int] | None) -> bool:
    if move is None:
        return False
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == 0


def _no_opening_book_move(_board, _own_color, _move_history) -> tuple[int, int] | None:
    return None


def _anti_book_never_blocks(_move_history, _move: tuple[int, int] | None) -> bool:
    return False


def _default_recommendation_source_text(status: str, engine_source: str | None) -> str:
    if status == "engine" and engine_source is not None:
        return engine_source
    return status


@dataclass(frozen=True)
class RecommendationContext:
    board: np.ndarray
    own_color: int
    engine_path: str | None
    settings: EngineSettings
    move_history: Any
    engine_factory: EngineFactory
    match_time_used_ms: int
    think_mode: Any = DEFAULT_RECOMMENDATION_THINK_MODE
    recommendation_source_text: RecommendationSourceText = _default_recommendation_source_text
    tactical_recommendation: TacticalRecommendationFn = tactical_recommendation
    opening_book_move: Callable[[np.ndarray, int, Any], tuple[int, int] | None] = _no_opening_book_move
    is_empty_board_point: Callable[[np.ndarray, tuple[int, int] | None], bool] = _is_empty_board_point
    anti_book_blocks_move: Callable[[Any, tuple[int, int] | None], bool] = _anti_book_never_blocks
    apply_engine_settings: Callable[[str | Path, EngineSettings], Path | None] = apply_engine_settings_to_config_file
    select_non_poisoned_engine_move: Callable[..., tuple[int, int] | None] = select_non_poisoned_engine_move
    move_is_poisoned: Callable[..., bool] = move_is_poisoned


def _engine_source_text(engine_path: str | None) -> str:
    if engine_path is None:
        return "引擎"
    return f"引擎：{Path(engine_path).name}"


def compute_recommendation(context: RecommendationContext) -> RecommendationResult:
    board = context.board
    own_color = context.own_color
    engine_path = context.engine_path
    settings = context.settings
    move_history = context.move_history
    think_mode = context.think_mode
    deadline = time.perf_counter() + think_mode.total_budget_ms / 1000

    if own_color == BLACK and not np.any(board):
        center = (board.shape[0] // 2, board.shape[1] // 2)
        return RecommendationResult(
            move=center,
            source="opening_center",
            status="opening_center",
            urgent_moves=[],
            engine_move=center,
            candidates=[],
            analysis=None,
        )

    if think_mode.poison_style != "none":
        pre_guard = context.tactical_recommendation(board, None, own_color, deadline)
        if pre_guard.status != "fallback":
            source = context.recommendation_source_text(pre_guard.status, None)
            return RecommendationResult(
                move=pre_guard.move,
                source=source,
                status=pre_guard.status,
                urgent_moves=pre_guard.urgent_moves,
                engine_move=pre_guard.engine_move,
                candidates=[],
                analysis=None,
            )

    if think_mode.poison_style != "none":
        opening_move = context.opening_book_move(board, own_color, move_history)
        if opening_move is not None:
            source = context.recommendation_source_text("opening_book", None)
            return RecommendationResult(
                move=opening_move,
                source=source,
                status="opening_book",
                urgent_moves=[],
                engine_move=opening_move,
                candidates=[],
                analysis=None,
            )

    engine_move = None
    engine_source = None
    candidates: list[tuple[int, int]] = []
    analysis = None
    engine = context.engine_factory(engine_path)
    if engine is not None:
        try:
            config_path = context.apply_engine_settings(engine_path, settings) if engine_path is not None else None
            if config_path is not None:
                logger.info("engine config updated path=%s settings=%s", config_path, settings)
            poison_reserve_ms = max(0, think_mode.total_budget_ms - think_mode.engine_timeout_ms)
            remaining_ms = int((deadline - time.perf_counter()) * 1000) - poison_reserve_ms
            engine_timeout_ms = max(1000, min(think_mode.engine_timeout_ms, remaining_ms))
            time_left_ms = max(engine_timeout_ms + 5000, MATCH_BUDGET_MS - context.match_time_used_ms)
            analysis = engine.analyze(
                board,
                own_color=own_color,
                settings=settings,
                timeout_ms=engine_timeout_ms,
                move_history=move_history,
                time_left_ms=time_left_ms,
            )
            engine_move = analysis.move
            candidates = analysis.candidates
            if think_mode.poison_style not in {"light", "none"}:
                engine_move = context.select_non_poisoned_engine_move(
                    board,
                    own_color,
                    engine,
                    settings,
                    engine_move,
                    candidates,
                    move_history,
                    deadline,
                    max_poison_candidates=think_mode.max_poison_candidates,
                    allow_expanded_poison_check=think_mode.allow_expanded_poison_check,
                    match_time_used_ms=context.match_time_used_ms,
                )
            if engine_move is not None:
                engine_source = _engine_source_text(engine_path)
        except RuntimeError as exc:
            logger.exception("engine recommendation failed: %s", exc)

    if think_mode.poison_style in {"light", "none"} and context.is_empty_board_point(board, engine_move):
        recommendation = TacticalRecommendation(
            move=engine_move,
            status="engine",
            urgent_moves=[],
            engine_move=engine_move,
        )
    else:
        recommendation = context.tactical_recommendation(board, engine_move, own_color, deadline)
    final_move = recommendation.move
    if context.anti_book_blocks_move(move_history, final_move):
        logger.info("anti_book rejected final_move=%s", final_move)
        if (
            engine_move is not None
            and engine_move != final_move
            and context.is_empty_board_point(board, engine_move)
            and not context.anti_book_blocks_move(move_history, engine_move)
        ):
            final_move = engine_move
        else:
            final_move = None
    if (
        think_mode.poison_style not in {"light", "none"}
        and engine is not None
        and engine_move is not None
        and final_move is not None
        and final_move != engine_move
        and context.move_is_poisoned(
            board,
            own_color,
            engine,
            settings,
            final_move,
            move_history,
            deadline,
            "final_poison_check",
            match_time_used_ms=context.match_time_used_ms,
        )
    ):
        logger.info("final_poison_check reverted final_move=%s to engine_move=%s", final_move, engine_move)
        final_move = engine_move
    source = context.recommendation_source_text(recommendation.status, engine_source)
    return RecommendationResult(
        move=final_move,
        source=source,
        status=recommendation.status,
        urgent_moves=recommendation.urgent_moves,
        engine_move=recommendation.engine_move,
        candidates=candidates,
        analysis=analysis,
    )
