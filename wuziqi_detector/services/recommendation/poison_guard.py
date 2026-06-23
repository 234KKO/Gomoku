from __future__ import annotations

import logging
import time
from importlib import import_module
from typing import Callable

import numpy as np

from wuziqi_detector.game_logic import opponent_color

logger = logging.getLogger(__name__)

TwoPlyCandidateResult = Callable[..., tuple[int | None, int | None]]


def _app_helpers():
    return import_module("app")


def _expanded_poison_check_candidates(board, excluded_moves):
    app_helpers = _app_helpers()
    occupied = np.argwhere(board != 0)
    if occupied.size == 0:
        return []

    candidates: set[tuple[int, int]] = set()
    for row, col in occupied:
        row = int(row)
        col = int(col)
        for delta_row in range(-2, 3):
            for delta_col in range(-2, 3):
                next_row = row + delta_row
                next_col = col + delta_col
                if 0 <= next_row < board.shape[0] and 0 <= next_col < board.shape[1]:
                    move = (next_row, next_col)
                    if board[move] == 0 and move not in excluded_moves:
                        candidates.add(move)

    center = (board.shape[0] // 2, board.shape[1] // 2)

    def score(move):
        row, col = move
        return (
            (row - center[0]) ** 2 + (col - center[1]) ** 2,
            row * board.shape[1] + col,
        )

    return sorted(candidates, key=score)[: app_helpers.MAX_EXPANDED_POISON_CHECK_CANDIDATES]


def _ordered_poison_check_candidates(board, engine_move, candidates, max_candidates):
    ordered: list[tuple[int, int]] = []
    for move in [engine_move, *(candidates or [])]:
        if move is None or move in ordered:
            continue
        row, col = move
        if 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == 0:
            ordered.append(move)
        if len(ordered) >= max_candidates:
            break
    return ordered


def _limit_moves(moves, limit):
    if limit is None:
        return moves
    return moves[: max(0, limit)]


def two_ply_candidate_result(
    simulated,
    own_color,
    opponent,
    engine,
    settings,
    candidate,
    simulated_history,
    opponent_analysis,
    deadline,
    log_prefix,
    self_check_timeout_ms,
    *,
    match_time_used_ms,
) -> tuple[int | None, int | None]:
    app_helpers = _app_helpers()
    opponent_reply = app_helpers._analysis_best_move(opponent_analysis)
    if not app_helpers._is_empty_board_point(simulated, opponent_reply):
        return None, None

    remaining_ms = int((deadline - time.perf_counter()) * 1000)
    if remaining_ms < app_helpers.MIN_POISON_CHECK_TIMEOUT_MS:
        logger.info(
            "%s two_ply skipped candidate=%s opponent_reply=%s remaining_ms=%s",
            log_prefix,
            candidate,
            opponent_reply,
            remaining_ms,
        )
        return None, None

    check_timeout_ms = min(self_check_timeout_ms, remaining_ms)
    reply_board = simulated.copy()
    reply_board[opponent_reply] = opponent
    reply_history = app_helpers._append_move_history(simulated_history, opponent_reply, opponent)
    own_analysis = engine.analyze(
        reply_board,
        own_color=own_color,
        settings=settings,
        timeout_ms=check_timeout_ms,
        move_history=reply_history,
        time_left_ms=max(check_timeout_ms + 1000, app_helpers.MATCH_BUDGET_MS - match_time_used_ms),
    )
    score = app_helpers._analysis_eval_score(own_analysis)
    if not app_helpers._analysis_shows_forced_loss(own_analysis):
        return None, score

    distance = app_helpers._forced_loss_distance(own_analysis)
    logger.info(
        "%s rejected two_ply candidate=%s opponent_reply=%s own_eval=%s",
        log_prefix,
        candidate,
        opponent_reply,
        app_helpers._latest_eval_text(own_analysis),
    )
    return distance if distance is not None else 0, score


def select_non_poisoned_engine_move(
    board,
    own_color,
    engine,
    settings,
    engine_move,
    candidates,
    move_history,
    deadline,
    max_poison_candidates=None,
    allow_expanded_poison_check=True,
    *,
    match_time_used_ms,
    two_ply_candidate_result: TwoPlyCandidateResult = two_ply_candidate_result,
):
    app_helpers = _app_helpers()
    if max_poison_candidates is None:
        max_poison_candidates = app_helpers.MAX_POISON_CHECK_CANDIDATES
    ordered_candidates = _limit_moves(
        _ordered_poison_check_candidates(
            board,
            engine_move,
            candidates,
            app_helpers.MAX_POISON_CHECK_CANDIDATES,
        ),
        max_poison_candidates,
    )
    if not ordered_candidates:
        return engine_move
    anti_blocked_candidates = [
        candidate for candidate in ordered_candidates if app_helpers._anti_book_blocks_move(move_history, candidate)
    ]
    if anti_blocked_candidates:
        logger.info(
            "anti_book rejected engine candidates=%s",
            sorted(anti_blocked_candidates),
        )
        ordered_candidates = [
            candidate for candidate in ordered_candidates if candidate not in anti_blocked_candidates
        ]
        if not ordered_candidates:
            return None if engine_move in anti_blocked_candidates else engine_move

    opponent = opponent_color(own_color)
    rejected_candidates: set[tuple[int, int]] = set()
    survival_candidates: list[tuple[tuple[int, int], int]] = []
    safe_candidates: list[tuple[tuple[int, int], int | None, int]] = []
    checked_candidates: set[tuple[int, int]] = set()

    for candidate_index, candidate in enumerate(ordered_candidates):
        checked_candidates.add(candidate)
        remaining_ms = int((deadline - time.perf_counter()) * 1000)
        if remaining_ms < app_helpers.MIN_POISON_CHECK_TIMEOUT_MS:
            logger.info("poison_check skipped candidate=%s remaining_ms=%s", candidate, remaining_ms)
            safe_choice = app_helpers._best_safe_candidate(safe_candidates)
            if safe_choice is not None:
                return safe_choice[0]
            survival_move = app_helpers._longest_survival_move(survival_candidates)
            if survival_move is not None:
                return survival_move
            return None if engine_move in rejected_candidates else engine_move

        check_timeout_ms = min(app_helpers.POISON_CHECK_TIMEOUT_MS, remaining_ms)
        simulated = board.copy()
        simulated[candidate] = own_color
        simulated_history = app_helpers._append_move_history(move_history, candidate, own_color)
        opponent_analysis = engine.analyze(
            simulated,
            own_color=opponent,
            settings=settings,
            timeout_ms=check_timeout_ms,
            move_history=simulated_history,
            time_left_ms=max(check_timeout_ms + 1000, app_helpers.MATCH_BUDGET_MS - match_time_used_ms),
        )
        if app_helpers._analysis_shows_forced_mate(opponent_analysis):
            logger.info(
                "poison_check rejected candidate=%s opponent_move=%s opponent_eval=%s",
                candidate,
                opponent_analysis.move,
                app_helpers._latest_eval_text(opponent_analysis),
            )
            rejected_candidates.add(candidate)
            distance = app_helpers._forced_mate_distance(opponent_analysis)
            if distance is not None:
                survival_candidates.append((candidate, distance))
            continue

        distance, score = two_ply_candidate_result(
            simulated,
            own_color,
            opponent,
            engine,
            settings,
            candidate,
            simulated_history,
            opponent_analysis,
            deadline,
            "poison_check",
            app_helpers.SELF_CHECK_TIMEOUT_MS,
            match_time_used_ms=match_time_used_ms,
        )
        if distance is not None:
            rejected_candidates.add(candidate)
            survival_candidates.append((candidate, distance))
            continue

        safe_candidates.append((candidate, score, candidate_index))
        if (
            candidate_index + 1 >= app_helpers.FAST_POISON_CHECK_CANDIDATES
            and (score is None or score >= app_helpers.FAST_POISON_CHECK_MIN_SCORE)
        ):
            safe_choice = app_helpers._best_safe_candidate(safe_candidates)
            if safe_choice is not None:
                return safe_choice[0]

    safe_choice = app_helpers._best_safe_candidate(safe_candidates)
    if safe_choice is not None:
        safe_move, safe_score, _safe_index = safe_choice
        if safe_move != engine_move:
            logger.info(
                "poison_check replaced engine_move=%s safe_candidate=%s two_ply_score=%s",
                engine_move,
                safe_move,
                safe_score,
            )
        return safe_move

    expanded_candidates = []
    if allow_expanded_poison_check:
        expanded_candidates = [
            candidate
            for candidate in _expanded_poison_check_candidates(board, checked_candidates)
            if not app_helpers._anti_book_blocks_move(move_history, candidate)
        ]
    if expanded_candidates:
        logger.info(
            "poison_check expanding candidates count=%s rejected=%s",
            len(expanded_candidates),
            sorted(rejected_candidates),
        )

    for candidate in expanded_candidates:
        checked_candidates.add(candidate)
        remaining_ms = int((deadline - time.perf_counter()) * 1000)
        if remaining_ms < app_helpers.MIN_POISON_CHECK_TIMEOUT_MS:
            logger.info("poison_check expansion stopped candidate=%s remaining_ms=%s", candidate, remaining_ms)
            break

        check_timeout_ms = min(app_helpers.POISON_CHECK_TIMEOUT_MS, remaining_ms)
        simulated = board.copy()
        simulated[candidate] = own_color
        simulated_history = app_helpers._append_move_history(move_history, candidate, own_color)
        opponent_analysis = engine.analyze(
            simulated,
            own_color=opponent,
            settings=settings,
            timeout_ms=check_timeout_ms,
            move_history=simulated_history,
            time_left_ms=max(check_timeout_ms + 1000, app_helpers.MATCH_BUDGET_MS - match_time_used_ms),
        )
        if app_helpers._analysis_shows_forced_mate(opponent_analysis):
            logger.info(
                "poison_check rejected expanded candidate=%s opponent_move=%s opponent_eval=%s",
                candidate,
                opponent_analysis.move,
                app_helpers._latest_eval_text(opponent_analysis),
            )
            rejected_candidates.add(candidate)
            distance = app_helpers._forced_mate_distance(opponent_analysis)
            if distance is not None:
                survival_candidates.append((candidate, distance))
            continue

        distance, _score = two_ply_candidate_result(
            simulated,
            own_color,
            opponent,
            engine,
            settings,
            candidate,
            simulated_history,
            opponent_analysis,
            deadline,
            "poison_check",
            app_helpers.POISON_CHECK_TIMEOUT_MS,
            match_time_used_ms=match_time_used_ms,
        )
        if distance is not None:
            rejected_candidates.add(candidate)
            survival_candidates.append((candidate, distance))
            continue

        logger.info("poison_check rescued engine_move=%s expanded_candidate=%s", engine_move, candidate)
        return candidate

    survival_choice = app_helpers._longest_survival_candidate(survival_candidates)
    if survival_choice is not None:
        survival_move, survival_distance = survival_choice
        logger.info(
            "poison_check found no safe candidates; using longest_survival move=%s distance=%s",
            survival_move,
            survival_distance,
        )
        return survival_move

    if engine_move in rejected_candidates:
        logger.info("poison_check found no safe candidates; dropping poisoned engine_move=%s", engine_move)
        return None
    logger.info("poison_check found no safe candidates; keeping unproven engine_move=%s", engine_move)
    return engine_move


def move_is_poisoned(
    board,
    own_color,
    engine,
    settings,
    move,
    move_history,
    deadline,
    log_prefix,
    *,
    match_time_used_ms,
):
    app_helpers = _app_helpers()
    remaining_ms = int((deadline - time.perf_counter()) * 1000)
    if remaining_ms < app_helpers.MIN_POISON_CHECK_TIMEOUT_MS:
        logger.info("%s skipped move=%s remaining_ms=%s", log_prefix, move, remaining_ms)
        return False

    check_timeout_ms = min(app_helpers.POISON_CHECK_TIMEOUT_MS, remaining_ms)
    simulated = board.copy()
    simulated[move] = own_color
    opponent_analysis = engine.analyze(
        simulated,
        own_color=opponent_color(own_color),
        settings=settings,
        timeout_ms=check_timeout_ms,
        move_history=app_helpers._append_move_history(move_history, move, own_color),
        time_left_ms=max(check_timeout_ms + 1000, app_helpers.MATCH_BUDGET_MS - match_time_used_ms),
    )
    if not app_helpers._analysis_shows_forced_mate(opponent_analysis):
        return False

    logger.info(
        "%s rejected move=%s opponent_move=%s opponent_eval=%s",
        log_prefix,
        move,
        opponent_analysis.move,
        app_helpers._latest_eval_text(opponent_analysis),
    )
    return True
