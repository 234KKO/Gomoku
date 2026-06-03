from dataclasses import dataclass

import numpy as np

EMPTY = 0
BLACK = 1
WHITE = 2

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
THREAT_SEARCH_DEPTH = 3


@dataclass(frozen=True)
class BoardDiff:
    added: list[tuple[int, int, int]]
    removed: list[tuple[int, int, int]]


@dataclass(frozen=True)
class BoardChange:
    kind: str
    move: tuple[int, int] | None
    diff: BoardDiff


@dataclass(frozen=True)
class TacticalRecommendation:
    move: tuple[int, int] | None
    status: str
    urgent_moves: list[tuple[int, int]]
    engine_move: tuple[int, int] | None = None


def board_diff(previous: np.ndarray, current: np.ndarray) -> BoardDiff:
    added: list[tuple[int, int, int]] = []
    removed: list[tuple[int, int, int]] = []

    for row, col in np.argwhere(previous != current):
        old = int(previous[row, col])
        new = int(current[row, col])
        if old == EMPTY and new != EMPTY:
            added.append((int(row), int(col), new))
        elif old != EMPTY and new == EMPTY:
            removed.append((int(row), int(col), old))
        elif old != new:
            removed.append((int(row), int(col), old))
            added.append((int(row), int(col), new))

    return BoardDiff(added=added, removed=removed)


def newest_move(previous: np.ndarray, current: np.ndarray, color: int) -> tuple[int, int] | None:
    additions = [(row, col) for row, col, stone in board_diff(previous, current).added if stone == color]
    if len(additions) != 1:
        return None
    return additions[0]


def classify_board_change(
    previous: np.ndarray | None,
    current: np.ndarray,
    own_color: int,
    recommended_move: tuple[int, int] | None = None,
) -> BoardChange:
    if previous is None:
        return BoardChange(kind="initial", move=None, diff=BoardDiff(added=[], removed=[]))

    diff = board_diff(previous, current)
    if not diff.added and not diff.removed:
        return BoardChange(kind="no_change", move=None, diff=diff)

    if diff.removed:
        return BoardChange(kind="undo_detected", move=None, diff=diff)

    if len(diff.added) != 1:
        return BoardChange(kind="board_changed_many", move=None, diff=diff)

    row, col, stone = diff.added[0]
    move = (row, col)
    if stone == opponent_color(own_color):
        return BoardChange(kind="normal_opponent_move", move=move, diff=diff)
    if stone == own_color:
        return BoardChange(kind="own_move_confirmed", move=move, diff=diff)

    return BoardChange(kind="board_changed_many", move=None, diff=diff)


def opponent_color(own_color: int) -> int:
    return WHITE if own_color == BLACK else BLACK


def choose_fallback_move(board: np.ndarray, own: int = WHITE, opponent: int = BLACK) -> tuple[int, int] | None:
    for color in (own, opponent):
        move = _find_four_completion(board, color)
        if move is not None:
            return move

    center = (board.shape[0] // 2, board.shape[1] // 2)
    empty_positions = np.argwhere(board == EMPTY)
    if empty_positions.size == 0:
        return None

    best = min(
        ((int(row), int(col)) for row, col in empty_positions),
        key=lambda move: (move[0] - center[0]) ** 2 + (move[1] - center[1]) ** 2,
    )
    return best


def winning_moves(board: np.ndarray, color: int) -> list[tuple[int, int]]:
    moves: list[tuple[int, int]] = []
    for row, col in np.argwhere(board == EMPTY):
        row = int(row)
        col = int(col)
        board[row, col] = color
        try:
            if _has_five(board, row, col, color):
                moves.append((row, col))
        finally:
            board[row, col] = EMPTY
    return moves


def tactical_recommendation(
    board: np.ndarray,
    engine_move: tuple[int, int] | None,
    own_color: int,
) -> TacticalRecommendation:
    own_wins = winning_moves(board, own_color)
    if own_wins:
        return TacticalRecommendation(
            move=own_wins[0],
            status="win_now",
            urgent_moves=own_wins,
            engine_move=engine_move,
        )

    opponent_wins = winning_moves(board, opponent_color(own_color))
    if len(opponent_wins) == 1:
        return TacticalRecommendation(
            move=opponent_wins[0],
            status="forced_defense",
            urgent_moves=opponent_wins,
            engine_move=engine_move,
        )
    if len(opponent_wins) > 1:
        return TacticalRecommendation(
            move=opponent_wins[0],
            status="cannot_defend_all",
            urgent_moves=opponent_wins,
            engine_move=engine_move,
        )

    if engine_move is not None and _is_empty_point(board, engine_move):
        if _move_allows_forcing_threat(board, engine_move, own_color):
            safe_move = _find_safe_candidate_move(board, own_color)
            if safe_move is not None:
                return TacticalRecommendation(
                    move=safe_move,
                    status="threat_guard",
                    urgent_moves=[engine_move],
                    engine_move=engine_move,
                )
        return TacticalRecommendation(
            move=engine_move,
            status="engine",
            urgent_moves=[],
            engine_move=engine_move,
        )

    return TacticalRecommendation(
        move=choose_fallback_move(board, own=own_color, opponent=opponent_color(own_color)),
        status="fallback",
        urgent_moves=[],
        engine_move=engine_move,
    )


def format_move(move: tuple[int, int] | None) -> str:
    if move is None:
        return "无可用落点"
    row, col = move
    return f"第{row + 1}行 第{col + 1}列"


def _find_four_completion(board: np.ndarray, color: int) -> tuple[int, int] | None:
    moves = winning_moves(board, color)
    return moves[0] if moves else None


def _move_allows_forcing_threat(board: np.ndarray, move: tuple[int, int], own_color: int) -> bool:
    if not _is_empty_point(board, move):
        return False

    simulated = board.copy()
    simulated[move] = own_color
    return _attacker_can_force_win(
        simulated,
        attacker=opponent_color(own_color),
        defender=own_color,
        depth=THREAT_SEARCH_DEPTH,
    )


def _find_safe_candidate_move(board: np.ndarray, own_color: int) -> tuple[int, int] | None:
    cache: dict[tuple[bytes, int, int, int], bool] = {}
    for move in _candidate_moves(board):
        simulated = board.copy()
        simulated[move] = own_color
        if not _attacker_can_force_win(
            simulated,
            attacker=opponent_color(own_color),
            defender=own_color,
            depth=THREAT_SEARCH_DEPTH,
            cache=cache,
        ):
            return move
    return None


def _attacker_can_force_win(
    board: np.ndarray,
    attacker: int,
    defender: int,
    depth: int,
    cache: dict[tuple[bytes, int, int, int], bool] | None = None,
) -> bool:
    if cache is None:
        cache = {}
    cache_key = (board.tobytes(), attacker, defender, depth)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    if winning_moves(board, attacker):
        cache[cache_key] = True
        return True
    if depth <= 0:
        cache[cache_key] = False
        return False

    for move, attacker_wins in _threat_moves(board, attacker):
        simulated = board.copy()
        simulated[move] = attacker

        if winning_moves(simulated, defender):
            continue
        if len(attacker_wins) >= 2:
            return True

        forced_block = attacker_wins[0]
        if not _is_empty_point(simulated, forced_block):
            continue
        simulated[forced_block] = defender
        if _attacker_can_force_win(simulated, attacker, defender, depth - 1, cache):
            cache[cache_key] = True
            return True

    cache[cache_key] = False
    return False


def _threat_moves(board: np.ndarray, color: int) -> list[tuple[tuple[int, int], list[tuple[int, int]]]]:
    moves: list[tuple[tuple[int, int], list[tuple[int, int]]]] = []
    for move in _candidate_moves(board):
        simulated = board.copy()
        simulated[move] = color
        wins = winning_moves(simulated, color)
        if wins:
            moves.append((move, wins))
    return moves


def _candidate_moves(board: np.ndarray, radius: int = 2) -> list[tuple[int, int]]:
    occupied = np.argwhere(board != EMPTY)
    if occupied.size == 0:
        return [(board.shape[0] // 2, board.shape[1] // 2)]

    moves: set[tuple[int, int]] = set()
    for row, col in occupied:
        row = int(row)
        col = int(col)
        for delta_row in range(-radius, radius + 1):
            for delta_col in range(-radius, radius + 1):
                next_row = row + delta_row
                next_col = col + delta_col
                if 0 <= next_row < board.shape[0] and 0 <= next_col < board.shape[1]:
                    if board[next_row, next_col] == EMPTY:
                        moves.add((next_row, next_col))
    return sorted(moves)


def _is_empty_point(board: np.ndarray, move: tuple[int, int]) -> bool:
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == EMPTY


def _has_five(board: np.ndarray, row: int, col: int, color: int) -> bool:
    for delta_row, delta_col in DIRECTIONS:
        count = 1
        count += _count_direction(board, row, col, delta_row, delta_col, color)
        count += _count_direction(board, row, col, -delta_row, -delta_col, color)
        if count >= 5:
            return True
    return False


def _count_direction(board: np.ndarray, row: int, col: int, delta_row: int, delta_col: int, color: int) -> int:
    count = 0
    next_row = row + delta_row
    next_col = col + delta_col
    while 0 <= next_row < board.shape[0] and 0 <= next_col < board.shape[1]:
        if board[next_row, next_col] != color:
            break
        count += 1
        next_row += delta_row
        next_col += delta_col
    return count
