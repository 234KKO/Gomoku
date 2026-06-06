from dataclasses import dataclass
import time

import numpy as np

EMPTY = 0
BLACK = 1
WHITE = 2

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
THREAT_SEARCH_DEPTH = 4


class ThreatSearchTimeout(RuntimeError):
    pass


@dataclass(frozen=True)
class BoardDiff:
    added: list[tuple[int, int, int]]
    removed: list[tuple[int, int, int]]


@dataclass(frozen=True)
class BoardChange:
    kind: str
    move: tuple[int, int] | None
    diff: BoardDiff


MoveHistory = list[tuple[int, int, int]]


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


def rebuild_move_history_from_board(board: np.ndarray) -> MoveHistory:
    return [(int(row), int(col), int(board[row, col])) for row, col in np.argwhere(board != EMPTY)]


def update_move_history(history: MoveHistory, change: BoardChange, current: np.ndarray) -> MoveHistory:
    if change.kind == "initial":
        return rebuild_move_history_from_board(current)

    updated = [
        (row, col, stone)
        for row, col, stone in history
        if _is_stone_at(current, row, col, stone)
    ]

    if change.kind == "no_change":
        return updated

    removed_points = {(row, col) for row, col, _stone in change.diff.removed}
    if removed_points:
        updated = [(row, col, stone) for row, col, stone in updated if (row, col) not in removed_points]

    additions = [
        (row, col, stone)
        for row, col, stone in change.diff.added
        if _is_stone_at(current, row, col, stone) and (row, col, stone) not in updated
    ]
    while additions:
        expected = BLACK if len(updated) % 2 == 0 else WHITE
        match_index = next((index for index, move in enumerate(additions) if move[2] == expected), None)
        if match_index is None:
            match_index = 0
        updated.append(additions.pop(match_index))

    return updated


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
    deadline: float | None = None,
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
        try:
            if not _deadline_expired(deadline) and _move_allows_forcing_threat(board, engine_move, own_color, deadline=deadline):
                safe_move = _find_safe_candidate_move(board, own_color, deadline=deadline)
                if safe_move is not None:
                    return TacticalRecommendation(
                        move=safe_move,
                        status="threat_guard",
                        urgent_moves=[engine_move],
                        engine_move=engine_move,
                    )
                fallback_move = _choose_risk_reduction_move(
                    board,
                    own_color,
                    excluded_moves={engine_move},
                )
                return TacticalRecommendation(
                    move=fallback_move or engine_move,
                    status="threat_guard",
                    urgent_moves=[engine_move],
                    engine_move=engine_move,
                )
            if _move_creates_blockable_win_but_loses_initiative(board, engine_move, own_color):
                fallback_move = _choose_risk_reduction_move(
                    board,
                    own_color,
                    excluded_moves={engine_move},
                    reject_forcing_threat=True,
                    deadline=deadline,
                )
                if fallback_move is None:
                    fallback_move = _choose_risk_reduction_move(
                        board,
                        own_color,
                        excluded_moves={engine_move},
                    )
                return TacticalRecommendation(
                    move=fallback_move or engine_move,
                    status="threat_guard",
                    urgent_moves=[engine_move],
                    engine_move=engine_move,
                )
        except ThreatSearchTimeout:
            pass

        # 额外检查：对方在所有候选点落子后能否形成必胜威胁
        try:
            if not _deadline_expired(deadline):
                opponent_threats = _find_opponent_multi_threat_moves(board, own_color, deadline=deadline)
                if opponent_threats:
                    # 对方有多个威胁落点，尝试找到能同时防守的点
                    blocking_move = _find_multi_threat_block(
                        board,
                        opponent_threats,
                        own_color,
                        deadline=deadline,
                        preferred_move=engine_move,
                    )
                    if blocking_move is not None:
                        return TacticalRecommendation(
                            move=blocking_move,
                            status="threat_guard",
                            urgent_moves=opponent_threats,
                            engine_move=engine_move,
                        )
        except ThreatSearchTimeout:
            pass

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


def _move_allows_forcing_threat(
    board: np.ndarray,
    move: tuple[int, int],
    own_color: int,
    deadline: float | None = None,
) -> bool:
    if not _is_empty_point(board, move):
        return False

    _raise_if_deadline_expired(deadline)
    simulated = board.copy()
    simulated[move] = own_color
    return _attacker_can_force_win(
        simulated,
        attacker=opponent_color(own_color),
        defender=own_color,
        depth=THREAT_SEARCH_DEPTH,
        deadline=deadline,
    )


def _find_safe_candidate_move(
    board: np.ndarray,
    own_color: int,
    deadline: float | None = None,
) -> tuple[int, int] | None:
    cache: dict[tuple[bytes, int, int, int], bool] = {}
    for move in _candidate_moves(board):
        _raise_if_deadline_expired(deadline)
        simulated = board.copy()
        simulated[move] = own_color
        if not _attacker_can_force_win(
            simulated,
            attacker=opponent_color(own_color),
            defender=own_color,
            depth=THREAT_SEARCH_DEPTH,
            cache=cache,
            deadline=deadline,
        ):
            return move
    return None


def _attacker_can_force_win(
    board: np.ndarray,
    attacker: int,
    defender: int,
    depth: int,
    cache: dict[tuple[bytes, int, int, int], bool] | None = None,
    deadline: float | None = None,
) -> bool:
    _raise_if_deadline_expired(deadline)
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

    for move, attacker_wins in _threat_moves(board, attacker, deadline=deadline):
        _raise_if_deadline_expired(deadline)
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
        if _attacker_can_force_win(simulated, attacker, defender, depth - 1, cache, deadline=deadline):
            cache[cache_key] = True
            return True

    cache[cache_key] = False
    return False


def _threat_moves(
    board: np.ndarray,
    color: int,
    deadline: float | None = None,
) -> list[tuple[tuple[int, int], list[tuple[int, int]]]]:
    moves: list[tuple[tuple[int, int], list[tuple[int, int]]]] = []
    for move in _candidate_moves(board):
        _raise_if_deadline_expired(deadline)
        simulated = board.copy()
        simulated[move] = color
        wins = winning_moves(simulated, color)
        if wins:
            moves.append((move, wins))
    return moves


def _move_creates_blockable_win_but_loses_initiative(
    board: np.ndarray,
    move: tuple[int, int],
    own_color: int,
) -> bool:
    if not _is_empty_point(board, move):
        return False

    simulated = board.copy()
    simulated[move] = own_color
    own_wins = winning_moves(simulated, own_color)
    if len(own_wins) != 1:
        return False

    opponent = opponent_color(own_color)
    blocked = simulated.copy()
    blocked[own_wins[0]] = opponent
    if winning_moves(blocked, opponent):
        return True

    return len(_forcing_threat_pairs(blocked, opponent)) >= 2


def _forcing_threat_pairs(board: np.ndarray, color: int) -> set[frozenset[tuple[int, int]]]:
    return _forcing_threat_pairs_from_threats(_threat_moves(board, color))


def _forcing_threat_pairs_from_threats(
    threats: list[tuple[tuple[int, int], list[tuple[int, int]]]],
) -> set[frozenset[tuple[int, int]]]:
    pairs: set[frozenset[tuple[int, int]]] = set()
    for move, wins in threats:
        if len(wins) != 1:
            continue
        pair = frozenset((move, wins[0]))
        if len(pair) == 2:
            pairs.add(pair)
    return pairs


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


def _find_opponent_multi_threat_moves(
    board: np.ndarray,
    own_color: int,
    deadline: float | None = None,
) -> list[tuple[int, int]]:
    """找到对方能形成双威胁（一手下去产生 >=2 个必胜点）的落点。"""
    opponent = opponent_color(own_color)
    threat_moves: list[tuple[int, int]] = []
    for move in _candidate_moves(board, radius=2):
        _raise_if_deadline_expired(deadline)
        simulated = board.copy()
        simulated[move] = opponent
        wins = winning_moves(simulated, opponent)
        if len(wins) >= 2:
            threat_moves.append(move)
        if len(threat_moves) >= 3:
            break
    return threat_moves


def _find_multi_threat_block(
    board: np.ndarray,
    opponent_threats: list[tuple[int, int]],
    own_color: int,
    deadline: float | None = None,
    preferred_move: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """找一个能阻止所有对方威胁点的防守点。"""
    candidates = _candidate_moves(board, radius=2)
    if preferred_move is not None and preferred_move in candidates:
        candidates.remove(preferred_move)
        candidates.insert(0, preferred_move)

    for candidate in candidates:
        _raise_if_deadline_expired(deadline)
        simulated = board.copy()
        simulated[candidate] = own_color
        # 检查对方所有威胁点是否仍然有效
        still_dangerous = False
        for threat in opponent_threats:
            if not _is_empty_point(simulated, threat):
                continue
            test = simulated.copy()
            test[threat] = opponent_color(own_color)
            if len(winning_moves(test, opponent_color(own_color))) >= 2:
                still_dangerous = True
                break
        if not still_dangerous:
            if _move_allows_forcing_threat(board, candidate, own_color, deadline=deadline):
                continue
            return candidate
    return None


def _choose_risk_reduction_move(
    board: np.ndarray,
    own_color: int,
    excluded_moves: set[tuple[int, int]] | None = None,
    reject_forcing_threat: bool = False,
    deadline: float | None = None,
) -> tuple[int, int] | None:
    excluded_moves = excluded_moves or set()
    opponent = opponent_color(own_color)
    opponent_threats = _threat_moves(board, opponent)
    focused_candidates: set[tuple[int, int]] = set()
    for move, wins in opponent_threats:
        focused_candidates.add(move)
        focused_candidates.update(wins)

    if focused_candidates:
        candidates = sorted(
            move
            for move in focused_candidates
            if move not in excluded_moves and _is_empty_point(board, move)
        )
    else:
        candidates = [move for move in _candidate_moves(board) if move not in excluded_moves]
    if not candidates:
        return None

    if reject_forcing_threat:
        safe_candidates: list[tuple[int, int]] = []
        for move in candidates:
            _raise_if_deadline_expired(deadline)
            if not _move_allows_forcing_threat(board, move, own_color, deadline=deadline):
                safe_candidates.append(move)
        candidates = safe_candidates
        if not candidates:
            return None

    center = (board.shape[0] // 2, board.shape[1] // 2)

    def score(move: tuple[int, int]) -> tuple[int, int, int, int, int]:
        simulated = board.copy()
        simulated[move] = own_color
        threats_after = _threat_moves(simulated, opponent)
        row, col = move
        return (
            len(winning_moves(simulated, opponent)),
            len(_forcing_threat_pairs_from_threats(threats_after)),
            len(threats_after),
            (row - center[0]) ** 2 + (col - center[1]) ** 2,
            row * board.shape[1] + col,
        )

    return min(candidates, key=score)


def _deadline_expired(deadline: float | None) -> bool:
    return deadline is not None and time.perf_counter() >= deadline


def _raise_if_deadline_expired(deadline: float | None) -> None:
    if _deadline_expired(deadline):
        raise ThreatSearchTimeout()


def _is_empty_point(board: np.ndarray, move: tuple[int, int]) -> bool:
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and board[row, col] == EMPTY


def _is_stone_at(board: np.ndarray, row: int, col: int, stone: int) -> bool:
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and int(board[row, col]) == stone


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
