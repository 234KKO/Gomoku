import argparse
import json
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterable, Protocol

import numpy as np

from .counterbook import build_board
from .engine import (
    MATCH_BUDGET_MS,
    EngineAnalysis,
    EngineSettings,
    PersistentGomocupEngine,
    apply_engine_settings_to_config_file,
    discover_engine_path,
)
from .game_logic import BLACK, WHITE, MoveHistory, choose_fallback_move
from .opening_book import (
    AntiBookEntry,
    BookEntry,
    OpeningBook,
    code_to_move,
    load_anti_book_entries,
    load_book_entries,
    load_counter_book_entries,
    move_to_code,
    sequence_to_moves,
)
from .local_match_mining import (
    LocalMatchMiningConfig,
    handle_match_event_payload as record_match_event_payload,
    mine_white_reply,
)
from .renjunet import iter_renjunet_games


class BridgeEngine(Protocol):
    def analyze(
        self,
        board: np.ndarray,
        own_color: int,
        settings: EngineSettings,
        timeout_ms: int,
        move_history: MoveHistory | None = None,
        time_left_ms: int | None = None,
    ) -> EngineAnalysis:
        ...


@dataclass(frozen=True)
class LocalBridgeDecision:
    move: str | None
    source: str
    reason: str
    sequence: str


def sequence_to_history(sequence: str, board_size: int = 15) -> MoveHistory:
    moves = sequence_to_moves(sequence)
    return [
        (row, col, BLACK if index % 2 == 0 else WHITE)
        for index, (row, col) in enumerate(moves)
    ]


def decide_white_move(
    sequence: str,
    engine: BridgeEngine | None,
    book_entries: Iterable[BookEntry],
    anti_entries: Iterable[AntiBookEntry],
    settings: EngineSettings = EngineSettings(thread_num=8, hash_mb=128, candidate_range="square3_line4"),
    timeout_ms: int = 3000,
) -> LocalBridgeDecision:
    history = sequence_to_history(sequence)
    if len(history) % 2 != 1:
        return LocalBridgeDecision(
            move=None,
            source="none",
            reason="not_white_turn",
            sequence=sequence,
        )

    board = build_board(history)
    book = OpeningBook(entries=book_entries, anti_entries=anti_entries)
    book_move = book.find_move(board, WHITE, history)
    if book_move is not None:
        source = _book_source(book_entries, sequence, book_move)
        return LocalBridgeDecision(
            move=move_to_code(book_move),
            source=f"opening_book:{source}",
            reason="book_hit",
            sequence=sequence,
        )

    if engine is not None:
        analysis = engine.analyze(
            board,
            own_color=WHITE,
            settings=settings,
            timeout_ms=timeout_ms,
            move_history=history,
            time_left_ms=max(timeout_ms + 1000, MATCH_BUDGET_MS),
        )
        if (
            analysis.move is not None
            and _is_empty(board, analysis.move)
            and not _is_anti_move(anti_entries, sequence, analysis.move)
        ):
            return LocalBridgeDecision(
                move=move_to_code(analysis.move),
                source="rapfi",
                reason="engine_fallback",
                sequence=sequence,
            )

    fallback = choose_fallback_move(board, own=WHITE, opponent=BLACK)
    if fallback is not None and _is_anti_move(anti_entries, sequence, fallback):
        fallback = _first_non_anti_empty_move(board, anti_entries, sequence)
    return LocalBridgeDecision(
        move=move_to_code(fallback) if fallback is not None else None,
        source="fallback",
        reason="anti_book_blocked_engine" if engine is not None else "local_tactical_fallback",
        sequence=sequence,
    )


def handle_white_move_payload(
    payload: dict,
    decide: Callable[[str], LocalBridgeDecision | None],
) -> dict:
    sequence = str(payload.get("sequence", "")).strip().lower()
    color = str(payload.get("color", "white")).strip().lower()
    if color != "white":
        return {"ok": False, "error": "unsupported_color", "sequence": sequence}
    if len(sequence_to_history(sequence)) % 2 != 1:
        return {"ok": False, "error": "not_white_turn", "sequence": sequence}

    decision = decide(sequence)
    if decision is None or decision.move is None:
        return {"ok": False, "error": "no_move", "sequence": sequence}
    return {
        "ok": True,
        "move": decision.move,
        "source": decision.source,
        "reason": decision.reason,
        "sequence": decision.sequence,
    }


def handle_match_event_payload(
    payload: dict,
    log_path: str | Path,
    mine: Callable[[str], dict | LocalBridgeDecision | object | None] | None = None,
) -> dict:
    response = record_match_event_payload(payload, log_path=log_path)
    sequence = response["sequence"]
    mining = None
    if response["move_count"] % 2 == 0 and mine is not None:
        result = mine(sequence)
        mining = _json_ready(result)
    response["mining"] = mining
    return response


def load_default_book_entries(base_dir: str | Path = ".") -> tuple[list[BookEntry], list[AntiBookEntry]]:
    base = Path(base_dir)
    book_dir = base / "data" / "books"
    entries = [
        *load_book_entries(book_dir / "main_book.jsonl"),
        *load_counter_book_entries(book_dir / "counter_book.jsonl"),
        *load_counter_book_entries(book_dir / "white_surprise_book_pending.jsonl"),
        *load_counter_book_entries(book_dir / "white_surprise_book_mined_pending.jsonl"),
    ]
    anti_entries = load_anti_book_entries(book_dir / "anti_book.jsonl")
    return entries, anti_entries


def make_request_handler(
    decide: Callable[[str], LocalBridgeDecision | None],
    log_path: str | Path = "data/local_match/positions.jsonl",
    mine: Callable[[str], object | None] | None = None,
):
    class LocalBridgeHandler(BaseHTTPRequestHandler):
        def do_OPTIONS(self):
            self._send_json({}, status=204)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                self._send_json({"ok": True, "service": "gomocalc-white-bridge"})
                return
            self._send_json({"ok": False, "error": "not_found"}, status=404)

        def do_POST(self):
            route = self.path.rstrip("/")
            if route not in {"/white-move", "/match-event"}:
                self._send_json({"ok": False, "error": "not_found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if route == "/white-move":
                    response = handle_white_move_payload(payload, decide=decide)
                else:
                    response = handle_match_event_payload(payload, log_path=log_path, mine=mine)
                self._send_json(response, status=200 if response.get("ok") else 400)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)

        def log_message(self, _format, *args):
            return

        def _send_json(self, payload: dict, status: int = 200):
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "content-type")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if status != 204:
                self.wfile.write(body)

    return LocalBridgeHandler


def serve_bridge(
    host: str,
    port: int,
    decide: Callable[[str], LocalBridgeDecision | None],
    log_path: str | Path = "data/local_match/positions.jsonl",
    mine: Callable[[str], object | None] | None = None,
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_request_handler(decide, log_path=log_path, mine=mine))
    server.serve_forever()
    return server


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve local white-move decisions for Gomocalc.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--engine", default=None)
    parser.add_argument("--timeout-ms", type=int, default=3000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hash-mb", type=int, default=128)
    parser.add_argument("--candidate-range", default="square3_line4")
    parser.add_argument("--match-log", default="data/local_match/positions.jsonl")
    parser.add_argument("--mined-pending-output", default="data/books/white_surprise_book_mined_pending.jsonl")
    parser.add_argument("--mined-confirm-jobs-output", default="data/selfplay/jobs_white_surprise_mined_confirm.jsonl")
    parser.add_argument("--renjunet-db", default="data/renjunet-games.xml.gz")
    parser.add_argument("--renjunet-limit", type=int, default=None)
    parser.add_argument("--disable-mining", action="store_true")
    parser.add_argument("--mined-max-popularity", type=int, default=1)
    parser.add_argument("--mined-max-eval-gap", type=int, default=80)
    parser.add_argument("--mined-min-final-score", type=int, default=0)
    parser.add_argument("--black-timeout-ms", type=int, default=7000)
    parser.add_argument("--risk-timeout-ms", type=int, default=7000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    settings = EngineSettings(
        thread_num=args.threads,
        hash_mb=args.hash_mb,
        candidate_range=args.candidate_range,
    )
    entries, anti_entries = load_default_book_entries(".")
    engine_path = Path(args.engine) if args.engine else discover_engine_path(".")
    if engine_path is None:
        raise SystemExit("No engine executable found. Use --engine PATH.")
    apply_engine_settings_to_config_file(engine_path, settings)
    engine = PersistentGomocupEngine(str(engine_path), settings=settings, timeout_ms=args.timeout_ms)
    games = []
    renjunet_db = Path(args.renjunet_db)
    if not args.disable_mining and renjunet_db.exists():
        games = iter_renjunet_games(renjunet_db, limit=args.renjunet_limit)
    mining_config = LocalMatchMiningConfig(
        log_path=Path(args.match_log),
        pending_path=Path(args.mined_pending_output),
        confirm_jobs_path=Path(args.mined_confirm_jobs_output),
        max_popularity=args.mined_max_popularity,
        max_eval_gap=args.mined_max_eval_gap,
        min_final_score=args.mined_min_final_score,
        black_timeout_ms=args.black_timeout_ms,
        risk_timeout_ms=args.risk_timeout_ms,
    )

    def decide(sequence: str) -> LocalBridgeDecision:
        return decide_white_move(
            sequence,
            engine=engine,
            book_entries=entries,
            anti_entries=anti_entries,
            settings=settings,
            timeout_ms=args.timeout_ms,
        )

    def mine(sequence: str):
        if args.disable_mining:
            return None
        return mine_white_reply(
            sequence,
            engine=engine,
            settings=settings,
            games=games,
            config=mining_config,
        )

    try:
        print(f"Serving Gomocalc white bridge on http://{args.host}:{args.port}")
        serve_bridge(args.host, args.port, decide, log_path=args.match_log, mine=mine)
    finally:
        engine.close()
    return 0


def _book_source(
    entries: Iterable[BookEntry],
    sequence: str,
    move: tuple[int, int],
) -> str:
    reply = move_to_code(move)
    for entry in entries:
        if entry.sequence == sequence and entry.next == reply:
            return entry.source
    return "book"


def _is_empty(board: np.ndarray, move: tuple[int, int]) -> bool:
    row, col = move
    return 0 <= row < board.shape[0] and 0 <= col < board.shape[1] and int(board[row, col]) == 0


def _is_anti_move(
    anti_entries: Iterable[AntiBookEntry],
    sequence: str,
    move: tuple[int, int],
) -> bool:
    reply = move_to_code(move)
    return any(entry.prefix == sequence and entry.bad_move == reply for entry in anti_entries)


def _first_non_anti_empty_move(
    board: np.ndarray,
    anti_entries: Iterable[AntiBookEntry],
    sequence: str,
) -> tuple[int, int] | None:
    center = (board.shape[0] // 2, board.shape[1] // 2)
    moves = [
        (int(row), int(col))
        for row in range(board.shape[0])
        for col in range(board.shape[1])
        if int(board[row, col]) == 0
    ]
    moves.sort(key=lambda move: ((move[0] - center[0]) ** 2 + (move[1] - center[1]) ** 2, move))
    for move in moves:
        if not _is_anti_move(anti_entries, sequence, move):
            return move
    return None


def _json_ready(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if hasattr(value, "__dataclass_fields__"):
        return {
            key: _json_ready(getattr(value, key))
            for key in value.__dataclass_fields__
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
