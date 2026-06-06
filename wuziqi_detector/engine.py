import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .game_logic import BLACK, WHITE, opponent_color


ENGINE_PRIORITY = (
    "pbrain-rapfi-windows-avx2.exe",
    "pbrain-rapfi-windows-avxvnni.exe",
    "pbrain-rapfi-windows-avx512vnni.exe",
    "pbrain-rapfi-windows-avx512.exe",
    "pbrain-rapfi-windows-sse.exe",
)

TOTAL_THINK_BUDGET_MS = 20000
ENGINE_THINK_TIMEOUT_MS = 17000
POISON_CHECK_TIMEOUT_MS = 3000
MATCH_BUDGET_MS = 900000

CANDIDATE_RANGES = {
    "二圈": "square2",
    "三圈": "square3",
    "三圈半（推荐）": "square3_line4",
    "四圈": "square4",
    "全盘": "full_board",
}


CANDIDATE_RANGE_CAUTION_FACTORS = {
    "square2": 0,
    "square2_line3": 1,
    "square3": 2,
    "square3_line4": 3,
    "square4": 4,
    "full_board": 5,
}


@dataclass(frozen=True)
class EngineSettings:
    thread_num: int = 1
    hash_mb: int = 128
    candidate_range: str = "square3_line4"

    @property
    def tt_size_kb(self) -> int:
        return max(1, self.hash_mb) * 1024


@dataclass(frozen=True)
class EngineLine:
    depth: str
    eval_text: str
    pv: list[tuple[int, int]]


@dataclass(frozen=True)
class EngineAnalysis:
    move: tuple[int, int] | None
    lines: list[EngineLine]
    candidates: list[tuple[int, int]]
    raw_output: str = ""


def apply_engine_settings_to_config_text(config_text: str, settings: EngineSettings) -> str:
    replacements = {
        "default_thread_num": str(max(1, settings.thread_num)),
        "default_candidate_range": f'"{settings.candidate_range}"',
        "default_tt_size_kb": str(settings.tt_size_kb),
    }

    updated = config_text
    for key, value in replacements.items():
        pattern = re.compile(rf"^({re.escape(key)}\s*=\s*).*$", re.MULTILINE)
        replacement = rf"\g<1>{value}"
        if pattern.search(updated):
            updated = pattern.sub(replacement, updated)
        else:
            updated += f"\n{key} = {value}\n"
    return updated


def apply_engine_settings_to_config_file(engine_path: str | Path, settings: EngineSettings) -> Path | None:
    config_path = Path(engine_path).parent / "config.toml"
    if not config_path.exists():
        return None

    config_text = config_path.read_text(encoding="utf-8")
    updated = apply_engine_settings_to_config_text(config_text, settings)
    if updated != config_text:
        config_path.write_text(updated, encoding="utf-8")
    return config_path


def discover_engine_path(base_dir: str | Path = ".") -> Path | None:
    base = Path(base_dir)
    if not base.exists():
        return None

    executables = [path for path in base.rglob("*.exe") if path.is_file()]
    if not executables:
        return None

    by_name = {path.name.lower(): path for path in executables}
    for name in ENGINE_PRIORITY:
        match = by_name.get(name)
        if match is not None:
            return match

    rapfi_matches = sorted(
        (path for path in executables if "rapfi" in path.name.lower()),
        key=lambda path: str(path).lower(),
    )
    if rapfi_matches:
        return rapfi_matches[0]

    return sorted(executables, key=lambda path: str(path).lower())[0]


def board_to_gomocup_lines(board: np.ndarray, own_color: int = WHITE) -> list[str]:
    lines: list[str] = []
    other_color = opponent_color(own_color)
    for row, col in np.argwhere(board != 0):
        stone = int(board[row, col])
        if stone == own_color:
            field = 1
        elif stone == other_color:
            field = 2
        else:
            continue
        lines.append(f"{int(col)},{int(row)},{field}")
    return lines


def move_history_to_gomocup_lines(
    move_history: list[tuple[int, int, int]],
    own_color: int = WHITE,
) -> list[str]:
    lines: list[str] = []
    other_color = opponent_color(own_color)
    for row, col, stone in move_history:
        if stone == own_color:
            field = 1
        elif stone == other_color:
            field = 2
        else:
            continue
        lines.append(f"{int(col)},{int(row)},{field}")
    return lines


def _valid_move_history(board: np.ndarray, move_history: list[tuple[int, int, int]] | None) -> bool:
    if not move_history:
        return False
    if len(move_history) != int((board != 0).sum()):
        return False
    seen: set[tuple[int, int]] = set()
    for row, col, stone in move_history:
        if (row, col) in seen:
            return False
        seen.add((row, col))
        if not (0 <= row < board.shape[0] and 0 <= col < board.shape[1]):
            return False
        if int(board[row, col]) != int(stone):
            return False
    return True


def parse_engine_move(output: str) -> tuple[int, int] | None:
    for line in reversed(output.splitlines()):
        match = re.search(r"\b(\d+)\s*,\s*(\d+)\b", line)
        if match:
            col = int(match.group(1))
            row = int(match.group(2))
            return row, col
    return None


def parse_analysis_lines(lines: list[str]) -> EngineAnalysis:
    raw_output = "\n".join(lines)
    parsed_lines: list[EngineLine] = []

    for line in lines:
        engine_line = _parse_analysis_line(line)
        if engine_line is None:
            continue
        parsed_lines.append(engine_line)

    latest_first = list(reversed(parsed_lines))
    candidates: list[tuple[int, int]] = []
    for engine_line in latest_first:
        if not engine_line.pv:
            continue
        candidate = engine_line.pv[0]
        if candidate not in candidates:
            candidates.append(candidate)

    return EngineAnalysis(
        move=parse_engine_move(raw_output),
        lines=latest_first,
        candidates=candidates,
        raw_output=raw_output,
    )


def _parse_analysis_line(line: str) -> EngineLine | None:
    old_format = re.search(r"\bdepth\s+(\S+)\s+ev\s+(\S+).*?\bpv\s+(.+)$", line, re.IGNORECASE)
    if old_format is not None:
        pv = _parse_pv_sequence(old_format.group(3))
        if pv:
            return EngineLine(depth=old_format.group(1), eval_text=old_format.group(2), pv=pv)

    depth = re.search(r"\bDepth\s+(\S+)", line, re.IGNORECASE)
    eval_match = re.search(r"\bEval\s+(\S+)", line, re.IGNORECASE)
    if depth is None or eval_match is None or "|" not in line:
        return None

    for segment in reversed(line.split("|")):
        pv = _parse_pv_sequence(segment)
        if pv:
            return EngineLine(depth=depth.group(1), eval_text=eval_match.group(1), pv=pv)
    return None


def _parse_pv_sequence(text: str) -> list[tuple[int, int]]:
    return [move for move in (_parse_pv_coordinate(token) for token in text.split()) if move is not None]


def _parse_pv_coordinate(token: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"([A-Za-z])(\d{1,2})", token.strip())
    if match is None:
        return None
    col = ord(match.group(1).upper()) - ord("A")
    row = int(match.group(2)) - 1
    if row < 0 or col < 0:
        return None
    return row, col


def _build_board_payload(
    board: np.ndarray,
    own_color: int,
    timeout_ms: int,
    settings: EngineSettings,
    include_start: bool,
    move_history: list[tuple[int, int, int]] | None = None,
    match_budget_ms: int = MATCH_BUDGET_MS,
    time_left_ms: int | None = None,
) -> str:
    commands: list[str] = []
    if include_start:
        commands.append("START 15")
    if time_left_ms is None:
        time_left_ms = match_budget_ms
    commands.extend(
        [
            "INFO rule 0",
            f"INFO timeout_turn {timeout_ms}",
            f"INFO timeout_match {match_budget_ms}",
            f"INFO time_left {max(1, time_left_ms)}",
            f"INFO max_depth 100",
            f"INFO thread_num {max(1, settings.thread_num)}",
            f"INFO max_memory {max(1, settings.hash_mb) * 1024 * 1024}",
            f"INFO hash_size {max(1, settings.hash_mb) * 1024}",
            f"INFO caution_factor {CANDIDATE_RANGE_CAUTION_FACTORS.get(settings.candidate_range, 3)}",
            "INFO strength 100",
            "INFO pondering 0",
            "BOARD",
        ]
    )
    if _valid_move_history(board, move_history):
        commands.extend(move_history_to_gomocup_lines(move_history or [], own_color=own_color))
    else:
        commands.extend(board_to_gomocup_lines(board, own_color=own_color))
    commands.append("DONE")
    return "\n".join(commands) + "\n"


@dataclass(frozen=True)
class GomocupEngine:
    executable_path: str
    timeout_ms: int = ENGINE_THINK_TIMEOUT_MS
    settings: EngineSettings = EngineSettings()

    def recommend(
        self,
        board: np.ndarray,
        own_color: int = WHITE,
        move_history: list[tuple[int, int, int]] | None = None,
    ) -> tuple[int, int] | None:
        return self.analyze(board, own_color=own_color, move_history=move_history).move

    def analyze(
        self,
        board: np.ndarray,
        own_color: int = WHITE,
        move_history: list[tuple[int, int, int]] | None = None,
    ) -> EngineAnalysis:
        path = Path(self.executable_path)
        if not path.exists():
            raise FileNotFoundError(f"引擎不存在：{self.executable_path}")

        payload = _build_board_payload(
            board,
            own_color=own_color,
            timeout_ms=self.timeout_ms,
            settings=self.settings,
            include_start=True,
            move_history=move_history,
        )

        process = subprocess.run(
            [str(path)],
            input=payload,
            text=True,
            capture_output=True,
            timeout=max(2.0, self.timeout_ms / 1000 + 2.0),
            cwd=str(path.parent) if path.parent else None,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        output = f"{process.stdout}\n{process.stderr}"
        return parse_analysis_lines(output.splitlines())


class PersistentGomocupEngine:
    def __init__(
        self,
        executable_path: str,
        timeout_ms: int = ENGINE_THINK_TIMEOUT_MS,
        settings: EngineSettings = EngineSettings(),
    ):
        self.executable_path = executable_path
        self.timeout_ms = timeout_ms
        self.settings = settings
        self.process: subprocess.Popen | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return

        path = Path(self.executable_path)
        if not path.exists():
            raise FileNotFoundError(f"引擎不存在：{self.executable_path}")

        self.process = subprocess.Popen(
            [str(path), "--force-utf8"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(path.parent) if path.parent else None,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            bufsize=1,
        )
        self._reader_thread = threading.Thread(target=self._read_output, daemon=True)
        self._reader_thread.start()
        self._send("START 15")
        self._read_until_start_ready()

    def analyze(
        self,
        board: np.ndarray,
        own_color: int = WHITE,
        settings: EngineSettings | None = None,
        timeout_ms: int | None = None,
        move_history: list[tuple[int, int, int]] | None = None,
        time_left_ms: int | None = None,
    ) -> EngineAnalysis:
        with self._lock:
            self.settings = settings or self.settings
            self.timeout_ms = timeout_ms or self.timeout_ms
            self.start()
            self._drain_pending_lines()
            payload = _build_board_payload(
                board,
                own_color=own_color,
                timeout_ms=self.timeout_ms,
                settings=self.settings,
                include_start=False,
                move_history=move_history,
                time_left_ms=time_left_ms,
            )
            for command in payload.splitlines():
                self._send(command)
            return parse_analysis_lines(self._read_analysis_lines())

    def recommend(
        self,
        board: np.ndarray,
        own_color: int = WHITE,
        settings: EngineSettings | None = None,
        timeout_ms: int | None = None,
        move_history: list[tuple[int, int, int]] | None = None,
    ) -> tuple[int, int] | None:
        return self.analyze(
            board,
            own_color=own_color,
            settings=settings,
            timeout_ms=timeout_ms,
            move_history=move_history,
        ).move

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is None:
            return
        try:
            if process.poll() is None and process.stdin is not None:
                process.stdin.write("END\n")
                process.stdin.flush()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()

    def _read_output(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            self._lines.put(line.rstrip("\n"))

    def _send(self, command: str) -> None:
        process = self.process
        if process is None or process.stdin is None or process.poll() is not None:
            raise RuntimeError("引擎进程未运行")
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def _read_until_start_ready(self) -> None:
        deadline = time.monotonic() + 8
        startup_lines: list[str] = []
        while time.monotonic() < deadline:
            try:
                line = self._lines.get(timeout=0.2)
            except queue.Empty:
                process = self.process
                if process is not None and process.poll() is not None:
                    raise RuntimeError("engine process exited during startup")
                continue
            startup_lines.append(line)
            if line == "OK":
                return
        raise TimeoutError(f"引擎启动超时：{startup_lines}")

    def _read_analysis_lines(self) -> list[str]:
        deadline = time.monotonic() + max(2.0, self.timeout_ms / 1000 + 1.0)
        lines: list[str] = []
        final_move_pattern = re.compile(r"^\s*\d+\s*,\s*\d+\s*$")
        while time.monotonic() < deadline:
            try:
                line = self._lines.get(timeout=0.2)
            except queue.Empty:
                process = self.process
                if process is None or process.poll() is not None:
                    raise RuntimeError("引擎进程已停止")
                continue
            lines.append(line)
            if final_move_pattern.match(line):
                return lines
        raise TimeoutError(f"引擎分析超时，已收到 {len(lines)} 行输出")

    def _drain_pending_lines(self) -> None:
        while True:
            try:
                self._lines.get_nowait()
            except queue.Empty:
                return
