import json
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable


class Signal(str, Enum):
    WHITE_FORCED_MATE = "white_forced_mate"
    BLACK_FORCED_LOSS = "black_forced_loss"
    WHITE_FORCED_LOSS = "white_forced_loss"
    BLACK_FORCED_MATE = "black_forced_mate"
    NO_FORCED_MATE_SEEN = "no_forced_mate_seen"
    NO_STEPS = "no_steps"
    OTHER = "other"


@dataclass(frozen=True)
class TriagedRow:
    row: dict
    signal: Signal
    last_color: str
    last_eval: str
    white_score: int | None

    @property
    def prefix(self) -> str:
        return str(self.row.get("initial_prefix", ""))

    @property
    def first_move(self) -> str:
        steps = self.row.get("steps") or []
        if not steps:
            return ""
        return str(steps[0].get("move", ""))

    @property
    def step_count(self) -> int:
        return len(self.row.get("steps") or [])


@dataclass(frozen=True)
class AvoidBookWriteSummary:
    candidates: int
    rejected_written: int
    anti_book_written: int
    skipped_invalid: int


GOOD_SIGNALS = {Signal.WHITE_FORCED_MATE, Signal.BLACK_FORCED_LOSS}
BAD_SIGNALS = {Signal.WHITE_FORCED_LOSS, Signal.BLACK_FORCED_MATE}
MOVE_RE = re.compile(r"[a-o](?:1[0-5]|[1-9])")


def load_selfplay_rows(path: str | Path) -> list[dict]:
    source = Path(path)
    rows: list[dict] = []
    with source.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(json.loads(line))
    return rows


def classify_selfplay_row(row: dict) -> TriagedRow:
    steps = row.get("steps") or []
    if not steps:
        return TriagedRow(row=row, signal=Signal.NO_STEPS, last_color="", last_eval="", white_score=None)

    last = steps[-1]
    color = str(last.get("color", "")).strip().lower()
    stop_reason = str(row.get("stop_reason", "")).strip().lower()
    if stop_reason == "black_win":
        return TriagedRow(row=row, signal=Signal.BLACK_FORCED_MATE, last_color="black", last_eval="win", white_score=None)
    if stop_reason == "white_win":
        return TriagedRow(row=row, signal=Signal.WHITE_FORCED_MATE, last_color="white", last_eval="win", white_score=None)

    eval_text = str(last.get("eval", "") or "").strip()
    eval_upper = eval_text.upper()
    if eval_upper.startswith("+M"):
        signal = Signal.WHITE_FORCED_MATE if color == "white" else Signal.BLACK_FORCED_MATE
        return TriagedRow(row=row, signal=signal, last_color=color, last_eval=eval_text, white_score=None)
    if eval_upper.startswith("-M"):
        signal = Signal.WHITE_FORCED_LOSS if color == "white" else Signal.BLACK_FORCED_LOSS
        return TriagedRow(row=row, signal=signal, last_color=color, last_eval=eval_text, white_score=None)

    score = _parse_int(eval_text)
    if score is None:
        return TriagedRow(row=row, signal=Signal.OTHER, last_color=color, last_eval=eval_text, white_score=None)
    white_score = score if color == "white" else -score
    return TriagedRow(
        row=row,
        signal=Signal.NO_FORCED_MATE_SEEN,
        last_color=color,
        last_eval=eval_text,
        white_score=white_score,
    )


def format_triage_report(rows: Iterable[dict], input_label: str, title: str = "Selfplay") -> str:
    triaged = [classify_selfplay_row(row) for row in rows]
    stop_counts = Counter(str(item.row.get("stop_reason", "")) for item in triaged)
    signal_counts = Counter(item.signal for item in triaged)
    good = [item for item in triaged if item.signal in GOOD_SIGNALS]
    bad = [item for item in triaged if item.signal in BAD_SIGNALS]
    study = sorted(
        (item for item in triaged if item.signal == Signal.NO_FORCED_MATE_SEEN),
        key=lambda item: abs(item.white_score or 0),
    )

    lines = [f"# {title} Triage", "", f"Input: `{input_label}`", "", f"Total jobs: {len(triaged)}", ""]
    lines.append("Stop counts:")
    lines.append("")
    for stop, count in sorted(stop_counts.items()):
        lines.append(f"- `{stop}`: {count}")
    lines.append("")
    lines.append("Signal counts after checking the side to move on the final eval:")
    lines.append("")
    core_labels = [
        (Signal.WHITE_FORCED_MATE, "White forced mate"),
        (Signal.BLACK_FORCED_LOSS, "Black forced loss"),
        (Signal.WHITE_FORCED_LOSS, "White forced loss"),
        (Signal.BLACK_FORCED_MATE, "Black forced mate"),
        (Signal.NO_FORCED_MATE_SEEN, "No forced mate seen"),
    ]
    extra_labels = [
        (Signal.NO_STEPS, "No steps"),
        (Signal.OTHER, "Other"),
    ]
    for signal, label in core_labels:
        lines.append(f"- {label}: {signal_counts.get(signal, 0)}")
    for signal, label in extra_labels:
        count = signal_counts.get(signal, 0)
        if count:
            lines.append(f"- {label}: {count}")

    lines.extend(["", "## Promising"])
    if good:
        lines.extend(["", "| Prefix | First Reply | Signal |", "| --- | --- | --- |"])
        for item in good:
            lines.append(f"| `{item.prefix}` | `{item.first_move}` | {_signal_text(item)} |")
    else:
        lines.extend(["", "No white-side counterexample was found."])

    lines.extend(["", "## Study Only"])
    if study:
        lines.extend(["", "| Prefix | Last Eval |", "| --- | ---: |"])
        for item in study:
            lines.append(f"| `{item.prefix}` | `{item.white_score}` |")
    else:
        lines.extend(["", "No no-mate survivors were found."])

    lines.extend(["", "## Avoid For Now"])
    if bad:
        lines.extend(["", "| Prefix | Signal |", "| --- | --- |"])
        for item in bad:
            lines.append(f"| `{item.prefix}` | {_signal_text(item)} |")
    else:
        lines.extend(["", "No forced-mate signals against white were found."])

    return "\n".join(lines) + "\n"


def make_confirm_jobs(
    rows: Iterable[dict],
    source_name: str,
    max_plies: int,
    timeout_ms: int,
    survivor_limit: int = 0,
) -> list[dict]:
    triaged = [classify_selfplay_row(row) for row in rows]
    jobs: list[dict] = []
    for item in triaged:
        if item.signal not in GOOD_SIGNALS:
            continue
        jobs.append(
            {
                "id": f"{_confirm_prefix(item.signal)}-{_sanitize_id(item.prefix)}",
                "source": f"triage:{source_name}:{item.signal.value}_{item.last_eval}",
                "prefix": item.prefix,
                "max_plies": max_plies,
                "timeout_ms": timeout_ms,
            }
        )

    survivors = sorted(
        (item for item in triaged if item.signal == Signal.NO_FORCED_MATE_SEEN),
        key=lambda item: abs(item.white_score or 0),
    )
    for item in survivors[: max(0, survivor_limit)]:
        jobs.append(
            {
                "id": f"confirm-survivor-{_sanitize_id(item.prefix)}",
                "source": f"triage:{source_name}:max_plies_eval_{item.white_score}",
                "prefix": item.prefix,
                "max_plies": max_plies,
                "timeout_ms": timeout_ms,
            }
        )
    return jobs


def write_confirm_jobs(path: str | Path, jobs: Iterable[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as file:
        for job in jobs:
            file.write(json.dumps(job, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_avoid_book_entries(
    rows: Iterable[dict],
    rejected_path: str | Path,
    anti_book_path: str | Path,
    source_name: str,
    verification_path: str | Path,
) -> AvoidBookWriteSummary:
    rejected_rows: list[dict] = []
    anti_rows: list[dict] = []
    skipped_invalid = 0

    for item in (classify_selfplay_row(row) for row in rows):
        if item.signal not in BAD_SIGNALS:
            continue
        prefix, bad_move = _split_last_move(item.prefix)
        if prefix is None or bad_move is None:
            skipped_invalid += 1
            continue

        reason = _avoid_reason(item.signal)
        signal = _avoid_signal(item)
        verification = str(verification_path).replace("\\", "/")
        rejected_rows.append(
            {
                "prefix": prefix,
                "reply": bad_move,
                "color": "white",
                "reason": reason,
                "signal": signal,
                "verification": verification,
                "source": source_name,
            }
        )
        anti_rows.append(
            {
                "prefix": prefix,
                "bad_move": bad_move,
                "reason": f"triage_{reason}",
                "black_eval": _avoid_black_eval(item),
                "source": source_name,
                "verification": verification,
            }
        )

    rejected_written = _append_jsonl_unique(rejected_path, rejected_rows, key_fields=("prefix", "reply", "color"))
    anti_book_written = _append_jsonl_unique(anti_book_path, anti_rows, key_fields=("prefix", "bad_move"))
    return AvoidBookWriteSummary(
        candidates=len(rejected_rows),
        rejected_written=rejected_written,
        anti_book_written=anti_book_written,
        skipped_invalid=skipped_invalid,
    )


def write_triage_report(path: str | Path, report: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding="utf-8")


def _signal_text(item: TriagedRow) -> str:
    color = item.last_color or "unknown"
    eval_text = item.last_eval or ""
    return f"{color}-to-move `{eval_text}`"


def _split_last_move(sequence: str) -> tuple[str | None, str | None]:
    moves = MOVE_RE.findall(sequence.strip().lower())
    if len(moves) < 2 or len(moves) % 2 != 0 or "".join(moves) != sequence.strip().lower():
        return None, None
    return "".join(moves[:-1]), moves[-1]


def _avoid_reason(signal: Signal) -> str:
    if signal == Signal.WHITE_FORCED_LOSS:
        return "confirm_white_forced_loss"
    if signal == Signal.BLACK_FORCED_MATE:
        return "confirm_black_forced_mate"
    return "confirm_forced_loss"


def _avoid_signal(item: TriagedRow) -> str:
    color = (item.last_color or "unknown").replace("-", "_")
    eval_text = (item.last_eval or "").replace(" ", "_")
    return f"{color}_to_move_{eval_text}"


def _avoid_black_eval(item: TriagedRow) -> str:
    if item.signal == Signal.WHITE_FORCED_LOSS:
        return f"{item.last_color}-to-move {item.last_eval}"
    return item.last_eval


def _append_jsonl_unique(path: str | Path, rows: Iterable[dict], key_fields: tuple[str, ...]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_keys: set[tuple] = set()
    if target.exists():
        with target.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                row = json.loads(line)
                existing_keys.add(tuple(row.get(field) for field in key_fields))

    written = 0
    with target.open("a", encoding="utf-8", newline="\n") as file:
        for row in rows:
            key = tuple(row.get(field) for field in key_fields)
            if key in existing_keys:
                continue
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            existing_keys.add(key)
            written += 1
    return written


def _confirm_prefix(signal: Signal) -> str:
    if signal == Signal.WHITE_FORCED_MATE:
        return "confirm-white-mate"
    if signal == Signal.BLACK_FORCED_LOSS:
        return "confirm-black-loss"
    return "confirm"


def _parse_int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _sanitize_id(text: str) -> str:
    value = re.sub(r"[^0-9A-Za-z_-]+", "-", text.strip())
    return value.strip("-") or "row"
