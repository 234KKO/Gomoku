import gzip
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from .counterbook import parse_gomocalc_moves
from .game_logic import MoveHistory


RENJUNET_DOWNLOAD_URL = "https://gomoku.renju.net/game/download/"


@dataclass(frozen=True)
class RenjuNetGame:
    id: str | None
    attrs: dict[str, str]
    move_text: str
    history: MoveHistory


def download_renjunet_database(
    target_path: str | Path,
    url: str = RENJUNET_DOWNLOAD_URL,
    timeout: int = 60,
) -> Path:
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=timeout) as response:
        target.write_bytes(response.read())
    return target


def iter_renjunet_games(path: str | Path, limit: int | None = None) -> list[RenjuNetGame]:
    games: list[RenjuNetGame] = []
    with _open_xml(path) as file:
        for _event, element in ET.iterparse(file, events=("end",)):
            if _strip_namespace(element.tag) != "game":
                continue

            move_text = _game_move_text(element)
            history = renjunet_move_text_to_history(move_text)
            games.append(
                RenjuNetGame(
                    id=element.attrib.get("id"),
                    attrs=dict(element.attrib),
                    move_text=move_text,
                    history=history,
                )
            )
            element.clear()
            if limit is not None and len(games) >= limit:
                break
    return games


def renjunet_move_text_to_history(move_text: str, board_size: int = 15) -> MoveHistory:
    return parse_gomocalc_moves(move_text, board_size=board_size)


def opening_candidates_from_games(
    games,
    prefix: MoveHistory,
    min_count: int = 1,
    max_candidates: int | None = None,
) -> list[tuple[tuple[int, int], int]]:
    prefix_key = tuple(prefix)
    counter: Counter[tuple[int, int]] = Counter()
    for game in games:
        history = game.history
        if len(history) <= len(prefix_key):
            continue
        if tuple(history[: len(prefix_key)]) != prefix_key:
            continue
        row, col, _stone = history[len(prefix_key)]
        counter[(row, col)] += 1

    candidates = [
        (move, count)
        for move, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        if count >= min_count
    ]
    if max_candidates is not None:
        return candidates[:max_candidates]
    return candidates


def _open_xml(path: str | Path):
    source = Path(path)
    if source.suffix.lower() == ".gz":
        return gzip.open(source, "rb")
    with source.open("rb") as file:
        magic = file.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(source, "rb")
    return source.open("rb")


def _game_move_text(element: ET.Element) -> str:
    for child in element:
        if _strip_namespace(child.tag) == "move":
            return (child.text or "").strip()
    return ""


def _strip_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]
