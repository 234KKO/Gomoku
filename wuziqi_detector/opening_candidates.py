import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .opening_book import code_to_move


EXPECTED_OPENINGS_26 = (
    "寒星",
    "疏星",
    "花月",
    "残月",
    "金星",
    "松月",
    "新月",
    "瑞星",
    "山月",
    "溪月",
    "雨月",
    "丘月",
    "游星",
    "长星",
    "峡月",
    "水月",
    "恒星",
    "流星",
    "云月",
    "浦月",
    "岚月",
    "银月",
    "明星",
    "斜月",
    "名月",
    "彗星",
)

FAMILY_WHITE2 = {
    "direct": "h9",
    "indirect": "i9",
}

VALID_VERDICTS = {
    "black_win",
    "black_advantage",
    "balanced",
    "black_disadvantage",
    "black_loss",
    "unknown",
}


@dataclass(frozen=True)
class OpeningCandidate:
    opening: str
    family: str
    black3: str
    white2: str
    white4: str
    black5: str
    verdict: str
    source: str
    verified: bool
    note: str = ""

    @property
    def prefix_after_black5(self) -> str:
        return f"h8{self.white2}{self.black3}{self.white4}{self.black5}".lower()


def load_opening_candidates(path: str | Path) -> list[OpeningCandidate]:
    source = Path(path)
    candidates: list[OpeningCandidate] = []
    if not source.exists():
        return candidates

    with source.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            candidates.extend(_candidates_from_row(row, line_number))
    return candidates


def opening_candidate_summary(candidates: Iterable[OpeningCandidate]) -> dict:
    rows = list(candidates)
    present = sorted({candidate.opening for candidate in rows}, key=_opening_sort_key)
    missing = [opening for opening in EXPECTED_OPENINGS_26 if opening not in set(present)]
    verdict_counts = {verdict: 0 for verdict in sorted(VALID_VERDICTS)}
    for candidate in rows:
        verdict_counts[candidate.verdict] = verdict_counts.get(candidate.verdict, 0) + 1
    return {
        "total_candidates": len(rows),
        "present_openings": present,
        "missing_openings": missing,
        "verdict_counts": {key: value for key, value in verdict_counts.items() if value},
    }


def _candidates_from_row(row: dict, line_number: int) -> list[OpeningCandidate]:
    black5_values = row["black5"]
    if isinstance(black5_values, list):
        return [_candidate_from_row({**row, "black5": black5}, line_number) for black5 in black5_values]
    return [_candidate_from_row(row, line_number)]


def _candidate_from_row(row: dict, line_number: int) -> OpeningCandidate:
    family = str(row["family"]).strip().lower()
    if family not in FAMILY_WHITE2:
        raise ValueError(f"invalid family at line {line_number}: {family!r}")
    verdict = str(row.get("verdict", "unknown")).strip().lower()
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"invalid verdict at line {line_number}: {verdict!r}")

    white2 = str(row.get("white2", FAMILY_WHITE2[family])).strip().lower()
    black3 = str(row["black3"]).strip().lower()
    white4 = str(row["white4"]).strip().lower()
    black5 = str(row["black5"]).strip().lower()
    for code in ("h8", white2, black3, white4, black5):
        code_to_move(code)

    return OpeningCandidate(
        opening=str(row["opening"]).strip(),
        family=family,
        black3=black3,
        white2=white2,
        white4=white4,
        black5=black5,
        verdict=verdict,
        source=str(row.get("source", "")),
        verified=bool(row.get("verified", False)),
        note=str(row.get("note", "")),
    )


def _opening_sort_key(opening: str) -> tuple[int, str]:
    try:
        return EXPECTED_OPENINGS_26.index(opening), opening
    except ValueError:
        return len(EXPECTED_OPENINGS_26), opening
