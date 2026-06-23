from __future__ import annotations

from typing import TYPE_CHECKING, Any

from wuziqi_detector.game_logic import format_move

if TYPE_CHECKING:
    from wuziqi_detector.engine import EngineAnalysis
else:
    EngineAnalysis = Any


def format_move_sequence(moves, limit=5, separator=" -> "):
    shown = list(moves[:limit])
    text = separator.join(format_move(move) for move in shown)
    if len(moves) > limit:
        text += " ..."
    return text or "无"


def format_analysis_summary(analysis: EngineAnalysis | None) -> str:
    if analysis is None:
        return ""

    parts: list[str] = []
    if analysis.lines:
        latest = analysis.lines[0]
        parts.append(f"评估：{latest.eval_text}（深度 {latest.depth}）")
        if latest.pv:
            parts.append(f"主变：{format_move_sequence(latest.pv, limit=6)}")
    if analysis.candidates:
        parts.append(f"候选：{format_move_sequence(analysis.candidates, limit=5, separator='  ')}")
    return "\n".join(parts)
