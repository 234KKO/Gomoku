from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UiViewState:
    status_text: str = ""
    recommendation_text: str = ""
    recommendation_source: str = "无"
    busy: bool = False
    thinking_text: str = "思考：空闲"
