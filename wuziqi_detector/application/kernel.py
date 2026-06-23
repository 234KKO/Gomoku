from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from wuziqi_detector.application.commands import (
    AcceptRecommendationCommand,
    ApplicationCommand,
    ObserveBoardCommand,
    StartRecommendationCommand,
)
from wuziqi_detector.application.state import ApplicationState
from wuziqi_detector.application.view_state import UiViewState
from wuziqi_detector.domain.events import BoardDetected, RecommendationFinished, RecommendationStarted
from wuziqi_detector.domain.model import BoardSnapshot

if TYPE_CHECKING:
    from wuziqi_detector.application.effects import ApplicationEffect
else:
    ApplicationEffect: TypeAlias = Any


@dataclass(frozen=True)
class KernelUpdate:
    state: ApplicationState
    view: UiViewState
    events: tuple[object, ...] = ()
    effects: tuple[ApplicationEffect, ...] = ()


class ApplicationKernel:
    def __init__(self, initial_state: ApplicationState | None = None):
        self._state = initial_state or ApplicationState.initial()

    @classmethod
    def initial(cls) -> ApplicationKernel:
        return cls(ApplicationState.initial())

    @property
    def state(self) -> ApplicationState:
        return self._state

    def handle(self, command: ApplicationCommand) -> KernelUpdate:
        if isinstance(command, StartRecommendationCommand):
            return self._handle_start_recommendation(command)
        if isinstance(command, AcceptRecommendationCommand):
            return self._handle_accept_recommendation(command)
        if isinstance(command, ObserveBoardCommand):
            return self._handle_observe_board(command)
        raise TypeError(f"unsupported command: {type(command)!r}")

    def _replace_state(self, *, recommendation=None) -> None:
        self._state = ApplicationState(
            board=self._state.board,
            recommendation=recommendation if recommendation is not None else self._state.recommendation,
            thinking=self._state.thinking,
            auto_play=self._state.auto_play,
            capture=self._state.capture,
        )

    def _handle_start_recommendation(self, command: StartRecommendationCommand) -> KernelUpdate:
        recommendation = self._state.recommendation.start_next()
        self._replace_state(recommendation=recommendation)
        event = RecommendationStarted(request_id=recommendation.request_id, reason=command.reason)
        return KernelUpdate(state=self._state, view=UiViewState(thinking_text="思考中"), events=(event,))

    def _handle_accept_recommendation(self, command: AcceptRecommendationCommand) -> KernelUpdate:
        before = self._state.recommendation
        recommendation = before.accept_result(command.request_id, command.result)
        if recommendation is before:
            return KernelUpdate(state=self._state, view=UiViewState(), events=())
        self._replace_state(recommendation=recommendation)
        event = RecommendationFinished(request_id=command.request_id, result=command.result)
        return KernelUpdate(
            state=self._state,
            view=UiViewState(recommendation_text=str(command.result.move)),
            events=(event,),
        )

    def _handle_observe_board(self, command: ObserveBoardCommand) -> KernelUpdate:
        board_found = command.snapshot.found and command.snapshot.stones is not None
        if board_found:
            board = BoardSnapshot.from_board(command.snapshot.stones, command.move_history)
            self._state = self._state.with_board(board)
            status = "检测成功"
        else:
            status = "未检测到完整 15x15 棋盘"
        event = BoardDetected(found=board_found, method=command.snapshot.method)
        return KernelUpdate(state=self._state, view=UiViewState(status_text=status), events=(event,))
