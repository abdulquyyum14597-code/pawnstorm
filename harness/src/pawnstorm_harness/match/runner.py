"""Match orchestration independent of concrete players and Textual."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import chess

from pawnstorm_harness.config import MatchSettings
from pawnstorm_harness.match.records import DecisionTrace, PositionEvaluation
from pawnstorm_harness.match.session import MatchSession


class ModelPlayer(Protocol):
    """Inference behavior required by the match runner."""

    @property
    def device_label(self) -> str: ...

    def choose(
        self, board: chess.Board, move_history: tuple[str, ...]
    ) -> tuple[chess.Move, DecisionTrace]: ...


class EnginePlayer(Protocol):
    """Opponent and evaluation behavior required by the match runner."""

    def choose(self, board: chess.Board, nodes: int) -> chess.Move: ...

    def evaluate(self, board: chess.Board, nodes: int) -> PositionEvaluation: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class MoveChoice:
    """A calculated move ready to apply to deterministic session state."""

    move: chess.Move
    actor: Literal["model", "engine"]
    evaluation: PositionEvaluation
    decision: DecisionTrace | None = None


class MatchRunner(Protocol):
    """Match behavior consumed by the Textual frontend."""

    settings: MatchSettings
    weights_path: Path
    device_label: str
    session: MatchSession

    def advance(self) -> MoveChoice: ...

    def apply(self, choice: MoveChoice) -> None: ...

    def restart(self) -> None: ...


class ChessMatchRunner:
    """Coordinates one model player and one serialized engine player."""

    def __init__(
        self,
        *,
        settings: MatchSettings,
        weights_path: Path,
        model: ModelPlayer,
        engine: EnginePlayer,
    ) -> None:
        self.settings = settings
        self.weights_path = weights_path
        self.device_label = model.device_label
        self.session = MatchSession()
        self._model = model
        self._engine = engine

    def advance(self) -> MoveChoice:
        board = self.session.live_board()
        actor: Literal["model", "engine"]
        if board.turn == self.settings.model_is_white:
            history = tuple(record.uci for record in self.session.moves)
            move, decision = self._model.choose(board, history)
            actor = "model"
        else:
            move = self._engine.choose(board, self.settings.nodes)
            decision = None
            actor = "engine"
        after = board.copy(stack=False)
        after.push(move)
        evaluation = self._engine.evaluate(after, self.settings.eval_nodes)
        return MoveChoice(move, actor, evaluation, decision)

    def apply(self, choice: MoveChoice) -> None:
        self.session.append_live_move(
            choice.move,
            actor=choice.actor,
            evaluation=choice.evaluation,
            decision=choice.decision,
        )

    def restart(self) -> None:
        self.session = MatchSession()

    def close(self) -> None:
        self._engine.close()
