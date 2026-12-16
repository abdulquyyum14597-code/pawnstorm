from pathlib import Path

import chess
from pawnstorm_harness import (
    DecisionTrace,
    MatchSession,
    MoveCandidate,
    PositionEvaluation,
)
from pawnstorm_harness.config import MatchSettings
from pawnstorm_harness.match import ChessMatchRunner


class FakeModel:
    device_label = "fake-device"

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def choose(
        self, board: chess.Board, move_history: tuple[str, ...]
    ) -> tuple[chess.Move, DecisionTrace]:
        self.calls.append((board.fen(), move_history))
        return chess.Move.from_uci("e2e4"), DecisionTrace(
            candidates=(MoveCandidate(uci="e2e4", san="e4", probability=0.5),),
            selected_rank=1,
            rejected_this_move=0,
        )


class FakeEngine:
    def __init__(self) -> None:
        self.choose_calls: list[tuple[str, int]] = []
        self.evaluate_calls: list[tuple[str, int]] = []
        self.closed = False

    def choose(self, board: chess.Board, nodes: int) -> chess.Move:
        self.choose_calls.append((board.fen(), nodes))
        return chess.Move.from_uci("e7e5")

    def evaluate(self, board: chess.Board, nodes: int) -> PositionEvaluation:
        self.evaluate_calls.append((board.fen(), nodes))
        return PositionEvaluation(centipawns=12)

    def close(self) -> None:
        self.closed = True


def test_runner_orchestrates_both_sides_through_one_engine_and_restarts() -> None:
    model = FakeModel()
    engine = FakeEngine()
    runner = ChessMatchRunner(
        settings=MatchSettings(model_color="white", nodes=73, eval_nodes=29),
        weights_path=Path("chosen.weights.pt"),
        model=model,
        engine=engine,
    )

    model_choice = runner.advance()
    assert model_choice.actor == "model"
    assert model.calls == [(chess.Board().fen(), ())]
    assert engine.choose_calls == []
    expected_after_model = chess.Board()
    expected_after_model.push_uci("e2e4")
    assert engine.evaluate_calls == [(expected_after_model.fen(), 29)]
    runner.apply(model_choice)

    engine_choice = runner.advance()
    assert engine_choice.actor == "engine"
    assert engine.choose_calls == [(expected_after_model.fen(), 73)]
    expected_after_engine = expected_after_model.copy()
    expected_after_engine.push_uci("e7e5")
    assert engine.evaluate_calls[-1] == (expected_after_engine.fen(), 29)
    runner.apply(engine_choice)
    assert [record.uci for record in runner.session.moves] == ["e2e4", "e7e5"]

    original_session = runner.session
    runner.restart()
    assert isinstance(runner.session, MatchSession)
    assert runner.session is not original_session
    assert runner.session.moves == ()
    assert runner.weights_path == Path("chosen.weights.pt")
    assert runner.device_label == "fake-device"

    runner.close()
    assert engine.closed
