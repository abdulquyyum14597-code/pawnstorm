import chess
import pytest
from pawnstorm_harness import (
    DecisionTrace,
    MatchSession,
    MoveCandidate,
    PositionEvaluation,
)
from pydantic import ValidationError


def test_session_preserves_exact_historical_decisions_and_cumulative_rejections() -> (
    None
):
    session = MatchSession()
    first_trace = DecisionTrace(
        candidates=(MoveCandidate(uci="e2e4", san="e4", probability=0.4),),
        selected_rank=3,
        rejected_this_move=2,
    )
    session.append_live_move(
        chess.Move.from_uci("e2e4"),
        actor="model",
        evaluation=PositionEvaluation(centipawns=20),
        decision=first_trace,
    )
    session.append_live_move(
        chess.Move.from_uci("e7e5"),
        actor="engine",
        evaluation=PositionEvaluation(centipawns=0),
    )
    second_trace = DecisionTrace(
        candidates=(MoveCandidate(uci="g1f3", san="Nf3", probability=0.3),),
        selected_rank=2,
        rejected_this_move=1,
    )
    session.append_live_move(
        chess.Move.from_uci("g1f3"),
        actor="model",
        evaluation=PositionEvaluation(centipawns=15),
        decision=second_trace,
    )
    session.append_live_move(
        chess.Move.from_uci("b8c6"),
        actor="engine",
        evaluation=PositionEvaluation(centipawns=5),
    )

    assert session.rejected_total == 3
    assert session.viewed_decision is not None
    assert session.viewed_decision.candidates[0].uci == "g1f3"
    assert session.viewed_decision.rejected_this_move == 1
    assert session.viewed_decision.rejected_total == 3
    assert session.previous()
    assert session.previous()
    assert session.viewed_move is not None
    assert session.viewed_move.uci == "e7e5"
    assert session.viewed_decision is not None
    assert session.viewed_decision.candidates[0].uci == "e2e4"
    assert session.viewed_decision.rejected_this_move == 2
    assert session.viewed_decision.rejected_total == 2
    assert session.previous()
    assert session.previous()
    assert session.viewed_decision is None
    with pytest.raises(ValidationError, match="exactly one score kind"):
        PositionEvaluation(centipawns=0, mate=1)
    with pytest.raises(ValidationError, match="only terminal evaluations"):
        PositionEvaluation(centipawns=0, winner=chess.WHITE)


def test_session_refuses_append_while_reviewing() -> None:
    session = MatchSession()
    session.append_live_move(
        chess.Move.from_uci("e2e4"),
        actor="model",
        evaluation=PositionEvaluation(centipawns=0),
    )
    assert session.previous()

    try:
        session.append_live_move(
            chess.Move.from_uci("e7e5"),
            actor="engine",
            evaluation=PositionEvaluation(centipawns=0),
        )
    except ValueError as error:
        assert "reviewing" in str(error)
    else:
        raise AssertionError("append should fail while reviewing")
