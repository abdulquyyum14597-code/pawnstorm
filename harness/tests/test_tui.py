import asyncio
from pathlib import Path

import chess
from pawnstorm_harness import (
    DecisionTrace,
    MatchSession,
    MoveCandidate,
    PositionEvaluation,
    RejectedToken,
)
from pawnstorm_harness.config import MatchSettings
from pawnstorm_harness.match import MoveChoice
from pawnstorm_harness.tui import BroadcastApp
from textual.content import Content
from textual.widgets import Button, Static


class FakeRunner:
    def __init__(self) -> None:
        self.settings = MatchSettings(delay=30)
        self.weights_path = Path("test.weights.pt")
        self.device_label = "cpu"
        self.restart_count = 0
        self.session = MatchSession()
        self.session.append_live_move(
            chess.Move.from_uci("e2e4"),
            actor="model",
            evaluation=PositionEvaluation(centipawns=10),
            decision=DecisionTrace(
                candidates=(
                    MoveCandidate(uci="e2e4", san="e4", probability=0.30),
                    MoveCandidate(uci="d2d4", san="d4", probability=0.20),
                    MoveCandidate(uci="g1f3", san="Nf3", probability=0.10),
                    MoveCandidate(uci="c2c4", san="c4", probability=0.05),
                    MoveCandidate(uci="b1c3", san="Nc3", probability=0.04),
                ),
                selected_rank=3,
                rejected_this_move=2,
                highest_rejected=RejectedToken(
                    token="<bos>", probability=0.4, reason="special/result token"
                ),
            ),
        )
        self.session.append_live_move(
            chess.Move.from_uci("e7e5"),
            actor="engine",
            evaluation=PositionEvaluation(centipawns=0),
        )

    def advance(self) -> MoveChoice:
        raise AssertionError("test must not advance live match")

    def apply(self, choice: MoveChoice) -> None:
        raise AssertionError(f"unexpected choice: {choice}")

    def restart(self) -> None:
        self.restart_count += 1
        self.session = MatchSession()


def test_broadcast_flow_and_compact_diagnostics_remain_usable() -> None:
    runner = FakeRunner()
    app = BroadcastApp(runner)
    runner_identity = id(runner)
    weights_path = runner.weights_path

    async def exercise() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            diagnostics = app.query_one("#diagnostics", Static)
            transport = app.query_one("#transport")
            board = app.query_one("#board")
            ledger = app.query_one("#ledger-scroll")
            rendered = diagnostics.render()
            assert isinstance(rendered, Content)
            assert "REJECTED  2 this / 2 game" in rendered.plain
            assert "TOP 5" in rendered.plain
            assert "RESULT" in rendered.plain
            assert diagnostics.content_region.height >= len(rendered.plain.splitlines())
            assert diagnostics.region.bottom <= transport.region.y
            assert board.region.height == 9
            assert ledger.region.height >= 1
            assert max(button.region.right for button in app.query(Button)) <= 80

            await pilot.press("a")
            assert app.autoplay
            await pilot.press("left")
            assert not app.autoplay
            assert runner.session.cursor == 1
            await pilot.press("end")
            assert not app.autoplay
            assert runner.session.at_live_edge
            await pilot.press("r")
            assert runner.restart_count == 1
            assert id(app.runner) == runner_identity
            assert runner.weights_path == weights_path
            assert runner.session.moves == ()
            await pilot.press("w")

    asyncio.run(exercise())
    assert app.return_value is True
