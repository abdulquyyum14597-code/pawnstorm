"""Deterministic match timeline and review cursor."""

from typing import Literal

import chess

from pawnstorm_harness.match.records import (
    DecisionTrace,
    MoveRecord,
    PositionEvaluation,
)


class MatchSession:
    """A linear game timeline with an independent review cursor."""

    def __init__(self) -> None:
        self._moves: list[MoveRecord] = []
        self._cursor = 0
        self._result: str | None = None
        self._reason: str | None = None
        self._rejected_total = 0

    @property
    def moves(self) -> tuple[MoveRecord, ...]:
        return tuple(self._moves)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def live_ply(self) -> int:
        return len(self._moves)

    @property
    def at_live_edge(self) -> bool:
        return self._cursor == self.live_ply

    @property
    def result(self) -> str | None:
        return self._result

    @property
    def reason(self) -> str | None:
        return self._reason

    @property
    def is_terminal(self) -> bool:
        return self._reason is not None

    @property
    def rejected_total(self) -> int:
        return self._rejected_total

    @property
    def viewed_move(self) -> MoveRecord | None:
        return None if self._cursor == 0 else self._moves[self._cursor - 1]

    @property
    def viewed_evaluation(self) -> PositionEvaluation | None:
        move = self.viewed_move
        return None if move is None else move.evaluation

    @property
    def viewed_decision(self) -> DecisionTrace | None:
        for record in reversed(self._moves[: self._cursor]):
            if record.decision is not None:
                return record.decision
        return None

    def board_at_cursor(self) -> chess.Board:
        return self._board_after(self._cursor)

    def live_board(self) -> chess.Board:
        return self._board_after(self.live_ply)

    def append_live_move(
        self,
        move: chess.Move,
        *,
        actor: Literal["model", "engine"],
        evaluation: PositionEvaluation,
        decision: DecisionTrace | None = None,
    ) -> MoveRecord:
        if not self.at_live_edge:
            raise ValueError("cannot append while reviewing an earlier ply")
        if self.is_terminal:
            raise ValueError("cannot append to a terminal match")
        board = self.live_board()
        if move not in board.legal_moves:
            raise ValueError(f"illegal live move: {move.uci()}")
        if decision is not None:
            self._rejected_total += decision.rejected_this_move
            decision = decision.model_copy(
                update={"rejected_total": self._rejected_total}
            )
        record = MoveRecord(
            ply=self.live_ply + 1,
            uci=move.uci(),
            san=board.san(move),
            actor=actor,
            evaluation=evaluation,
            decision=decision,
        )
        board.push(move)
        self._moves.append(record)
        self._cursor = self.live_ply
        self._capture_terminal_board(board)
        return record

    def previous(self) -> bool:
        if self._cursor == 0:
            return False
        self._cursor -= 1
        return True

    def next(self) -> bool:
        if self.at_live_edge:
            return False
        self._cursor += 1
        return True

    def jump_to_live(self) -> None:
        self._cursor = self.live_ply

    def refresh_terminal_state(self) -> bool:
        self._capture_terminal_board(self.live_board())
        return self.is_terminal

    def _board_after(self, ply: int) -> chess.Board:
        if not 0 <= ply <= self.live_ply:
            raise ValueError(f"ply outside timeline: {ply}")
        board = chess.Board()
        for record in self._moves[:ply]:
            move = chess.Move.from_uci(record.uci)
            if move not in board.legal_moves:
                raise RuntimeError(
                    f"timeline contains illegal move at ply {record.ply}"
                )
            board.push(move)
        return board

    def _capture_terminal_board(self, board: chess.Board) -> None:
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            return
        self._result = outcome.result()
        self._reason = outcome.termination.name.replace("_", " ").title()
