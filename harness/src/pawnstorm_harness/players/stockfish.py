"""Stockfish opponent and evaluator adapter."""

import shutil
from pathlib import Path

import chess
import chess.engine

from pawnstorm_harness.match import PositionEvaluation


def find_stockfish(requested: Path | None) -> str:
    """Resolve an explicit executable or find Stockfish on PATH."""

    candidate = "stockfish" if requested is None else str(requested)
    resolved = shutil.which(candidate)
    if resolved is None:
        detail = (
            "Stockfish not found; install it or pass --stockfish PATH"
            if requested is None
            else f"Stockfish executable not found: {requested}"
        )
        raise FileNotFoundError(detail)
    return resolved


class StockfishPlayer:
    """One serialized engine process used for both play and evaluation."""

    def __init__(self, engine: chess.engine.SimpleEngine) -> None:
        self._engine = engine
        self._closed = False

    @classmethod
    def open(cls, executable: str) -> "StockfishPlayer":
        return cls(chess.engine.SimpleEngine.popen_uci(executable))

    def choose(self, board: chess.Board, nodes: int) -> chess.Move:
        result = self._engine.play(board, chess.engine.Limit(nodes=nodes))
        if result.move is None:
            raise RuntimeError("Stockfish returned no move")
        return result.move

    def evaluate(self, board: chess.Board, nodes: int) -> PositionEvaluation:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            label = (
                "1–0"
                if outcome.winner == chess.WHITE
                else "0–1"
                if outcome.winner == chess.BLACK
                else "DRAW"
            )
            return PositionEvaluation(terminal=label, winner=outcome.winner)
        info = self._engine.analyse(board, chess.engine.Limit(nodes=nodes))
        score = info.get("score")
        if not isinstance(score, chess.engine.PovScore):
            raise RuntimeError("Stockfish analysis returned no score")
        white_score = score.pov(chess.WHITE)
        mate = white_score.mate()
        if mate is not None:
            return PositionEvaluation(mate=mate)
        centipawns = white_score.score()
        if centipawns is None:
            raise RuntimeError("Stockfish analysis returned an unusable score")
        return PositionEvaluation(centipawns=centipawns)

    def close(self) -> None:
        if not self._closed:
            self._engine.quit()
            self._closed = True
