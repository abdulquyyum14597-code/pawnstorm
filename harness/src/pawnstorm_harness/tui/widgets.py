"""Board and evaluation widgets used by the broadcast frontend."""

import math

import chess
from rich.style import Style
from rich.text import Text
from textual.widgets import Static

from pawnstorm_harness.match import MoveRecord, PositionEvaluation

_PIECES = {
    "K": "♔",
    "Q": "♕",
    "R": "♖",
    "B": "♗",
    "N": "♘",
    "P": "♙",
    "k": "♚",
    "q": "♛",
    "r": "♜",
    "b": "♝",
    "n": "♞",
    "p": "♟",
}
_IVORY = "#eee8d8"


class EvaluationBar(Static):
    """Board-height White/Black advantage bar."""

    def __init__(self) -> None:
        super().__init__(id="evaluation-bar")
        self._evaluation: PositionEvaluation | None = None
        self._pending = False
        self._compact = False

    def set_compact(self, compact: bool) -> None:
        if self._compact != compact:
            self._compact = compact
            self.set_class(compact, "compact")
            self.refresh(layout=True)

    def show_evaluation(
        self, evaluation: PositionEvaluation | None, *, pending: bool
    ) -> None:
        self._evaluation = evaluation
        self._pending = pending
        self.refresh()

    def _white_fraction(self) -> float:
        evaluation = self._evaluation
        if evaluation is None:
            return 0.5
        if evaluation.terminal is not None:
            if evaluation.winner is None:
                return 0.5
            return 1.0 if evaluation.winner == chess.WHITE else 0.0
        if evaluation.mate is not None:
            return 1.0 if evaluation.mate > 0 else 0.0
        assert evaluation.centipawns is not None
        return 0.5 + math.atan(evaluation.centipawns / 400) / math.pi

    def render(self) -> Text:
        height = 8 if self._compact else 17
        width = 6 if self._compact else 8
        white_rows = round(self._white_fraction() * height)
        boundary = height - white_rows
        label = (
            "…"
            if self._pending
            else self._evaluation.label
            if self._evaluation is not None
            else "N/A"
        )
        label_row = min(height - 1, max(0, boundary))
        output = Text()
        for row in range(height):
            white_region = row >= boundary
            background = _IVORY if white_region else "#111714"
            foreground = "#111714" if white_region else _IVORY
            cell = (
                f"{label:^{width}}"[:width]
                if row == label_row
                else "━" * width
                if row == boundary - 1 and 0 < boundary < height
                else " " * width
            )
            output.append(
                cell,
                style=Style(color=foreground, bgcolor=background, bold=True),
            )
            if row < height - 1:
                output.append("\n")
        return output


class ChessBoard(Static):
    """Checkerboard oriented from the model side."""

    def __init__(self, model_white: bool) -> None:
        super().__init__(id="board")
        self._model_white = model_white
        self._board = chess.Board()
        self._viewed_move: chess.Move | None = None
        self._compact = False

    def set_compact(self, compact: bool) -> None:
        if self._compact != compact:
            self._compact = compact
            self.refresh(layout=True)

    def show_position(self, board: chess.Board, viewed_move: MoveRecord | None) -> None:
        self._board = board
        self._viewed_move = (
            chess.Move.from_uci(viewed_move.uci) if viewed_move is not None else None
        )
        self.refresh()

    def render(self) -> Text:
        ranks = range(7, -1, -1) if self._model_white else range(8)
        files = range(8) if self._model_white else range(7, -1, -1)
        output = Text()
        rows_per_rank = 1 if self._compact else 2
        for rank in ranks:
            for subrow in range(rows_per_rank):
                output.append(
                    f"{rank + 1} " if subrow == 0 else "  ", style="bold #8da098"
                )
                for file_index in files:
                    square = chess.square(file_index, rank)
                    background = self._square_background(square, rank, file_index)
                    piece = self._board.piece_at(square)
                    glyph = _PIECES[piece.symbol()] if piece is not None else " "
                    content = (
                        f" {glyph}  "
                        if self._compact
                        else f"  {glyph}  "
                        if subrow == 1
                        else "     "
                    )
                    foreground = (
                        "#f8f1df" if piece is None or piece.color else "#101916"
                    )
                    output.append(
                        content,
                        style=Style(color=foreground, bgcolor=background, bold=True),
                    )
                output.append("\n")
        output.append("  ")
        for file_index in files:
            label = (
                f" {chess.FILE_NAMES[file_index]}  "
                if self._compact
                else f"  {chess.FILE_NAMES[file_index]}  "
            )
            output.append(label, style="bold #8da098")
        return output

    def _square_background(self, square: int, rank: int, file_index: int) -> str:
        if self._viewed_move is not None:
            if square == self._viewed_move.from_square:
                return "#71877b"
            if square == self._viewed_move.to_square:
                return "#9bad9e"
        return "#d8cfb7" if (rank + file_index) % 2 else "#315047"
