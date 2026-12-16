"""Generic PGN parsing with board-aware UCI conversion."""

from dataclasses import dataclass
from typing import TextIO

import chess.pgn


@dataclass(frozen=True)
class ParsedGame:
    """Headers and mainline moves produced by python-chess."""

    headers: dict[str, str]
    moves: tuple[str, ...]
    malformed: bool


class PgnParser:
    """Parse individual games from an open PGN stream."""

    def parse(self, pgn_file: TextIO) -> ParsedGame | None:
        """Parse the next game from the stream."""

        game = chess.pgn.read_game(pgn_file)
        if game is None:
            return None

        board = game.board()
        moves = []
        for move in game.mainline_moves():
            moves.append(board.uci(move))
            board.push(move)

        return ParsedGame(
            headers=dict(game.headers),
            moves=tuple(moves),
            malformed=bool(game.errors),
        )
