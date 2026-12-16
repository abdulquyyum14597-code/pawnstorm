"""Lichess-specific PGN archive loading."""

from chess_lm.pgn.lichess.loader import LichessLoader
from chess_lm.pgn.lichess.result import LichessLoadResult

__all__ = ["LichessLoader", "LichessLoadResult"]
