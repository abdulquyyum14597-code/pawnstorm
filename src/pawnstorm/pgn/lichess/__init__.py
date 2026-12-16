"""Lichess-specific PGN archive loading."""

from pawnstorm.pgn.lichess.loader import LichessLoader
from pawnstorm.pgn.lichess.result import LichessLoadResult

__all__ = ["LichessLoader", "LichessLoadResult"]
