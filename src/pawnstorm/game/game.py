"""Source-neutral chess game domain objects."""

from dataclasses import dataclass
from enum import StrEnum


class GameResult(StrEnum):
    """A recognized completed chess game result."""

    WHITE_WIN = "1-0"
    BLACK_WIN = "0-1"
    DRAW = "1/2-1/2"


@dataclass(frozen=True)
class Game:
    """A source-neutral completed chess game in UCI notation."""

    game_id: str
    moves: tuple[str, ...]
    result: GameResult
