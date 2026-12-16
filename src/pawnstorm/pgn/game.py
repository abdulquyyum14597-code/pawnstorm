"""Games loaded from ordinary PGN files."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PgnGame:
    """PGN headers and mainline moves in UCI notation."""

    headers: dict[str, str]
    moves: tuple[str, ...]


@dataclass(frozen=True)
class PgnLoadResult:
    """Games loaded from a PGN file and its malformed-game count."""

    games: tuple[PgnGame, ...]
    malformed_count: int
