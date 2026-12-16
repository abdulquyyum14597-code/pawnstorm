"""Results produced by loading a Lichess archive."""

from dataclasses import dataclass

from chess_lm.game import Game


@dataclass(frozen=True)
class LichessLoadResult:
    """Accepted games and counts for each rejection reason."""

    games: tuple[Game, ...]
    rejection_counts: dict[str, int]

    @property
    def accepted_count(self) -> int:
        return len(self.games)
