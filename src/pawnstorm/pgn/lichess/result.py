"""Results produced by loading a Lichess archive."""

from dataclasses import dataclass

from pawnstorm.game import Game


@dataclass(frozen=True)
class LichessLoadResult:
    """Accepted games and counts for each rejection reason."""

    games: tuple[Game, ...]
    rejection_counts: dict[str, int]

    @property
    def accepted_count(self) -> int:
        return len(self.games)
