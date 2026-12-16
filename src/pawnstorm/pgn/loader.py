"""Loader for ordinary PGN files."""

from pathlib import Path

from pawnstorm.pgn.game import PgnGame, PgnLoadResult
from pawnstorm.pgn.parser import PgnParser


class PgnLoader:
    """Load mainline games from a PGN file without source-specific policy."""

    def __init__(self) -> None:
        self.parser = PgnParser()

    def load(self, pgn_path: str | Path, limit: int | None = None) -> PgnLoadResult:
        """Load up to ``limit`` valid games from a plain PGN file."""

        if limit is not None and limit < 0:
            raise ValueError("limit must not be negative")
        if limit == 0:
            return PgnLoadResult(games=(), malformed_count=0)

        games: list[PgnGame] = []
        malformed_count = 0

        with Path(pgn_path).open(encoding="utf-8") as pgn_file:
            while limit is None or len(games) < limit:
                parsed_game = self.parser.parse(pgn_file)
                if parsed_game is None:
                    break
                if parsed_game.malformed:
                    malformed_count += 1
                    continue

                games.append(
                    PgnGame(
                        headers=parsed_game.headers,
                        moves=parsed_game.moves,
                    )
                )

        return PgnLoadResult(games=tuple(games), malformed_count=malformed_count)
