"""Loader for official compressed Lichess PGN archives."""

import io
from collections import Counter
from pathlib import Path

import zstandard

from pawnstorm.game import Game, GameResult
from pawnstorm.pgn.lichess.filter import LichessFilter, game_id_from_site
from pawnstorm.pgn.lichess.result import LichessLoadResult
from pawnstorm.pgn.parser import ParsedGame, PgnParser


class LichessLoader:
    """Load filtered games from a compressed Lichess PGN archive."""

    def __init__(
        self,
        minimum_rating: int = 1600,
        minimum_plies: int = 4,
        maximum_sequence_length: int = 256,
    ) -> None:
        if minimum_rating < 0:
            raise ValueError("minimum_rating must not be negative")
        if minimum_plies < 0:
            raise ValueError("minimum_plies must not be negative")
        if maximum_sequence_length < 3:
            raise ValueError("maximum_sequence_length must be at least 3")

        self.parser = PgnParser()
        self.filter = LichessFilter(minimum_rating)
        self.minimum_plies = minimum_plies
        self.maximum_sequence_length = maximum_sequence_length

    def load(
        self, archive_path: str | Path, limit: int | None = None
    ) -> LichessLoadResult:
        """Load up to ``limit`` accepted games from a ``.pgn.zst`` archive."""

        if limit is not None and limit < 0:
            raise ValueError("limit must not be negative")
        if limit == 0:
            return LichessLoadResult(games=(), rejection_counts={})

        games: list[Game] = []
        rejection_counts: Counter[str] = Counter()
        accepted_game_ids: set[str] = set()

        with Path(archive_path).open("rb") as compressed_file:
            decompressor = zstandard.ZstdDecompressor()
            with decompressor.stream_reader(compressed_file) as archive_reader:
                with io.TextIOWrapper(archive_reader, encoding="utf-8") as pgn_file:
                    while limit is None or len(games) < limit:
                        parsed_game = self.parser.parse(pgn_file)
                        if parsed_game is None:
                            break

                        rejection_reason = self._rejection_reason(parsed_game)
                        if rejection_reason is not None:
                            rejection_counts[rejection_reason] += 1
                            continue

                        game_id = game_id_from_site(parsed_game.headers["Site"])
                        assert game_id is not None
                        if game_id in accepted_game_ids:
                            rejection_counts["duplicate_game_id"] += 1
                            continue

                        games.append(
                            Game(
                                game_id=game_id,
                                moves=parsed_game.moves,
                                result=GameResult(parsed_game.headers["Result"]),
                            )
                        )
                        accepted_game_ids.add(game_id)

        return LichessLoadResult(
            games=tuple(games),
            rejection_counts=dict(sorted(rejection_counts.items())),
        )

    def _rejection_reason(self, parsed_game: ParsedGame) -> str | None:
        header_rejection = self.filter.rejection_reason(parsed_game.headers)
        if header_rejection is not None:
            return header_rejection
        if parsed_game.malformed:
            return "malformed_game"
        if len(parsed_game.moves) < self.minimum_plies:
            return "too_short"
        if len(parsed_game.moves) + 3 > self.maximum_sequence_length:
            return "too_long"
        return None
