"""Header filters for the initial Lichess training dataset."""

from collections.abc import Mapping
from urllib.parse import urlparse

from pawnstorm.game import GameResult

_ESTIMATED_GAME_MOVES = 40
_MINIMUM_RAPID_SECONDS = 480
_RECOGNIZED_RESULTS = frozenset(result.value for result in GameResult)


class LichessFilter:
    """Apply the selected Lichess dataset policy to PGN headers."""

    def __init__(self, minimum_rating: int) -> None:
        self.minimum_rating = minimum_rating

    def rejection_reason(self, headers: Mapping[str, str]) -> str | None:
        """Return the first reason these Lichess headers should be rejected."""

        event = headers.get("Event", "")
        if not event.startswith("Rated "):
            return "not_rated"

        variant = headers.get("Variant")
        if variant is not None and variant.casefold() != "standard":
            return "non_standard"

        if game_id_from_site(headers.get("Site", "")) is None:
            return "invalid_game_id"

        if headers.get("Result") not in _RECOGNIZED_RESULTS:
            return "unrecognized_result"

        if headers.get("Termination") != "Normal":
            return "termination_not_normal"

        try:
            white_rating = int(headers["WhiteElo"])
            black_rating = int(headers["BlackElo"])
        except (KeyError, ValueError):
            return "invalid_rating"

        if min(white_rating, black_rating) < self.minimum_rating:
            return "rating_below_minimum"

        time_control = headers.get("TimeControl", "")
        parts = time_control.split("+")
        if len(parts) != 2:
            return "invalid_time_control"

        try:
            base_seconds, increment_seconds = (int(part) for part in parts)
        except ValueError:
            return "invalid_time_control"

        if base_seconds < 0 or increment_seconds < 0:
            return "invalid_time_control"

        estimated_seconds = base_seconds + _ESTIMATED_GAME_MOVES * increment_seconds
        if estimated_seconds < _MINIMUM_RAPID_SECONDS:
            return "too_fast"

        return None


def game_id_from_site(site: str) -> str | None:
    """Extract a game ID from a canonical Lichess game URL."""

    parsed_site = urlparse(site)
    if parsed_site.scheme not in {"http", "https"}:
        return None
    if parsed_site.netloc.casefold() not in {"lichess.org", "www.lichess.org"}:
        return None

    path_parts = [part for part in parsed_site.path.split("/") if part]
    if len(path_parts) != 1 or not path_parts[0].isalnum():
        return None
    return path_parts[0]
