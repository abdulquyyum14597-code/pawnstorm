from dataclasses import FrozenInstanceError

import pytest

from pawnstorm.game import Game, GameResult


def test_game_is_frozen_and_game_result_has_exact_pgn_values() -> None:
    assert list(GameResult) == [
        GameResult.WHITE_WIN,
        GameResult.BLACK_WIN,
        GameResult.DRAW,
    ]
    assert [result.value for result in GameResult] == ["1-0", "0-1", "1/2-1/2"]
    assert str(GameResult.WHITE_WIN) == "1-0"

    game = Game(
        game_id="game-1",
        moves=("e2e4", "e7e5"),
        result=GameResult.WHITE_WIN,
    )
    with pytest.raises(FrozenInstanceError):
        game.game_id = "changed"  # type: ignore[misc]
