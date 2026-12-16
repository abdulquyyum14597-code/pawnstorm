from typing import Any, cast

import pytest

from pawnstorm.dataset import GameSplits
from pawnstorm.game import Game, GameResult


def make_game(
    game_id: str,
    *moves: str,
    result: GameResult = GameResult.DRAW,
) -> Game:
    return Game(game_id=game_id, moves=moves, result=result)


def test_game_splits_supports_custom_percentages() -> None:
    # Literal boundary fixtures have buckets 49, 50, 74, and 75 respectively.
    games = [
        make_game("custom-131"),
        make_game("custom-42"),
        make_game("custom-362"),
        make_game("custom-127"),
    ]
    splits = GameSplits.from_games(
        games,
        train_percentage=50,
        validation_percentage=25,
        test_percentage=25,
    )

    assert [item.game_id for item in splits.train] == ["custom-131"]
    assert [item.game_id for item in splits.validation] == [
        "custom-42",
        "custom-362",
    ]
    assert [item.game_id for item in splits.test] == ["custom-127"]


@pytest.mark.parametrize(
    ("train", "validation", "test"),
    [
        (-1, 51, 50),
        (80, -1, 21),
        (80, 21, -1),
        (80, 10, 9),
        (80, 10, 11),
    ],
)
def test_game_splits_rejects_invalid_percentage_totals(
    train: int, validation: int, test: int
) -> None:
    with pytest.raises(ValueError, match="non-negative and total 100"):
        GameSplits.from_games(
            (),
            train_percentage=train,
            validation_percentage=validation,
            test_percentage=test,
        )


@pytest.mark.parametrize("invalid_percentage", [80.0, "80", True])
def test_game_splits_rejects_non_integer_percentages(
    invalid_percentage: object,
) -> None:
    with pytest.raises(TypeError, match="must be integers"):
        GameSplits.from_games((), train_percentage=cast(Any, invalid_percentage))


def test_game_splits_is_deterministic_exclusive_and_ordered() -> None:
    # Literal boundary fixtures have buckets 90, 80, 79, 99, 0, and 89 respectively.
    games = [
        make_game("boundary-141"),
        make_game("boundary-96"),
        make_game("boundary-160"),
        make_game("boundary-28"),
        make_game("boundary-46"),
        make_game("boundary-29"),
    ]

    first = GameSplits.from_games(games)
    second = GameSplits.from_games(games)

    assert first == second
    assert tuple(item.game_id for item in first.train) == (
        "boundary-160",
        "boundary-46",
    )
    assert tuple(item.game_id for item in first.validation) == (
        "boundary-96",
        "boundary-29",
    )
    assert tuple(item.game_id for item in first.test) == (
        "boundary-141",
        "boundary-28",
    )
    assigned_games = first.train + first.validation + first.test
    assert len(assigned_games) == len(games)
    assert {id(item) for item in assigned_games} == {id(item) for item in games}
