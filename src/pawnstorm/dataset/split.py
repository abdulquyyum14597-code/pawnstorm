"""Deterministic whole-game dataset splitting."""

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from typing import Self

from pawnstorm.game import Game


@dataclass(frozen=True)
class GameSplits:
    """Immutable train, validation, and test game collections."""

    train: tuple[Game, ...]
    validation: tuple[Game, ...]
    test: tuple[Game, ...]

    @classmethod
    def from_games(
        cls,
        games: Iterable[Game],
        train_percentage: int = 80,
        validation_percentage: int = 10,
        test_percentage: int = 10,
    ) -> Self:
        """Assign games by hashed ID using configurable percentage buckets."""

        percentages = (train_percentage, validation_percentage, test_percentage)
        if any(type(percentage) is not int for percentage in percentages):
            raise TypeError("split percentages must be integers")
        if any(percentage < 0 for percentage in percentages) or sum(percentages) != 100:
            raise ValueError("split percentages must be non-negative and total 100")

        train = []
        validation = []
        test = []
        validation_boundary = train_percentage + validation_percentage

        for game in games:
            bucket = int.from_bytes(sha256(game.game_id.encode("utf-8")).digest()) % 100
            if bucket < train_percentage:
                train.append(game)
            elif bucket < validation_boundary:
                validation.append(game)
            else:
                test.append(game)

        return cls(tuple(train), tuple(validation), tuple(test))
