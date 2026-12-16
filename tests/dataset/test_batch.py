import pytest
import torch

from pawnstorm.dataset import ChessDataset, TokenCollator
from pawnstorm.game import Game, GameResult
from pawnstorm.vocabulary import Vocabulary


def make_game(
    game_id: str,
    *moves: str,
    result: GameResult = GameResult.DRAW,
) -> Game:
    return Game(game_id=game_id, moves=moves, result=result)


def test_token_collator_dynamically_right_pads_shifted_examples() -> None:
    vocabulary = Vocabulary()
    games = [
        make_game("short", "e2e4"),
        make_game("long", "d2d4", "d7d5", "c2c4"),
    ]
    dataset = ChessDataset(games, vocabulary)

    batch = TokenCollator(vocabulary)([dataset[0], dataset[1]])

    pad_id = vocabulary.encode(["<pad>"])[0]
    short_ids = vocabulary.encode(["<bos>", "e2e4", "<draw>", "<eos>"])
    long_ids = vocabulary.encode(["<bos>", "d2d4", "d7d5", "c2c4", "<draw>", "<eos>"])
    assert torch.equal(
        batch.input_ids,
        torch.tensor(
            [short_ids[:-1] + [pad_id, pad_id], long_ids[:-1]], dtype=torch.long
        ),
    )
    assert torch.equal(
        batch.target_ids,
        torch.tensor(
            [short_ids[1:] + [pad_id, pad_id], long_ids[1:]], dtype=torch.long
        ),
    )
    assert batch.input_ids.shape == batch.target_ids.shape == (2, 5)
    assert batch.input_ids.dtype == batch.target_ids.dtype == torch.long


def test_token_collator_rejects_an_empty_batch_clearly() -> None:
    with pytest.raises(ValueError, match="batch must contain at least one example"):
        TokenCollator(Vocabulary())([])
