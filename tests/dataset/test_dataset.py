import pytest
import torch

from pawnstorm.dataset import ChessDataset
from pawnstorm.game import Game, GameResult
from pawnstorm.vocabulary import Vocabulary


def make_game(
    game_id: str,
    *moves: str,
    result: GameResult = GameResult.DRAW,
) -> Game:
    return Game(game_id=game_id, moves=moves, result=result)


@pytest.mark.parametrize(
    ("result", "result_token"),
    [
        (GameResult.WHITE_WIN, "<white_win>"),
        (GameResult.BLACK_WIN, "<black_win>"),
        (GameResult.DRAW, "<draw>"),
    ],
)
def test_chess_dataset_constructs_exact_shifted_sequences_for_every_result(
    result: GameResult, result_token: str
) -> None:
    vocabulary = Vocabulary()
    source_game = make_game("example", "e2e4", "e7e5", result=result)

    input_ids, target_ids = ChessDataset([source_game], vocabulary)[0]

    expected = vocabulary.encode(["<bos>", "e2e4", "e7e5", result_token, "<eos>"])
    assert torch.equal(input_ids, torch.tensor(expected[:-1], dtype=torch.long))
    assert torch.equal(target_ids, torch.tensor(expected[1:], dtype=torch.long))
    assert input_ids.ndim == target_ids.ndim == 1
    assert input_ids.dtype == target_ids.dtype == torch.long


def test_chess_dataset_eagerly_rejects_unknown_tokens() -> None:
    with pytest.raises(KeyError, match="not-a-chess-token"):
        ChessDataset([make_game("invalid", "not-a-chess-token")], Vocabulary())
