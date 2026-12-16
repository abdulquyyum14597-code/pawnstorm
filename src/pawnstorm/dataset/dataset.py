"""In-memory PyTorch dataset for tokenized chess games."""

from collections.abc import Iterable

import torch
from torch.utils.data import Dataset

from pawnstorm.game import Game, GameResult
from pawnstorm.vocabulary import Vocabulary

ChessExample = tuple[torch.Tensor, torch.Tensor]

_RESULT_TOKENS = {
    GameResult.WHITE_WIN: "<white_win>",
    GameResult.BLACK_WIN: "<black_win>",
    GameResult.DRAW: "<draw>",
}


class ChessDataset(Dataset[ChessExample]):
    """Eagerly encode complete games as shifted language-model examples."""

    def __init__(self, games: Iterable[Game], vocabulary: Vocabulary) -> None:
        examples = []
        for game in games:
            tokens = ("<bos>", *game.moves, _RESULT_TOKENS[game.result], "<eos>")
            token_ids = vocabulary.encode(tokens)
            examples.append(
                (
                    torch.tensor(token_ids[:-1], dtype=torch.long),
                    torch.tensor(token_ids[1:], dtype=torch.long),
                )
            )
        self._examples = tuple(examples)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> ChessExample:
        return self._examples[index]
