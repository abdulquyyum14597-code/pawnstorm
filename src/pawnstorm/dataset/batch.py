"""Dynamic right-padding for chess language-model examples."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from pawnstorm.dataset.dataset import ChessExample
from pawnstorm.vocabulary import Vocabulary


@dataclass(frozen=True)
class TokenBatch:
    """A batch of shifted token IDs padded to a shared sequence length."""

    input_ids: torch.Tensor
    target_ids: torch.Tensor


class TokenCollator:
    """Right-pad examples to the longest sequence in each batch."""

    def __init__(self, vocabulary: Vocabulary) -> None:
        self._pad_id = vocabulary.encode(["<pad>"])[0]

    def __call__(self, examples: Sequence[ChessExample]) -> TokenBatch:
        if not examples:
            raise ValueError("batch must contain at least one example")

        input_ids, target_ids = zip(*examples, strict=True)
        return TokenBatch(
            input_ids=pad_sequence(
                list(input_ids), batch_first=True, padding_value=self._pad_id
            ),
            target_ids=pad_sequence(
                list(target_ids), batch_first=True, padding_value=self._pad_id
            ),
        )
