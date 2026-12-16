"""Causal multi-head self-attention."""

import math

import torch
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    """Attend to the current and preceding positions in a token sequence."""

    def __init__(
        self,
        model_dimension: int,
        num_heads: int,
        context_length: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if model_dimension % num_heads != 0:
            raise ValueError("model_dimension must be divisible by num_heads")
        if context_length <= 0:
            raise ValueError("context_length must be positive")

        self._num_heads = num_heads
        self._head_dimension = model_dimension // num_heads
        self._context_length = context_length

        self.query_projection = nn.Linear(model_dimension, model_dimension, bias=False)
        self.key_projection = nn.Linear(model_dimension, model_dimension, bias=False)
        self.value_projection = nn.Linear(model_dimension, model_dimension, bias=False)
        self.output_projection = nn.Linear(model_dimension, model_dimension)
        self.attention_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(context_length, context_length, dtype=torch.bool),
                diagonal=1,
            ),
            persistent=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return contextualized representations with the same shape as ``inputs``."""

        batch_size, sequence_length, model_dimension = inputs.shape
        if sequence_length > self._context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds context length "
                f"{self._context_length}"
            )

        queries = self._split_heads(self.query_projection(inputs))
        keys = self._split_heads(self.key_projection(inputs))
        values = self._split_heads(self.value_projection(inputs))

        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self._head_dimension)
        mask = self.get_buffer("causal_mask")[:sequence_length, :sequence_length]
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        probabilities = torch.softmax(scores, dim=-1)
        probabilities = self.attention_dropout(probabilities)
        context = probabilities @ values
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, sequence_length, model_dimension)
        outputs: torch.Tensor = self.output_projection(context)
        return outputs

    def _split_heads(self, values: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = values.shape
        values = values.view(
            batch_size, sequence_length, self._num_heads, self._head_dimension
        )
        return values.transpose(1, 2)
