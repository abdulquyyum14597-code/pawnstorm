"""Decoder-only Transformer language model for chess moves."""

import torch
from torch import nn

from pawnstorm.model.spec import ModelSpec
from pawnstorm.model.transformer import TransformerBlock


class ChessLM(nn.Module):
    """Predict the next chess token from a sequence of preceding tokens."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self._spec = spec
        self._context_length = spec.max_context_length

        self.token_embedding = nn.Embedding(spec.vocabulary_size, spec.model_dimension)
        self.position_embedding = nn.Embedding(
            spec.max_context_length, spec.model_dimension
        )
        self.embedding_dropout = nn.Dropout(spec.dropout)
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    model_dimension=spec.model_dimension,
                    num_heads=spec.num_heads,
                    context_length=spec.max_context_length,
                    feed_forward_size=spec.feed_forward_size,
                    dropout=spec.dropout,
                )
                for _ in range(spec.num_layers)
            ]
        )
        self.final_normalization = nn.LayerNorm(spec.model_dimension)
        self.output_projection = nn.Linear(
            spec.model_dimension, spec.vocabulary_size, bias=False
        )

        self.apply(self._initialize_module)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return next-token logits of shape batch, sequence, vocabulary."""

        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")

        sequence_length = input_ids.shape[1]
        if sequence_length > self._context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds context length "
                f"{self._context_length}"
            )

        positions = torch.arange(sequence_length, device=input_ids.device)
        token_embeddings = self.token_embedding(input_ids)
        position_embeddings = self.position_embedding(positions)
        hidden_states = self.embedding_dropout(token_embeddings + position_embeddings)
        hidden_states = self.blocks(hidden_states)
        hidden_states = self.final_normalization(hidden_states)
        logits: torch.Tensor = self.output_projection(hidden_states)
        return logits

    @property
    def parameter_count(self) -> int:
        """Return the total number of trainable model parameters."""

        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable architecture identity for this model."""

        return self._spec

    @staticmethod
    def _initialize_module(module: nn.Module) -> None:
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
