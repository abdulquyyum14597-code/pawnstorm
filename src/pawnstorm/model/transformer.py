"""Pre-LayerNorm Transformer building blocks."""

import torch
from torch import nn

from pawnstorm.model.attention import MultiHeadSelfAttention
from pawnstorm.model.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """Apply pre-normalized attention and feed-forward residual branches."""

    def __init__(
        self,
        model_dimension: int,
        num_heads: int,
        context_length: int,
        feed_forward_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention_branch = nn.Sequential(
            nn.LayerNorm(model_dimension),
            MultiHeadSelfAttention(
                model_dimension=model_dimension,
                num_heads=num_heads,
                context_length=context_length,
                dropout=dropout,
            ),
            nn.Dropout(dropout),
        )
        self.feed_forward_branch = nn.Sequential(
            nn.LayerNorm(model_dimension),
            FeedForward(
                model_dimension=model_dimension,
                feed_forward_size=feed_forward_size,
            ),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        attention_outputs: torch.Tensor = self.attention_branch(inputs)
        outputs = inputs + attention_outputs
        feed_forward_outputs: torch.Tensor = self.feed_forward_branch(outputs)
        return outputs + feed_forward_outputs
