"""Position-wise feed-forward network."""

import torch
from torch import nn


class FeedForward(nn.Module):
    """Expand and project token representations independently by position."""

    def __init__(self, model_dimension: int, feed_forward_size: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(model_dimension, feed_forward_size),
            nn.GELU(),
            nn.Linear(feed_forward_size, model_dimension),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs: torch.Tensor = self.layers(inputs)
        return outputs
