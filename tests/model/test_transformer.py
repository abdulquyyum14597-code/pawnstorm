import torch

from pawnstorm.model import FeedForward, TransformerBlock


def test_feed_forward_and_transformer_block_preserve_model_dimension() -> None:
    inputs = torch.randn(2, 5, 12)
    feed_forward = FeedForward(model_dimension=12, feed_forward_size=48)
    block = TransformerBlock(
        model_dimension=12,
        num_heads=3,
        context_length=8,
        feed_forward_size=48,
        dropout=0.0,
    )

    assert feed_forward(inputs).shape == inputs.shape
    assert block(inputs).shape == inputs.shape
