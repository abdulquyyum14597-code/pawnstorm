import pytest
import torch

from pawnstorm.model import MultiHeadSelfAttention


def test_attention_preserves_shape_and_is_causal() -> None:
    torch.manual_seed(42)
    attention = MultiHeadSelfAttention(
        model_dimension=8,
        num_heads=2,
        context_length=6,
        dropout=0.0,
    )
    attention.eval()
    inputs = torch.randn(2, 5, 8)
    changed_future = inputs.clone()
    changed_future[:, 3:] = torch.randn_like(changed_future[:, 3:])

    outputs = attention(inputs)
    changed_outputs = attention(changed_future)

    assert outputs.shape == inputs.shape
    assert torch.isfinite(outputs).all()
    assert torch.allclose(outputs[:, :3], changed_outputs[:, :3])


def test_attention_rejects_incompatible_dimensions() -> None:
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadSelfAttention(
            model_dimension=10,
            num_heads=3,
            context_length=6,
            dropout=0.0,
        )


def test_attention_rejects_sequences_beyond_its_context() -> None:
    attention = MultiHeadSelfAttention(
        model_dimension=8,
        num_heads=2,
        context_length=4,
        dropout=0.0,
    )

    with pytest.raises(ValueError, match="exceeds context length"):
        attention(torch.randn(1, 5, 8))
