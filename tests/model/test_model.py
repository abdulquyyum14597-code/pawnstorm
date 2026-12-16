import pytest
import torch

from pawnstorm.model import ChessLM, ModelSpec


def tiny_spec() -> ModelSpec:
    return ModelSpec(
        vocabulary_size=23,
        max_context_length=8,
        model_dimension=16,
        num_heads=4,
        num_layers=2,
        feed_forward_size=32,
        dropout=0.0,
    )


def test_pawnstorm_produces_vocabulary_logits() -> None:
    model = ChessLM(tiny_spec())
    input_ids = torch.randint(0, 23, (3, 7))

    logits = model(input_ids)

    assert logits.shape == (3, 7, 23)
    assert torch.isfinite(logits).all()
    assert model.parameter_count == sum(
        parameter.numel() for parameter in model.parameters()
    )


def test_pawnstorm_gradients_reach_every_learned_component() -> None:
    model = ChessLM(tiny_spec())
    logits = model(torch.randint(0, 23, (2, 6)))

    logits.sum().backward()

    learned_components = [
        model.token_embedding,
        model.position_embedding,
        model.blocks[0].attention_branch[1].query_projection,
        model.blocks[0].feed_forward_branch[1].layers[0],
        model.output_projection,
    ]
    assert all(component.weight.grad is not None for component in learned_components)


def test_pawnstorm_rejects_sequences_beyond_context() -> None:
    model = ChessLM(tiny_spec())

    with pytest.raises(ValueError, match="exceeds context length"):
        model(torch.randint(0, 23, (1, 9)))


def test_default_pawnstorm_preserves_aligned_parameter_count() -> None:
    model = ChessLM(ModelSpec(vocabulary_size=4_214))

    assert model.parameter_count == 5_379_584
