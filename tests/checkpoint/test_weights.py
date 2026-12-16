import os
from pathlib import Path
from typing import NoReturn

import pytest
import torch

from pawnstorm.checkpoint import (
    ArtifactError,
    load_portable_weights,
    save_portable_state,
    save_portable_weights,
)
from pawnstorm.model import ChessLM, ModelSpec
from pawnstorm.vocabulary import Vocabulary


def tiny_model(vocabulary: Vocabulary) -> ChessLM:
    return ChessLM(
        ModelSpec(
            vocabulary_size=len(vocabulary),
            max_context_length=8,
            model_dimension=8,
            num_heads=2,
            num_layers=1,
            feed_forward_size=16,
            dropout=0.2,
        )
    )


def test_portable_weights_reconstruct_exact_state_and_eval_logits(
    tmp_path: Path,
) -> None:
    torch.manual_seed(17)
    vocabulary = Vocabulary()
    model = tiny_model(vocabulary).eval()
    input_ids = torch.tensor(
        [vocabulary.encode(["<bos>", "e2e4", "e7e5"])], dtype=torch.long
    )
    expected_logits = model(input_ids)
    artifact_path = tmp_path / "best.weights.pt"

    save_portable_state(
        artifact_path,
        spec=model.spec,
        vocabulary=vocabulary,
        model_state=dict(model.state_dict()),
        trained_step=7,
        validation_loss=1.25,
        epoch=2,
    )
    loaded = load_portable_weights(artifact_path, vocabulary)

    assert loaded.spec == model.spec
    assert loaded.training is False
    assert list(loaded.state_dict()) == list(model.state_dict())
    for name, expected in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], expected)
    assert torch.equal(loaded(input_ids), expected_logits)


@pytest.mark.parametrize("corruption", ["vocabulary", "model_spec"])
def test_portable_weights_reject_incompatible_identity(
    tmp_path: Path, corruption: str
) -> None:
    vocabulary = Vocabulary()
    artifact_path = tmp_path / "best.weights.pt"
    save_portable_weights(
        artifact_path,
        tiny_model(vocabulary),
        vocabulary,
        trained_step=1,
        validation_loss=2.0,
        epoch=0,
    )
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    if corruption == "vocabulary":
        artifact["vocabulary"]["sha256"] = "0" * 64
    else:
        artifact["model_spec"]["unexpected"] = 1
    torch.save(artifact, artifact_path)

    with pytest.raises(ArtifactError, match=corruption):
        load_portable_weights(artifact_path, vocabulary)


def test_failed_atomic_replacement_preserves_previous_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocabulary = Vocabulary()
    artifact_path = tmp_path / "best.weights.pt"
    first_model = tiny_model(vocabulary)
    save_portable_weights(
        artifact_path,
        first_model,
        vocabulary,
        trained_step=1,
        validation_loss=2.0,
        epoch=0,
    )
    previous_bytes = artifact_path.read_bytes()

    def fail_replace(source: os.PathLike[str], target: os.PathLike[str]) -> NoReturn:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated"):
        save_portable_weights(
            artifact_path,
            tiny_model(vocabulary),
            vocabulary,
            trained_step=2,
            validation_loss=1.0,
            epoch=1,
        )

    assert artifact_path.read_bytes() == previous_bytes
