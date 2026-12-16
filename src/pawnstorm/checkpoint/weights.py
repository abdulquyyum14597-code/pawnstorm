"""Portable, self-describing ChessLM weight artifacts."""

import pickle
from dataclasses import dataclass
from pathlib import Path

import torch
from pydantic import ValidationError

from pawnstorm.checkpoint.artifact import PortableWeightsSchema
from pawnstorm.checkpoint.atomic import atomic_torch_save
from pawnstorm.checkpoint.errors import ArtifactError
from pawnstorm.checkpoint.tensors import model_state_on_cpu
from pawnstorm.model import ChessLM, ModelSpec
from pawnstorm.vocabulary import Vocabulary

_ARTIFACT_KIND = "pawnstorm.weights"
_ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class _PortableWeights:
    model_spec: ModelSpec
    model_state: dict[str, torch.Tensor]
    trained_step: int
    validation_loss: float
    epoch: int


def save_portable_weights(
    path: str | Path,
    model: ChessLM,
    vocabulary: Vocabulary,
    *,
    trained_step: int,
    validation_loss: float,
    epoch: int,
) -> None:
    """Atomically save portable best-validation weights."""

    save_portable_state(
        path,
        spec=model.spec,
        vocabulary=vocabulary,
        model_state=model_state_on_cpu(model),
        trained_step=trained_step,
        validation_loss=validation_loss,
        epoch=epoch,
    )


def load_portable_weights(
    path: str | Path,
    vocabulary: Vocabulary,
    device: str | torch.device = "cpu",
) -> ChessLM:
    """Validate, reconstruct, and strictly load a portable ChessLM artifact."""

    weights = _read_portable_weights(path, vocabulary)
    model = ChessLM(weights.model_spec)
    try:
        model.load_state_dict(weights.model_state, strict=True)
    except RuntimeError as error:
        raise ArtifactError(f"model_state is incompatible: {error}") from error
    model.to(torch.device(device))
    model.eval()
    return model


def save_portable_state(
    path: str | Path,
    *,
    spec: ModelSpec,
    vocabulary: Vocabulary,
    model_state: dict[str, torch.Tensor],
    trained_step: int,
    validation_loss: float,
    epoch: int,
) -> None:
    """Atomically save an already-snapshotted model state as portable weights."""

    schema = PortableWeightsSchema.model_validate(
        {
            "artifact": {"kind": _ARTIFACT_KIND, "version": _ARTIFACT_VERSION},
            "model_spec": spec.to_dict(),
            "vocabulary": {"size": len(vocabulary), "sha256": vocabulary.sha256},
            "model_state": {
                name: tensor.detach().cpu().clone()
                for name, tensor in model_state.items()
            },
            "trained_step": trained_step,
            "selection": {
                "metric": "validation_loss_nats",
                "value": validation_loss,
                "epoch": epoch,
            },
        }
    )
    payload = schema.model_dump(mode="python")
    atomic_torch_save(payload, path)


def _read_portable_weights(
    path: str | Path, vocabulary: Vocabulary
) -> _PortableWeights:
    try:
        loaded: object = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (
        EOFError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        ValueError,
    ) as error:
        raise ArtifactError(f"could not load weights artifact: {error}") from error

    try:
        schema = PortableWeightsSchema.model_validate(loaded)
    except ValidationError as error:
        raise ArtifactError(f"portable weights schema is invalid: {error}") from error

    if schema.artifact.kind != _ARTIFACT_KIND:
        raise ArtifactError("artifact kind is not pawnstorm.weights")
    if (
        schema.vocabulary.size != len(vocabulary)
        or schema.vocabulary.sha256 != vocabulary.sha256
    ):
        raise ArtifactError("vocabulary identity does not match")
    if schema.model_spec.vocabulary_size != schema.vocabulary.size:
        raise ArtifactError("model_spec vocabulary_size does not match vocabulary")

    return _PortableWeights(
        model_spec=schema.model_spec,
        model_state=schema.model_state,
        trained_step=schema.trained_step,
        validation_loss=schema.selection.value,
        epoch=schema.selection.epoch,
    )
