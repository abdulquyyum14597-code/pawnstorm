"""Version-one training-checkpoint serialization and parsing."""

import pickle
from pathlib import Path
from typing import cast

import torch
from pydantic import ValidationError

from pawnstorm.checkpoint.artifact import (
    TrainingCheckpointSchema,
    decode_schedule,
    encode_schedule,
)
from pawnstorm.checkpoint.atomic import atomic_torch_save
from pawnstorm.checkpoint.errors import ArtifactError
from pawnstorm.checkpoint.tensors import model_state_on_cpu, object_on_cpu
from pawnstorm.checkpoint.training.rng import capture_rng_state
from pawnstorm.checkpoint.training.state import (
    BestState,
    EnvironmentMetadata,
    MetricsState,
    RngState,
    TrainingCheckpoint,
)
from pawnstorm.model import ChessLM
from pawnstorm.policy import LearningRateSchedule, TrainingConfig
from pawnstorm.vocabulary import Vocabulary

ARTIFACT_KIND = "pawnstorm.checkpoint"
ARTIFACT_VERSION = 1
SHUFFLE_POLICY = "epoch-seed-v1"


def save_training_checkpoint(
    path: str | Path,
    *,
    model: ChessLM,
    optimizer: torch.optim.AdamW,
    vocabulary: Vocabulary,
    config: TrainingConfig,
    schedule: LearningRateSchedule,
    split_sha256: str,
    global_step: int,
    next_epoch: int,
    metrics: MetricsState,
    best: BestState | None,
    environment: EnvironmentMetadata,
) -> None:
    """Atomically save a complete, portable epoch-boundary continuation."""

    schedule_payload = encode_schedule(schedule)
    optimizer_state = cast(
        dict[str, object], object_on_cpu(cast(object, optimizer.state_dict()))
    )
    rng = capture_rng_state(model)
    best_payload: dict[str, object] | None = None
    if best is not None:
        best_payload = {
            "validation_loss": best.validation_loss,
            "step": best.step,
            "epoch": best.epoch,
            "model_state": {
                name: tensor.detach().cpu().clone()
                for name, tensor in best.model_state.items()
            },
        }

    schema = TrainingCheckpointSchema.model_validate(
        {
            "artifact": {"kind": ARTIFACT_KIND, "version": ARTIFACT_VERSION},
            "model_spec": model.spec.to_dict(),
            "vocabulary": {"size": len(vocabulary), "sha256": vocabulary.sha256},
            "model_state": model_state_on_cpu(model),
            "optimizer": {
                "kind": "AdamW",
                "parameter_names": [name for name, _ in model.named_parameters()],
                "state": optimizer_state,
            },
            "progress": {"global_step": global_step, "next_epoch": next_epoch},
            "schedule": schedule_payload,
            "training": config.model_dump(mode="python"),
            "data": {
                "split_sha256": split_sha256,
                "shuffle_policy": SHUFFLE_POLICY,
            },
            "rng": {
                "python": rng.python,
                "torch_cpu": rng.torch_cpu,
                "torch_mps": rng.torch_mps,
            },
            "metrics": metrics.to_dict(),
            "best": best_payload,
            "environment": environment.to_dict(),
        }
    )
    payload = schema.model_dump(mode="python")
    atomic_torch_save(payload, path)


def load_training_checkpoint(
    path: str | Path, vocabulary: Vocabulary
) -> TrainingCheckpoint:
    """Load with weights-only semantics, then strictly validate on CPU."""

    try:
        loaded: object = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (
        EOFError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        ValueError,
    ) as error:
        raise ArtifactError(f"could not load training checkpoint: {error}") from error

    try:
        schema = TrainingCheckpointSchema.model_validate(loaded)
        config = TrainingConfig.model_validate(
            schema.training.model_dump(mode="python")
        )
    except ValidationError as error:
        raise ArtifactError(
            f"training checkpoint schema is invalid: {error}"
        ) from error

    if schema.artifact.kind != ARTIFACT_KIND:
        raise ArtifactError("artifact kind is not pawnstorm.checkpoint")
    if (
        schema.vocabulary.size != len(vocabulary)
        or schema.vocabulary.sha256 != vocabulary.sha256
    ):
        raise ArtifactError("vocabulary identity does not match")
    if schema.model_spec.vocabulary_size != schema.vocabulary.size:
        raise ArtifactError("model_spec vocabulary_size does not match vocabulary")

    schedule = decode_schedule(schema.schedule)
    if schema.progress.global_step > schedule.total_updates:
        raise ArtifactError("checkpoint global_step exceeds the schedule horizon")
    if schema.progress.next_epoch > schema.training.epochs:
        raise ArtifactError("checkpoint next_epoch exceeds configured epochs")
    if schema.best is not None and (
        schema.best.step > schema.progress.global_step
        or schema.best.epoch >= schema.progress.next_epoch
    ):
        raise ArtifactError("checkpoint best selection exceeds durable progress")
    rng = RngState(
        python=schema.rng.python,
        torch_cpu=schema.rng.torch_cpu,
        torch_mps=schema.rng.torch_mps,
    )
    metrics = MetricsState(
        run_id=schema.metrics.run_id,
        durable_offset=schema.metrics.durable_offset,
        prefix_sha256=schema.metrics.prefix_sha256,
    )
    best = None
    if schema.best is not None:
        best = BestState(
            validation_loss=schema.best.validation_loss,
            step=schema.best.step,
            epoch=schema.best.epoch,
            model_state=schema.best.model_state,
        )
    environment = EnvironmentMetadata(
        python_version=schema.environment.python_version,
        torch_version=schema.environment.torch_version,
        device_type=schema.environment.device_type,
        source_revision=schema.environment.source_revision,
    )
    return TrainingCheckpoint(
        model_spec=schema.model_spec,
        model_state=schema.model_state,
        optimizer_state=schema.optimizer.state,
        parameter_names=tuple(schema.optimizer.parameter_names),
        global_step=schema.progress.global_step,
        next_epoch=schema.progress.next_epoch,
        schedule=schedule,
        config=config,
        split_sha256=schema.data.split_sha256,
        shuffle_policy=schema.data.shuffle_policy,
        rng=rng,
        metrics=metrics,
        best=best,
        environment=environment,
    )
