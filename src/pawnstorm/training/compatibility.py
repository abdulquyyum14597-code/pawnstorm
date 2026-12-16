"""Fresh-run and resume compatibility policy."""

import math

from pawnstorm.checkpoint import ArtifactError, EnvironmentMetadata, TrainingCheckpoint
from pawnstorm.checkpoint.training import SHUFFLE_POLICY
from pawnstorm.dataset import ChessDataset
from pawnstorm.policy import TrainingConfig


def validate_training_identity(
    train_dataset: ChessDataset,
    config: TrainingConfig,
    schedule_total_updates: int,
    data_fingerprint: str,
) -> None:
    if len(train_dataset) == 0:
        raise ValueError("training dataset must contain at least one game")
    batches_per_epoch = math.ceil(len(train_dataset) / config.batch_size)
    expected_updates = config.epochs * batches_per_epoch
    if schedule_total_updates != expected_updates:
        raise ValueError(
            f"schedule total_updates={schedule_total_updates} does not match "
            f"epochs * batches_per_epoch={expected_updates}"
        )
    if len(data_fingerprint) != 64 or any(
        character not in "0123456789abcdef" for character in data_fingerprint
    ):
        raise ValueError("data_fingerprint must be a lowercase SHA-256 digest")


def validate_resume_identity(
    checkpoint: TrainingCheckpoint,
    *,
    train_dataset: ChessDataset,
    validation_dataset: ChessDataset,
    data_fingerprint: str,
) -> None:
    if checkpoint.split_sha256 != data_fingerprint:
        raise ArtifactError("dataset/split fingerprint does not match checkpoint")
    if checkpoint.shuffle_policy != SHUFFLE_POLICY:
        raise ArtifactError("shuffle policy does not match checkpoint")
    try:
        validate_training_identity(
            train_dataset,
            checkpoint.config,
            checkpoint.schedule.total_updates,
            data_fingerprint,
        )
    except ValueError as error:
        raise ArtifactError(f"training identity is incompatible: {error}") from error
    batches_per_epoch = math.ceil(len(train_dataset) / checkpoint.config.batch_size)
    expected_step = checkpoint.next_epoch * batches_per_epoch
    if not 0 <= checkpoint.next_epoch <= checkpoint.config.epochs:
        raise ArtifactError("checkpoint next_epoch is outside configured epochs")
    if checkpoint.global_step != expected_step:
        raise ArtifactError(
            "checkpoint global_step is not an epoch-boundary update count"
        )
    if checkpoint.best is not None and (
        checkpoint.best.step > checkpoint.global_step
        or checkpoint.best.epoch >= checkpoint.next_epoch
    ):
        raise ArtifactError("checkpoint best selection exceeds durable progress")
    if len(validation_dataset) == 0 and checkpoint.best is not None:
        raise ArtifactError("checkpoint has best state without validation data")
    if (
        len(validation_dataset) > 0
        and checkpoint.next_epoch > 0
        and checkpoint.best is None
    ):
        raise ArtifactError("checkpoint is missing best state for validation data")


def approximate_reasons(
    previous: EnvironmentMetadata, current: EnvironmentMetadata
) -> tuple[str, ...]:
    reasons = []
    if previous.device_type != current.device_type:
        reasons.append(
            f"device changed from {previous.device_type} to {current.device_type}"
        )
    if previous.torch_version != current.torch_version:
        reasons.append(
            f"PyTorch changed from {previous.torch_version} to {current.torch_version}"
        )
    if previous.python_version != current.python_version:
        reasons.append(
            f"Python changed from {previous.python_version} to {current.python_version}"
        )
    return tuple(reasons)
