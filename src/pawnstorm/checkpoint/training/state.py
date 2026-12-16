"""Validated runtime data carried by training checkpoints."""

from dataclasses import dataclass

import torch

from pawnstorm.model import ModelSpec
from pawnstorm.policy import LearningRateSchedule, TrainingConfig

PythonRandomState = tuple[int, tuple[int, ...], float | None]


@dataclass(frozen=True)
class EnvironmentMetadata:
    """Diagnostic environment identity recorded with a checkpoint."""

    python_version: str
    torch_version: str
    device_type: str
    source_revision: str

    def to_dict(self) -> dict[str, str]:
        return {
            "python_version": self.python_version,
            "torch_version": self.torch_version,
            "device_type": self.device_type,
            "source_revision": self.source_revision,
        }


@dataclass(frozen=True)
class RngState:
    """Python and Torch random streams captured at a durable epoch boundary."""

    python: PythonRandomState
    torch_cpu: torch.Tensor
    torch_mps: torch.Tensor | None


@dataclass(frozen=True)
class MetricsState:
    """Checkpoint identity for the durable prefix of one metrics stream."""

    run_id: str
    durable_offset: int
    prefix_sha256: str

    def to_dict(self) -> dict[str, str | int]:
        return {
            "run_id": self.run_id,
            "durable_offset": self.durable_offset,
            "prefix_sha256": self.prefix_sha256,
        }


@dataclass(frozen=True)
class BestState:
    """Best validation selection and its portable CPU model state."""

    validation_loss: float
    step: int
    epoch: int
    model_state: dict[str, torch.Tensor]


@dataclass(frozen=True)
class TrainingCheckpoint:
    """Validated CPU snapshot ready for compatibility checks and restoration."""

    model_spec: ModelSpec
    model_state: dict[str, torch.Tensor]
    optimizer_state: dict[str, object]
    parameter_names: tuple[str, ...]
    global_step: int
    next_epoch: int
    schedule: LearningRateSchedule
    config: TrainingConfig
    split_sha256: str
    shuffle_policy: str
    rng: RngState
    metrics: MetricsState
    best: BestState | None
    environment: EnvironmentMetadata
