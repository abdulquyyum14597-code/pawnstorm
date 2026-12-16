"""Strict Pydantic schemas for version-one artifact envelopes."""

from typing import Annotated, Literal, TypeAlias

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from pawnstorm.model import ModelSpec

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]


class LinearWarmupDecaySchema(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    kind: Literal["linear_warmup_decay"]
    peak_learning_rate: Annotated[float, Field(gt=0.0)]
    warmup_updates: NonNegativeInt
    total_updates: PositiveInt

    @field_validator("peak_learning_rate", mode="before")
    @classmethod
    def _require_float_rate(cls, value: object) -> object:
        if type(value) is not float:
            raise ValueError("schedule peak_learning_rate must be a float")
        return value


ScheduleSchema: TypeAlias = Annotated[
    LinearWarmupDecaySchema,
    Field(discriminator="kind"),
]


class ArtifactSchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    kind: str
    version: Literal[1]


class PortableArtifactSchema(ArtifactSchema):
    kind: Literal["pawnstorm.weights"]


class CheckpointArtifactSchema(ArtifactSchema):
    kind: Literal["pawnstorm.checkpoint"]


class VocabularySchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    size: PositiveInt
    sha256: Sha256


class SelectionSchema(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    metric: Literal["validation_loss_nats"]
    value: NonNegativeFloat
    epoch: NonNegativeInt

    @field_validator("value", mode="before")
    @classmethod
    def _require_float_value(cls, value: object) -> object:
        if type(value) is not float:
            raise ValueError("selection.value must be a float")
        return value


class PortableWeightsSchema(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    artifact: PortableArtifactSchema
    model_spec: ModelSpec
    vocabulary: VocabularySchema
    model_state: dict[str, torch.Tensor]
    trained_step: NonNegativeInt
    selection: SelectionSchema


class OptimizerSchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    kind: Literal["AdamW"]
    parameter_names: list[str]
    state: dict[str, object]


class ProgressSchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    global_step: NonNegativeInt
    next_epoch: NonNegativeInt


class TrainingConfigSchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    epochs: int
    batch_size: int
    weight_decay: float
    max_gradient_norm: float
    seed: int
    log_every_updates: int


class DataSchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    split_sha256: Sha256
    shuffle_policy: Literal["epoch-seed-v1"]


class RngSchema(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    python: tuple[int, tuple[int, ...], float | None]
    torch_cpu: torch.Tensor
    torch_mps: torch.Tensor | None


class MetricsSchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    run_id: Annotated[str, Field(min_length=1)]
    durable_offset: NonNegativeInt
    prefix_sha256: Sha256


class BestSchema(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        arbitrary_types_allowed=True,
    )

    validation_loss: NonNegativeFloat
    step: NonNegativeInt
    epoch: NonNegativeInt
    model_state: dict[str, torch.Tensor]

    @field_validator("validation_loss", mode="before")
    @classmethod
    def _require_float_loss(cls, value: object) -> object:
        if type(value) is not float:
            raise ValueError("best.validation_loss must be a float")
        return value


class EnvironmentSchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    python_version: str
    torch_version: str
    device_type: str
    source_revision: str


class TrainingCheckpointSchema(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    artifact: CheckpointArtifactSchema
    model_spec: ModelSpec
    vocabulary: VocabularySchema
    model_state: dict[str, torch.Tensor]
    optimizer: OptimizerSchema
    progress: ProgressSchema
    schedule: ScheduleSchema
    training: TrainingConfigSchema
    data: DataSchema
    rng: RngSchema
    metrics: MetricsSchema
    best: BestSchema | None
    environment: EnvironmentSchema
