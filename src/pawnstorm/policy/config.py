"""Focused immutable training-loop policy."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TrainingConfig(BaseModel):
    """Stable training policy, excluding architecture, paths, and LR policy."""

    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    epochs: int = Field(default=3, gt=0)
    batch_size: int = Field(default=32, gt=0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    max_gradient_norm: float = Field(default=1.0, gt=0.0)
    seed: int = Field(default=42, ge=0, lt=2**63)
    log_every_updates: int = Field(default=25, gt=0)

    @field_validator("weight_decay", "max_gradient_norm", mode="before")
    @classmethod
    def _require_float_fields(cls, value: object) -> object:
        if type(value) is not float:
            raise ValueError("training floating-point fields must be floats")
        return value
