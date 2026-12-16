"""Serializable identity for a ChessLM architecture."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ModelSpec(BaseModel):
    """Complete architecture description required to reconstruct ``ChessLM``."""

    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    vocabulary_size: int = Field(gt=0)
    max_context_length: int = Field(default=256, gt=0)
    model_dimension: int = Field(default=256, gt=0)
    num_heads: int = Field(default=4, gt=0)
    num_layers: int = Field(default=4, gt=0)
    feed_forward_size: int = Field(default=1024, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)

    @field_validator("dropout", mode="before")
    @classmethod
    def _require_float_dropout(cls, value: object) -> object:
        if type(value) is not float:
            raise ValueError("dropout must be a float")
        return value

    @model_validator(mode="after")
    def _validate_head_dimension(self) -> Self:
        if self.model_dimension % self.num_heads != 0:
            raise ValueError("model_dimension must be divisible by num_heads")
        return self

    def to_dict(self) -> dict[str, int | float]:
        """Return the explicit primitive representation used in artifacts."""

        return self.model_dump(mode="python")

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> Self:
        """Parse an exact version-one model-spec schema."""

        return cls.model_validate(values)
