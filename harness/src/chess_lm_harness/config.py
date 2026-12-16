"""Validated harness configuration."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MatchSettings(BaseModel):
    """Stable runtime policy configured by the CLI."""

    model_config = ConfigDict(frozen=True)

    model_color: Literal["white", "black"] = "white"
    nodes: int = Field(default=5_000, gt=0)
    eval_nodes: int = Field(default=2_000, gt=0)
    delay: float = Field(default=0.7, gt=0)

    @property
    def model_is_white(self) -> bool:
        return self.model_color == "white"


class HarnessConfig(BaseModel):
    """Validated startup configuration."""

    model_config = ConfigDict(frozen=True)

    data_dir: Path
    weights: Path | None
    stockfish: Path | None
    settings: MatchSettings
